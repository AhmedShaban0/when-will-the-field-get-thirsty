"""Extract Sentinel-2 spectral indices for every sampled field.

Step 3 of the data pipeline. Reads a scene list (s2_<year>.json) and
a field table (fields_<year>.csv), opens each scene's Cloud-Optimized
GeoTIFF assets over https with range requests, reads a small window
around every field, masks bad pixels, computes one index per pixel
and averages, and writes one row per field, date and tile.

Run from anywhere (paths resolve from this file's location), one
shard per worker, six workers in parallel:
    python src/extract_sentinel2.py --scenes s2_2024.json --fields fields_2024.csv --year 2024 --shard w1 --workers 6
    python src/extract_sentinel2.py --scenes s2_2024.json --fields fields_2024.csv --year 2024 --shard w2 --workers 6
    python src/extract_sentinel2.py --scenes s2_2023.json --fields fields_2023.csv --year 2023 --shard w1
Omit --shard to run all shards one after another in this process.

Outputs (in data/interim/), one set per shard W:
    ndvi_<year>_w<W>.csv
    ndre_<year>_w<W>.csv
    ndmi_<year>_w<W>.csv
    ndwi_july_<year>_w<W>.csv

Columns, identical in all four, with the index column named after the
file:
    location_id, date, tile, cloud_cover, <index>, n_valid
    location_id  string
    date         YYYY-MM-DD, the acquisition date
    tile         MGRS tile of the scene that produced the row
    cloud_cover  eo:cloud_cover of that scene
    <index>      mean over valid pixels, empty when the pass is invalid
    n_valid      valid pixels used, out of 25 at 10 m or 9 at 20 m

Indices:
    NDVI = (nir - red) / (nir + red)                 10 m
    NDRE = (nir08 - rededge1) / (nir08 + rededge1)   20 m
    NDMI = (nir08 - swir16) / (nir08 + swir16)       20 m
    NDWI = (green - nir) / (green + nir)             10 m, July only

Rules implemented here:
- Band trap: "nir" is B08 at 10 m, "nir08" is B8A at 20 m. NDRE and
  NDMI are defined on B8A. Using nir gives a plausible-looking index
  computed on the wrong band, and the error survives every downstream
  check because the numbers stay in range.
- Windows: 5x5 pixels at 10 m (NDVI, NDWI) and 3x3 at 20 m (NDRE,
  NDMI), centred on the field centre from each scene's own
  transform. Pixel offsets are never reused from another scene.
- Masked reads (rasterio masked=True): nodata becomes a mask to
  count. The SCL asset is resampled to the index window's grid with
  nearest neighbour when the resolutions differ (bilinear on a class
  raster invents classes that do not exist). Keep only SCL classes
  {4, 5, 6, 7}. A pixel is valid when it is kept by SCL, not masked,
  not NaN, and both bands are above zero.
- The index is computed per pixel and then averaged; non-finite
  results (a denominator at or near zero) are masked first. Never
  compute an index from mean band values.
- Validity: 10 m windows need at least 5 valid pixels out of 25;
  20 m windows need at least 3 out of 9. Below the rule the row is
  still written, with an empty index value and the real n_valid.
  Absence of data is information; a deleted row looks like a field
  that was never observed.
- Deduplication at write time: one row per (location_id, date, tile).
  If two scenes cover the same field on the same date from different
  tiles, only the row from the lower cloud_cover scene is kept.
  Scenes are processed grouped by date, so the dedup is decided
  before any row of that date is appended.
- Sharding is by field, not by scene, so one worker owns a field's
  whole history: field i goes to shard (i % workers) + 1. Shard files
  are append-only; after each date's rows are appended the files are
  flushed.
- Restart rule: on start, the shard CSVs are read and the set of
  (location_id, date, tile) keys is built; keys already present are
  skipped, and a shard is never rewritten from the beginning. A run
  killed mid-way resumes where it stopped.
- A scene is retried up to 3 times with a delay between attempts; a
  429 or a timeout is retryable, not a zero. Windows at the raster
  edge are skipped for that field and counted, never padded.
- Asset hrefs may carry query strings; they are used as-is.
- All three regions are extracted in the same pass, Mallawi included.
- GDAL_CURL_CA_BUNDLE is set only when a read actually fails on TLS,
  and to a path that exists.

Scene lists may be in the normalized format written by
stac_weather_ingest.py (assets are plain href strings) or in raw STAC
feature format (a "properties" key with eo:cloud_cover, grid:code
and assets as {name: {"href": ...}}); raw features are normalized on
the fly so the team can run extraction on a published scene list.
"""

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
INTERIM_DIR = ROOT / "data" / "interim"

KEEP_SCL = {4, 5, 6, 7}
MIN_VALID_10M = 5   # of 25 pixels
MIN_VALID_20M = 3   # of 9 pixels
MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 15
INDEX_NAMES = ("ndvi", "ndre", "ndmi", "ndwi_july")

# Sentinel-2 band assets, per index (asset names from the scene list).
INDEX_ASSETS = {
    "ndvi": ("nir", "red"),
    "ndre": ("nir08", "rededge1"),
    "ndmi": ("nir08", "swir16"),
    "ndwi_july": ("green", "nir"),
}


def resolve_input(name, default_dir):
    """Resolve an input path: a bare filename is looked up in
    default_dir, any other path is resolved relative to the repo root."""
    path = Path(name)
    if len(path.parts) == 1:
        return default_dir / name
    return ROOT / path


def parse_shard(value):
    """Parse a shard label like 'w1' into a 1-based shard number."""
    text = value.strip().lower()
    if text.startswith("w"):
        text = text[1:]
    number = int(text)
    if number < 1:
        raise ValueError(f"shard must be w1 or higher, got {value!r}")
    return number


def season_for_date(date_text, year):
    """Season for an acquisition date: GS1 is Oct-Apr, GS2 is May-Oct."""
    if year == 2023:
        return "GS2"
    return "GS1" if date_text < "2024-05-01" else "GS2"


def season_origin(season, year):
    """Bin origin for a season (same rule as the STAC ingest stage)."""
    if season == "GS1":
        return "2023-10-01"
    return f"{year}-05-01"


def normalize_scene(entry, year):
    """Normalize one scene entry to the contract keys.

    Accepts the normalized format (assets are plain href strings) and
    raw STAC features (a "properties" key; assets are {"href": ...}
    dicts). Returns None when the entry cannot be normalized.
    """
    if "properties" in entry:  # raw STAC feature
        props = entry["properties"]
        date_text = props.get("datetime", "")[:10]
        season = season_for_date(date_text, year)
        assets = {}
        for name, asset in entry.get("assets", {}).items():
            if isinstance(asset, dict) and "href" in asset:
                assets[name] = asset["href"]
        return {
            "id": entry.get("id"),
            "grid_code": "MGRS-" + str(props.get("grid:code", "")),
            "datetime": props.get("datetime", ""),
            "cloud_cover": props.get("eo:cloud_cover"),
            "region": "?",
            "season": season,
            "bin_start": season_origin(season, year),
            "assets": assets,
        }
    return entry


def load_scenes(path, year):
    """Load and normalize the scene list, newest first not needed:
    entries are grouped by date, then by cloud cover."""
    import json
    entries = json.loads(path.read_text())
    scenes = []
    for entry in entries:
        scene = normalize_scene(entry, year)
        if scene is None:
            continue
        if scene.get("cloud_cover") is None:
            continue
        scenes.append(scene)
    return scenes


def load_fields(path):
    """Load the field table; returns a DataFrame with location_id,
    lon, lat and region (region from the id prefix, or the area
    column of an older field table)."""
    frame = pd.read_csv(path, dtype={"location_id": str})
    frame["location_id"] = frame["location_id"].astype(str)
    if "area" in frame.columns and frame["location_id"].str.contains(
            "_").sum() == 0:
        frame["region"] = frame["area"].astype(str)
    else:
        frame["region"] = frame["location_id"].str.split("_").str[0]
    return frame


def read_shard_keys(interim_dir, year, shard):
    """Keys already written by this shard: (location_id, date, tile),
    plus any (location_id, date) already written from another tile."""
    keys = set()
    dates_seen = defaultdict(set)  # (location_id, date) -> tiles
    for index in INDEX_NAMES:
        path = interim_dir / f"{index}_{year}_w{shard}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, dtype={"location_id": str})
        for row in frame.itertuples(index=False):
            keys.add((str(row.location_id), str(row.date), str(row.tile)))
            dates_seen[(str(row.location_id), str(row.date))].add(
                str(row.tile))
    return keys, dates_seen


def read_window(dataset, asset_url, row, col, size):
    """Read a size x size window centred on (row, col) as a masked
    array. Returns None when the window falls outside the raster."""
    window = Window(col - size // 2, row - size // 2, size, size)
    if (window.col_off < 0 or window.row_off < 0
            or window.col_off + size > dataset.width
            or window.row_off + size > dataset.height):
        return None
    return dataset.read(1, window=window, masked=True)


def scl_keep_mask(scl, size):
    """Nearest-neighbour resample of the 3x3 SCL window to size x size
    and keep only classes {4, 5, 6, 7}."""
    if scl.shape[0] == size:
        up = np.ma.getdata(scl)
    else:
        up = np.repeat(np.repeat(np.ma.getdata(scl), 2, axis=0), 2, axis=1)
        up = up[:size, :size]
    return np.isin(up, list(KEEP_SCL))


def mean_index(band_a, band_b, keep):
    """Per-pixel (a - b) / (a + b) averaged over valid pixels.

    A pixel is valid when it is kept by the SCL mask, not masked, not
    NaN, and both bands are above zero. Returns (value or None,
    n_valid).
    """
    a = np.ma.getdata(band_a).astype(np.float64)
    b = np.ma.getdata(band_b).astype(np.float64)
    masked = np.ma.getmaskarray(band_a) | np.ma.getmaskarray(band_b)
    valid = keep & ~masked & np.isfinite(a) & np.isfinite(b) \
        & (a > 0) & (b > 0)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return None, 0
    with np.errstate(divide="ignore", invalid="ignore"):
        values = (a - b) / (a + b)
    values = np.where(valid & np.isfinite(values), values, np.nan)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, n_valid
    return float(np.mean(finite)), n_valid


def extract_scene_for_fields(scene, fields, year, existing_keys,
                             dates_seen):
    """Extract all four indices for one scene over the shard's fields.

    Returns (rows, skipped_edge, skipped_done) where rows is a dict of
    index name -> list of row dicts, already deduplicated within the
    scene. Fields whose (location_id, date, tile) key is already in
    existing_keys are skipped.
    """
    date_text = scene["datetime"][:10]
    tile = scene["grid_code"]
    cloud = scene["cloud_cover"]
    assets = scene["assets"]
    is_july = date_text[5:7] == "07"
    rows = {name: [] for name in INDEX_NAMES}
    skipped_edge = 0
    skipped_done = 0
    for field in fields.itertuples(index=False):
        key = (str(field.location_id), date_text, tile)
        if key in existing_keys:
            skipped_done += 1
            continue
        lon, lat = float(field.lon), float(field.lat)
        location_id = str(field.location_id)
        try:
            with rasterio.open(assets["red"]) as red_ds:
                col_f, row_f = red_ds.index(lon, lat)
                row, col = int(row_f), int(col_f)
                red = read_window(red_ds, assets["red"], row, col, 5)
                nir = None
                if red is not None:
                    with rasterio.open(assets["nir"]) as nir_ds:
                        nir = read_window(nir_ds, assets["nir"],
                                          row, col, 5)
                if red is None or nir is None:
                    skipped_edge += 1
                    continue
                with rasterio.open(assets["scl"]) as scl_ds:
                    col20, row20 = scl_ds.index(lon, lat)
                    scl10 = read_window(scl_ds, assets["scl"],
                                        int(row20), int(col20), 3)
                if scl10 is None:
                    skipped_edge += 1
                    continue
                keep10 = scl_keep_mask(scl10, 5)
                ndvi, n_valid = mean_index(nir, red, keep10)
                rows["ndvi"].append({
                    "location_id": location_id, "date": date_text,
                    "tile": tile, "cloud_cover": cloud,
                    "ndvi": "" if ndvi is None or n_valid < MIN_VALID_10M
                            else round(ndvi, 6),
                    "n_valid": n_valid})
                if is_july:
                    with rasterio.open(assets["green"]) as green_ds:
                        green = read_window(green_ds, assets["green"],
                                            row, col, 5)
                    if green is not None:
                        ndwi, n_valid_w = mean_index(green, nir, keep10)
                        rows["ndwi_july"].append({
                            "location_id": location_id, "date": date_text,
                            "tile": tile, "cloud_cover": cloud,
                            "ndwi_july": "" if ndwi is None
                                       or n_valid_w < MIN_VALID_10M
                                       else round(ndwi, 6),
                            "n_valid": n_valid_w})
                # 20 m indices share one SCL window and one nir08 read.
                with rasterio.open(assets["nir08"]) as n8_ds:
                    col20b, row20b = n8_ds.index(lon, lat)
                    nir08 = read_window(n8_ds, assets["nir08"],
                                        int(row20b), int(col20b), 3)
                if nir08 is None:
                    skipped_edge += 1
                    continue
                keep20 = scl_keep_mask(scl10, 3)
                with rasterio.open(assets["rededge1"]) as re_ds:
                    re1 = read_window(re_ds, assets["rededge1"],
                                      int(row20b), int(col20b), 3)
                with rasterio.open(assets["swir16"]) as sw_ds:
                    sw1 = read_window(sw_ds, assets["swir16"],
                                      int(row20b), int(col20b), 3)
                if re1 is not None:
                    ndre, n_valid_re = mean_index(nir08, re1, keep20)
                    rows["ndre"].append({
                        "location_id": location_id, "date": date_text,
                        "tile": tile, "cloud_cover": cloud,
                        "ndre": "" if ndre is None
                                or n_valid_re < MIN_VALID_20M
                                else round(ndre, 6),
                        "n_valid": n_valid_re})
                if sw1 is not None:
                    ndmi, n_valid_mi = mean_index(nir08, sw1, keep20)
                    rows["ndmi"].append({
                        "location_id": location_id, "date": date_text,
                        "tile": tile, "cloud_cover": cloud,
                        "ndmi": "" if ndmi is None
                                or n_valid_mi < MIN_VALID_20M
                                else round(ndmi, 6),
                        "n_valid": n_valid_mi})
        except Exception as error:  # noqa: BLE001 - per-scene retry
            raise RuntimeError(
                f"scene {scene.get('id')} failed: {error}") from error
    return rows, skipped_edge, skipped_done


def append_rows(interim_dir, year, shard, rows_by_index):
    """Append one date's rows to the shard CSVs (header when new)."""
    for index, rows in rows_by_index.items():
        if not rows:
            continue
        path = interim_dir / f"{index}_{year}_w{shard}.csv"
        frame = pd.DataFrame(rows, columns=[
            "location_id", "date", "tile", "cloud_cover", index,
            "n_valid"])
        frame.to_csv(path, mode="a", index=False, header=not path.exists(),
                     encoding="utf-8")


def run_shard(args, shard):
    scenes = load_scenes(resolve_input(args.scenes, RAW_DIR), args.year)
    fields = load_fields(resolve_input(args.fields, PROCESSED_DIR))
    fields = fields.reset_index(drop=True)
    shard_fields = fields.iloc[
        [i for i in range(len(fields)) if i % args.workers == shard - 1]]
    print(f"shard w{shard}/{args.workers}: {len(shard_fields)} fields "
          f"(of {len(fields)}), {len(scenes)} scenes")

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    existing_keys, dates_seen = read_shard_keys(
        INTERIM_DIR, args.year, shard)
    print(f"  resume: {len(existing_keys)} (location_id, date, tile) "
          f"keys already in the shard files, will be skipped")

    # Group scenes by date so the cross-tile dedup is decided before
    # any row of that date is appended.
    by_date = defaultdict(list)
    for scene in scenes:
        by_date[scene["datetime"][:10]].append(scene)
    dates = sorted(by_date)
    rows_total = {name: 0 for name in INDEX_NAMES}
    dropped_dup = 0
    scenes_done = 0
    for date_text in dates:
        day_scenes = sorted(by_date[date_text],
                            key=lambda s: s["cloud_cover"])
        day_rows = {name: [] for name in INDEX_NAMES}
        day_keys = {name: set() for name in INDEX_NAMES}
        for scene in day_scenes:
            missing = [name for name in
                       ("red", "green", "nir", "nir08", "rededge1",
                        "swir16", "scl")
                       if name not in scene.get("assets", {})]
            if missing:
                print(f"  skipping scene {scene.get('id')} (missing "
                      f"assets: {', '.join(missing)})", flush=True)
                continue
            attempt_rows = None
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    attempt_rows, _edge, _done = \
                        extract_scene_for_fields(
                            scene, shard_fields, args.year,
                            existing_keys, dates_seen)
                    break
                except Exception as error:  # noqa: BLE001 - retryable
                    print(f"  retry {attempt}/{MAX_ATTEMPTS} scene "
                          f"{scene.get('id')}: {error}", flush=True)
                    if "SSL" in str(error) or "CERTIFICATE" in \
                            str(error).upper():
                        print("  hint: this looks like a TLS failure. "
                              "Only then, set GDAL_CURL_CA_BUNDLE to a CA "
                              "certificate file that exists.", flush=True)
                    if attempt < MAX_ATTEMPTS:
                        time.sleep(RETRY_DELAY_SECONDS)
                    else:
                        print(f"  scene {scene.get('id')} failed after "
                              f"{MAX_ATTEMPTS} attempts, skipped",
                              flush=True)
                        attempt_rows = {name: [] for name in INDEX_NAMES}
            for name in INDEX_NAMES:
                for row in attempt_rows[name]:
                    key = (row["location_id"], row["date"], row["tile"])
                    if key in existing_keys:
                        continue
                    date_key = (row["location_id"], row["date"])
                    if date_key in day_keys[name] \
                            or date_key in dates_seen:
                        # A row for this field and date already exists
                        # from another tile; the date's scenes are
                        # processed lowest cloud cover first, so the
                        # existing row already won.
                        dropped_dup += 1
                        continue
                    day_keys[name].add(date_key)
                    day_rows[name].append(row)
            scenes_done += 1
        # Append the whole date, then mark its keys as done.
        append_rows(INTERIM_DIR, args.year, shard, day_rows)
        for name in INDEX_NAMES:
            for row in day_rows[name]:
                existing_keys.add((row["location_id"], row["date"],
                                   row["tile"]))
                dates_seen[(row["location_id"], row["date"])].add(
                    row["tile"])
                rows_total[name] += 1
        print(f"  {date_text}: {sum(len(day_rows[n]) for n in INDEX_NAMES)} "
              f"rows, scenes done {scenes_done}/{len(scenes)}", flush=True)
    print(f"shard w{shard} done: {rows_total}, "
          f"dropped {dropped_dup} cross-tile duplicates")

    # Per-region coverage table.
    print("coverage (fields with at least one valid pass):")
    for region in sorted(shard_fields["region"].unique()):
        region_fields = set(shard_fields.loc[
            shard_fields["region"] == region, "location_id"].astype(str))
        covered = set()
        for index in INDEX_NAMES:
            path = INTERIM_DIR / f"{index}_{args.year}_w{shard}.csv"
            if path.exists():
                frame = pd.read_csv(path, dtype={"location_id": str})
                valid = frame[frame[index].notna() & (frame[index] != "")]
                covered |= set(valid["location_id"].astype(str))
        covered &= region_fields
        print(f"  {region}: {len(covered)}/{len(region_fields)} fields "
              f"with a valid pass, {len(region_fields) - len(covered)} "
              f"with none")
    validate_shard(INTERIM_DIR, args.year, shard)
    return 0


def validate_shard(interim_dir, year, shard):
    """Print the validation checks for this shard's files."""
    ok = True
    for index in INDEX_NAMES:
        path = interim_dir / f"{index}_{year}_w{shard}.csv"
        if not path.exists():
            print(f"  CHECK {index}: no file yet")
            continue
        frame = pd.read_csv(path, dtype={"location_id": str})
        keys = list(zip(frame["location_id"].astype(str),
                        frame["date"].astype(str),
                        frame["tile"].astype(str)))
        dup = len(keys) != len(set(keys))
        values = pd.to_numeric(frame[index], errors="coerce")
        out_of_range = values[(values < -1) | (values > 1)].shape[0]
        max_valid = 25 if index in ("ndvi", "ndwi_july") else 9
        over = (frame["n_valid"] > max_valid).sum()
        valued_zero = ((frame["n_valid"] == 0)
                       & values.notna()).sum()
        print(f"  CHECK {index}: {len(frame)} rows, duplicate keys "
              f"{dup}, out of [-1, 1]: {out_of_range}, n_valid > "
              f"{max_valid}: {over}, value with n_valid 0: {valued_zero}")
        ok = ok and not dup and out_of_range == 0 and over == 0 \
            and valued_zero == 0
    print("validation: " + ("PASS" if ok else "FAIL"))


def main():
    parser = argparse.ArgumentParser(
        description="Extract NDVI, NDRE, NDMI and July NDWI per field "
                    "and scene into data/interim/.")
    parser.add_argument("--scenes", required=True,
                        help="scene list; a bare name is read from "
                             "data/raw/")
    parser.add_argument("--fields", required=True,
                        help="field table; a bare name is read from "
                             "data/processed/")
    parser.add_argument("--year", type=int, choices=[2024, 2023],
                        default=2024)
    parser.add_argument("--shard", default=None,
                        help="shard to run, w1..w6 (default: all shards, "
                             "one after another)")
    parser.add_argument("--workers", type=int, default=6,
                        help="number of shards (default 6)")
    args = parser.parse_args()
    if args.shard is None:
        code = 0
        for shard in range(1, args.workers + 1):
            code = run_shard(args, shard) or code
        return code
    shard = parse_shard(args.shard)
    if shard > args.workers:
        print(f"--shard w{shard} is outside --workers {args.workers}",
              file=sys.stderr)
        return 1
    return run_shard(args, shard)


if __name__ == "__main__":
    sys.exit(main())
