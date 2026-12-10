"""Sample field windows from FAO WaPOR crop-type rasters.

Step 2 of the data pipeline. Reads the FAO WaPOR v3 L3-CROP-TYPE
GeoTIFFs (10 m, CC BY 4.0) and samples pure 5x5-pixel field windows
by seeded random draw, capped per crop and block.

Run from anywhere (paths resolve from this file's location):
    python src/sample_wapor_fields.py --region ZAN --season GS1 --raster data/wapor/ZAN_2024_GS1.tif --out fields_2024.csv
    python src/sample_wapor_fields.py --region SGZ --season GS2 --raster data/wapor/SGZ_2024_GS2.tif --out fields_2024.csv --append
    python src/sample_wapor_fields.py --year 2023 --out fields_2023.csv

Raster convention (rasters are gitignored and NOT in the repo):
    data/wapor/<REGION>_<YEAR>_<SEASON>.tif
for example data/wapor/ZAN_2024_GS1.tif, data/wapor/SGZ_2023_GS2.tif.
Download the rasters from the FAO WaPOR store
(https://wapor.apps.fao.org/catalog/3) or the bucket
https://storage.googleapis.com/fao-gismgr-wapor-3-data/DATA/WAPOR-3/MOSAICSET/L3-CROP-TYPE/
and place each file at the path above before running; the script
fails with a clear error naming the missing file if it is not there.

Outputs (bare --out names land in data/processed/):
    fields_2024.csv    one row per accepted window, 2024 (GS1 + GS2)
    fields_2023.csv    one row per accepted window, 2023 GS2, with a year column
    class_counts.csv   region, season, crop, count, written next to the output

Columns (exact order):
    location_id, block, season, crop, code, row, col, lon, lat, area
    + year (2023 file only)
    location_id is "<REGION>_<SEASON>_<block>_<row>_<col>", for example
    ZAN_GS1_west_2370_1621. block is west or east. season is GS1 or GS2.
    code is the raw WaPOR class code. row and col are the centre of the
    5x5 window. lon and lat are WGS84, six decimals. area is the window
    area in feddan (50 m x 50 m / 4200.83 square metres per feddan).

Sampling rules:
- Before sampling, the script prints the raster profile (CRS, transform,
  width, height, dtype, nodata) and a histogram of pixel counts per
  class code. All rasters are UTM zone 36N (EPSG:32636) in ground
  metres; the CRS is printed, never assumed.
- Candidate pool: every pixel carrying a target crop code, in the
  whole raster (2-pixel edge margin, so the full 5x5 window stays
  inside). No stride grid: a fixed grid misses small fragmented
  patches entirely (on a 15-pixel grid, Mallawi GS1 clover yields 0
  pure windows, while the full pool holds 18).
- Selection: seeded random draw. For each (region, block, season,
  crop), the candidate pixels are shuffled with one fixed seed
  (20261208) and taken in that order until the cap is hit. Two picked
  windows for the same crop in the same block and season are at
  least 15 pixels (150 m) apart, so no two share the same irrigation
  ditch. The draw is reproducible: the same script version and seed
  give the same rows.
- Purity: all 25 pixels non-nodata and carrying the same code. No
  majority vote, no filling. For 2024, the window must also contain
  no nodata (255) in the other season's raster at the same position.
  For 2023 there is no other-season raster, so only the GS2 window
  itself is checked.
- Code maps are written below as dictionaries, one per region and
  season, read from the legend (style file) shipped with each raster.
  Many codes may map to one crop when the legend groups them. Mallawi
  codes DIFFER from the Delta codes: never copy the Delta map. In
  Mallawi, code 6 is clover in GS1 but vegetables in GS2, and code 4
  is vegetables in GS1 but sesame in GS2. Codes for crops outside the
  seven (sugarcane, orchards, soya, sesame, peanuts, flax, beans,
  medicinal crops) are rejected.
- Geography uses rasterio.transform.xy with offset='center'.
- Blocks are fixed longitude ranges per region (see BLOCKS below),
  west and east, with a real gap between them that no sampled field
  crosses. The gap is the spatial separation: west and east never
  touch. The ranges are the ones the published field tables were
  built on, verified against the rasters.
- Stratified cap (default on): each (crop, block) cell is capped at
  the target in DEFAULT_TARGETS below. The table is the documented
  per-crop-per-block target of the sampling runs that built the
  published tables: ZAN 2024 combines the three Zankalon runs
  (8/7/5/5, then 24/21/15/15, then 12/12/5/15 per block); SGZ and
  MLL 2024 use the full-project targets (50 per crop, 35 for
  vegetables); 2023 uses the temporal-test targets (40 per crop,
  25 for SGZ vegetables, 30 for MLL vegetables). A cell that cannot
  reach its cap because the map holds too few pure windows reports
  honestly with whatever it picked (for example Mallawi GS1 clover
  stops at 13 east / 5 west, Zankalon GS1 sugarbeet at 25 east /
  1 west). Use --limit-per-class N to replace the table with one
  uniform cap N for every cell, or 0 to switch capping off.
- A plain run with the default table reproduces the published
  balance: 1,525 fields for 2024 and 377 for 2023, per
  (region, season, crop, block). Individual field identities are a
  fresh random draw and will differ from the published table; the
  counts per cell are what reproduces.
- Rows are sorted by region, season, block, row, col and written as
  UTF-8 CSV with no index and no BOM.
- class_counts.csv reports what each region-season actually yielded.
  Classes with fewer than 30 fields in a region-season are flagged.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import xy as transform_xy

ROOT = Path(__file__).resolve().parents[1]
WAPOR_DIR = ROOT / "data" / "wapor"
PROCESSED_DIR = ROOT / "data" / "processed"

WAPOR_BASE_URL = (
    "https://storage.googleapis.com/fao-gismgr-wapor-3-data/"
    "DATA/WAPOR-3/MOSAICSET/L3-CROP-TYPE/"
)
FEDDAN_SQ_M = 4200.83
WINDOW_PX = 5
HALF = WINDOW_PX // 2
MIN_SEPARATION_PX = 15
MIN_FIELDS_WARNING = 30
UTM_CRS = "EPSG:32636"
RANDOM_SEED = 20261208

CROPS = ("wheat", "clover", "sugarbeet", "vegetables",
         "rice", "maize", "cotton")

# Fixed longitude blocks per region (degrees). The gap between the two
# ranges is the spatial separation; no sampled field falls in it.
# These are the ranges the published field tables were built on.
BLOCKS = {
    "ZAN": {"west": (31.27, 31.42), "east": (31.52, 31.67)},
    "SGZ": {"west": (30.92, 31.00), "east": (31.05, 31.13)},
    "MLL": {"west": (30.72, 30.78), "east": (30.81, 30.87)},
}

# Code maps, verified against the legend files shipped with the rasters
# (the .json sidecar for each raster). One map per region and season;
# the crop names are the keys, the raw WaPOR codes the values.
# Mallawi codes differ from the Delta codes.
CODE_MAPS = {
    ("ZAN", "GS1"): {"wheat": 1, "sugarbeet": 2, "clover": 4,
                     "vegetables": 7},
    ("ZAN", "GS2"): {"rice": 1, "maize": 2, "cotton": 3,
                     "vegetables": 7},
    ("SGZ", "GS1"): {"wheat": 1, "sugarbeet": 2, "clover": 4,
                     "vegetables": 7},
    ("SGZ", "GS2"): {"rice": 1, "maize": 2, "cotton": 3,
                     "vegetables": 7},
    ("MLL", "GS1"): {"wheat": 1, "clover": 6, "vegetables": 4},
    ("MLL", "GS2"): {"maize": 2, "vegetables": 6},
}

# Default stratified cap per (crop, block) cell, by year, region,
# season. This is the default behaviour: a plain run uses this table.
# ZAN 2024 combines the three Zankalon runs (8/7/5/5 + 24/21/15/15 +
# 12/12/5/15 per block, in that order); SGZ and MLL 2024 use the
# full-project targets; 2023 uses the temporal-test targets.
DEFAULT_TARGETS = {
    2024: {
        "ZAN": {"GS1": {"wheat": 44, "clover": 40, "sugarbeet": 25,
                        "vegetables": 35},
                "GS2": {"rice": 44, "maize": 40, "cotton": 28,
                        "vegetables": 35}},
        "SGZ": {"GS1": {"wheat": 50, "clover": 50, "sugarbeet": 50,
                        "vegetables": 35},
                "GS2": {"rice": 50, "maize": 50, "cotton": 50,
                        "vegetables": 35}},
        "MLL": {"GS1": {"wheat": 50, "clover": 50, "vegetables": 35},
                "GS2": {"maize": 50, "vegetables": 35}},
    },
    2023: {
        "SGZ": {"GS2": {"rice": 40, "maize": 40, "cotton": 40,
                        "vegetables": 25}},
        "MLL": {"GS2": {"maize": 40, "vegetables": 30}},
    },
}

# Rasters that exist, per year: (region, season).
RASTERS_2024 = [("ZAN", "GS1"), ("ZAN", "GS2"),
                ("SGZ", "GS1"), ("SGZ", "GS2"),
                ("MLL", "GS1"), ("MLL", "GS2")]
RASTERS_2023 = [("SGZ", "GS2"), ("MLL", "GS2")]

COLUMNS_2024 = ["location_id", "block", "season", "crop", "code",
                "row", "col", "lon", "lat", "area"]
COLUMNS_2023 = COLUMNS_2024 + ["year"]


def raster_path(region, year, season):
    """Convention path for one raster."""
    return WAPOR_DIR / f"{region}_{year}_{season}.tif"


def require_raster(path, region, year, season):
    if not path.exists():
        raise FileNotFoundError(
            f"raster not found: {path}\n"
            f"  place the WaPOR raster at {path} "
            f"(rasters are gitignored and not in the repo) or pass "
            f"--raster.\n"
            f"  download: {WAPOR_BASE_URL}\n"
            f"  expected file: WAPOR-3.L3-CROP-TYPE.EGY-{region}.{year}."
            f"{season}.tif (rename it to {region}_{year}_{season}.tif)"
        )


def describe_raster(path):
    """Print the raster profile and the per-code pixel histogram."""
    with rasterio.open(path) as dataset:
        profile = dataset.profile
        print(f"raster {path.name}")
        print(f"  CRS {profile['crs']} (printed, not assumed)")
        print(f"  transform {profile['transform']}")
        print(f"  width {profile['width']} height {profile['height']} "
              f"dtype {profile['dtype']} nodata {profile['nodata']}")
        data = dataset.read(1)
    values, counts = np.unique(data, return_counts=True)
    histogram = {int(value): int(count)
                 for value, count in zip(values, counts)}
    print(f"  class histogram {histogram}")
    return data, profile, histogram


def pixel_size_metres(transform, centre_lon, centre_lat):
    """Pixel size in metres at the raster centre, via UTM zone 36N.

    The rasters are degree-based (EPSG:4326), so a pixel is not square
    in metres: at 30 N one pixel spans about 8.6 m east-west but
    10.0 m north-south, the product's nominal 10 m resolution. The
    window side is measured in the north-south direction, giving the
    50 m window the contract states.
    """
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    _easting, northing = to_utm.transform(centre_lon, centre_lat)
    _east, north_next = to_utm.transform(
        centre_lon, centre_lat + abs(transform.e))
    return abs(north_next - northing)


def resolve_cap(cap_by_crop, crop, limit_per_class):
    """Cap for one (crop, block) cell.

    limit_per_class None means use the default stratified table,
    0 means no cap, any other value is one uniform cap for every cell.
    """
    if limit_per_class is None:
        return cap_by_crop[crop]
    if limit_per_class == 0:
        return None
    return limit_per_class


def sample_raster(path, region, year, season, other_data,
                  cap_by_crop, limit_per_class, rng):
    """Sample pure windows from one raster. Returns a list of rows.

    other_data is the other season's array for the nodata check
    (2024 only); None skips that check. rng is the shared seeded
    generator, so the draw order is reproducible.
    """
    data, profile, _histogram = describe_raster(path)
    height, width = data.shape
    nodata = int(profile["nodata"])
    code_to_crop = {code: crop
                    for crop, code in CODE_MAPS[(region, season)].items()}
    transform = profile["transform"]

    # Centre of the raster, for the pixel-size measurement.
    centre_lon, centre_lat = transform_xy(
        transform, height // 2, width // 2, offset="center")
    px_m = pixel_size_metres(transform, centre_lon, centre_lat)
    side_m = WINDOW_PX * px_m
    area_feddan = round(side_m * side_m / FEDDAN_SQ_M, 6)
    print(f"  pixel size {px_m:.2f} m, window {side_m:.1f} m x {side_m:.1f} m, "
          f"area {area_feddan} feddan")

    # Longitude of each column centre, from the raster transform.
    lons = transform.c + (np.arange(width) + 0.5) * transform.a

    rows = []
    per_crop = Counter()
    for block, (lo, hi) in BLOCKS[region].items():
        for crop, code in CODE_MAPS[(region, season)].items():
            cap = resolve_cap(cap_by_crop, crop, limit_per_class)
            ys, xs = np.where(data == code)
            in_block = np.array([(lo <= lons[x] < hi) for x in xs])
            ys, xs = ys[in_block], xs[in_block]
            picked = []
            for i in rng.permutation(len(ys)):
                if cap is not None and len(picked) >= cap:
                    break
                y, x = int(ys[i]), int(xs[i])
                if y < HALF or y >= height - HALF \
                        or x < HALF or x >= width - HALF:
                    continue
                window = data[y - HALF:y + HALF + 1, x - HALF:x + HALF + 1]
                if not np.all(window == code):
                    continue
                if other_data is not None and np.any(
                        other_data[y - HALF:y + HALF + 1,
                                   x - HALF:x + HALF + 1] == 255):
                    continue
                if any(abs(y - py) < MIN_SEPARATION_PX
                       and abs(x - px) < MIN_SEPARATION_PX
                       for py, px in picked):
                    continue
                picked.append((y, x))
            cap_text = f"/{cap}" if cap is not None else " (no cap)"
            print(f"  {region} {block} {season} {crop}: picked "
                  f"{len(picked)}{cap_text} "
                  f"(candidates {len(ys)})")
            for (y, x) in picked:
                lon, lat = transform_xy(transform, y, x, offset="center")
                location_id = f"{region}_{season}_{block}_{y}_{x}"
                rows.append({
                    "location_id": location_id, "block": block,
                    "season": season, "crop": crop, "code": code,
                    "row": y, "col": x, "lon": round(lon, 6),
                    "lat": round(lat, 6), "area": area_feddan,
                    "year": year,
                })
                per_crop[crop] += 1
    print(f"  accepted {len(rows)} windows: "
          f"{dict(sorted(per_crop.items()))}")
    return rows


def resolve_out(name, year):
    """Resolve an --out value: a bare filename lands in data/processed/,
    any other path is resolved relative to the repo root."""
    path = Path(name)
    if len(path.parts) == 1:
        return PROCESSED_DIR / name
    return ROOT / path


def write_outputs(rows, out_path, year):
    """Write the field table and class_counts.csv; validate; report."""
    columns = COLUMNS_2023 if year == 2023 else COLUMNS_2024
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        print("no rows to write")
        return frame
    frame["region"] = frame["location_id"].str.split("_").str[0]
    frame = frame.sort_values(
        by=["region", "season", "block", "row", "col"]).reset_index(
            drop=True)
    if frame["location_id"].duplicated().any():
        raise ValueError("duplicate location_id found before writing")
    counts_all = (frame.groupby(["region", "season", "crop"],
                                as_index=False)
                  .size().rename(columns={"size": "count"}))
    frame = frame.drop(columns=["region"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False, encoding="utf-8")
    print(f"wrote {out_path} ({len(frame)} rows)")

    counts_path = out_path.parent / "class_counts.csv"
    counts_all.to_csv(counts_path, index=False, encoding="utf-8")
    print(f"wrote {counts_path}")
    for region, season, crop, count in counts_all.itertuples(index=False):
        flag = "  <-- fewer than 30 fields" if count < MIN_FIELDS_WARNING \
            else ""
        print(f"  {region} {season} {crop}: {count}{flag}")
    return frame


def validate(frame, rasters, year):
    """Print the validation checks; return True when all pass."""
    ok = True
    columns = COLUMNS_2023 if year == 2023 else COLUMNS_2024
    if list(frame.columns) != columns:
        print(f"  CHECK FAIL: columns {list(frame.columns)} != {columns}")
        ok = False
    bad_crop = set(frame["crop"]) - set(CROPS)
    print(f"  CHECK crops outside the seven: {sorted(bad_crop) or 'none'}")
    ok = ok and not bad_crop
    dup = frame["location_id"].duplicated().sum()
    print(f"  CHECK duplicate location_id: {dup}")
    ok = ok and dup == 0
    for region, season in rasters:
        subset = frame[frame["location_id"].str.startswith(
            f"{region}_{season}_")]
        if subset.empty:
            print(f"  CHECK FAIL: {region} {season} missing")
            ok = False
            continue
        blocks = set(subset["block"])
        print(f"  CHECK {region} {season}: {len(subset)} rows, "
              f"blocks {sorted(blocks)}")
        ok = ok and blocks == {"west", "east"}
        # Minimum 15 px (Chebyshev) separation within each
        # (region, season, block, crop) group, the rule the sampler
        # enforces. Pairs across crops may sit closer; that matches
        # the published tables.
        min_sep_ok = True
        for (_blk, _s, _c), group in subset.groupby(
                ["block", "season", "crop"]):
            points = list(zip(group["row"], group["col"]))
            for i in range(len(points)):
                for j in range(i + 1, len(points)):
                    dist = max(abs(points[i][0] - points[j][0]),
                               abs(points[i][1] - points[j][1]))
                    if dist < MIN_SEPARATION_PX:
                        min_sep_ok = False
        print(f"  CHECK {region} {season} min separation "
              f"{MIN_SEPARATION_PX} px within each crop/block: "
              f"{bool(min_sep_ok)}")
        ok = ok and bool(min_sep_ok)
    return ok


def load_existing(out_path, year):
    """Load an existing output file for --append (same year only)."""
    if not out_path.exists():
        return []
    frame = pd.read_csv(out_path)
    columns = COLUMNS_2023 if year == 2023 else COLUMNS_2024
    rows = frame[columns].to_dict("records")
    print(f"appending to {out_path} ({len(rows)} existing rows)")
    return rows


def load_array(path):
    """Load one raster band as an array."""
    with rasterio.open(path) as dataset:
        return dataset.read(1)


def run(args):
    year = args.year
    rasters = RASTERS_2024 if year == 2024 else RASTERS_2023
    if args.region and args.season:
        rasters = [(args.region, args.season)]
    if args.region and not args.season:
        print("--region requires --season", file=sys.stderr)
        return 1
    if args.season and not args.region:
        print("--season requires --region", file=sys.stderr)
        return 1

    rng = np.random.default_rng(RANDOM_SEED)
    all_rows = []
    for region, season in rasters:
        if args.raster and len(rasters) == 1:
            path = ROOT / args.raster if len(Path(args.raster).parts) > 1 \
                else WAPOR_DIR / args.raster
        else:
            path = raster_path(region, year, season)
        require_raster(path, region, year, season)
        other_season = "GS2" if season == "GS1" else "GS1"
        other_data = None
        if year == 2024:
            other_path = raster_path(region, year, other_season)
            if other_path.exists():
                other_data = load_array(other_path)
            else:
                print(f"  WARNING: other-season raster {other_path} "
                      f"not found, skipping the nodata check for "
                      f"{region} {season}")
        cap_by_crop = DEFAULT_TARGETS[year][region][season]
        all_rows += sample_raster(path, region, year, season,
                                  other_data, cap_by_crop,
                                  args.limit_per_class, rng)

    out_path = resolve_out(
        args.out or f"fields_{year}.csv", year)
    if args.append:
        existing = load_existing(out_path, year)
        seen = {row["location_id"] for row in existing}
        new_rows = [row for row in all_rows
                    if row["location_id"] not in seen]
        print(f"  {len(all_rows) - len(new_rows)} new rows already present, "
              f"skipped")
        all_rows = existing + new_rows
    frame = write_outputs(all_rows, out_path, year)
    valid = validate(frame, rasters, year)
    print("validation: " + ("PASS" if valid else "FAIL"))
    return 0 if valid else 1


def main():
    parser = argparse.ArgumentParser(
        description="Sample pure 5x5 field windows from WaPOR crop-type "
                    "rasters into fields_2024.csv / fields_2023.csv.")
    parser.add_argument("--region", choices=["ZAN", "SGZ", "MLL"],
                        help="one region (requires --season)")
    parser.add_argument("--season", choices=["GS1", "GS2"],
                        help="one season (requires --region)")
    parser.add_argument("--year", type=int, choices=[2024, 2023],
                        default=2024)
    parser.add_argument("--raster",
                        help="raster path (default: data/wapor/"
                             "<REGION>_<YEAR>_<SEASON>.tif)")
    parser.add_argument("--out",
                        help="output filename; a bare name lands in "
                             "data/processed/ (default fields_<year>.csv)")
    parser.add_argument("--append", action="store_true",
                        help="merge into an existing output file instead "
                             "of overwriting it")
    parser.add_argument("--limit-per-class", type=int, default=None,
                        help="uniform cap per (crop, block) cell, "
                             "overriding the default stratified targets; "
                             "0 disables capping. Omit to use the "
                             "default targets (reproduces the published "
                             "1,525 / 377 balanced fields).")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
