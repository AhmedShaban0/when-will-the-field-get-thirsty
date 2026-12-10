"""Earth Search STAC ingest + Open-Meteo weather fetch.

Step 1 of the data pipeline. Queries the Earth Search STAC API for
Sentinel-2 L2A scenes over the three study areas (Zankalon, Side Ghazi,
Mallawi) and fetches daily weather from the Open-Meteo Archive API.

Subcommands:
    scenes    query STAC, thin to one scene per 12-day bin per tile,
              and write a normalized scene list.
    weather   fetch daily weather for one region and year.

Run from anywhere (paths resolve from this file's location):
    python src/stac_weather_ingest.py scenes --region ZAN --season GS2 --out s2_2024.json
    python src/stac_weather_ingest.py scenes --region SGZ --season GS2 --out s2_2024.json --append
    python src/stac_weather_ingest.py scenes --year 2023 --out s2_2023.json
    python src/stac_weather_ingest.py weather --region ZAN --year 2024 --out wx_zan_2024.json

Outputs (bare --out names land in data/raw/):
    s2_2024.json    thinned 2024 scene list, all regions, GS1 + GS2
    s2_2023.json    thinned 2023 GS2 scene list
    wx_zan_2024.json, wx_sgz_2024.json, wx_mll_2024.json
    wx_zan_2023.json, wx_sgz_2023.json, wx_mll_2023.json

Scene entry keys (kept exactly):
    id, grid_code, datetime, cloud_cover, region, season, bin_start,
    assets {red, green, nir, nir08, rededge1, swir16, scl}
grid_code carries the "MGRS-" prefix (for example "MGRS-36RUV").
bin_start is the first day of the entry's 12-day bin.

Rules implemented here:
- Region bounding boxes are named constants, printed at the start of
  every run. The ZAN and SGZ boxes each return scenes from two MGRS
  tiles; both tiles are kept, because a box that straddles a tile edge
  produces two real acquisitions of the same ground on the same date.
- The date range is walked in 30-day windows and every window is paged
  through its next links until exhausted, so no request can silently
  truncate. Per-window item counts are printed.
- Thinning drops items with a null cloud cover, groups the survivors
  by (grid_code, 12-day bin) and keeps the lowest cloud cover in each
  group; ties break by earliest datetime, so the choice is
  deterministic. Bin origins are fixed: 2023-10-01 for 2024 GS1,
  2024-05-01 for 2024 GS2, 2023-05-01 for 2023 GS2. The 2023 list is
  NOT thinned with a 2024 origin.
- Assets are stored as plain https href strings. An item missing any
  of the seven asset keys is dropped with a warning before thinning,
  so an unusable item can never win a bin and leave it empty.
- Asset trap: "nir" is B08 (10 m) and "nir08" is B8A (20 m). Storing
  the wrong one makes the extraction stage compute moisture indices
  from the wrong band.
- Weather is written exactly as the API returned it, no reshaping.
  Default windows follow the seasons, not the calendar year:
  2024 is 2023-10-01 to 2024-10-31 (GS1 winter starts in Oct 2023)
  and 2023 is 2023-04-01 to 2023-10-31 (GS2 summer); override with
  --start / --end. A calendar-year window would silently drop the
  first three months of the winter season. These defaults match the
  weather files already published in the repo.
- STAC and weather calls retry up to 3 attempts with backoff and fail
  loudly instead of writing a half-empty file.
- Set GDAL_CURL_CA_BUNDLE only if a request actually fails on TLS;
  do not set it pre-emptively.

No credentials are needed for either API.
"""

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

STAC_URL = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-l2a"
CLOUD_COVER_MAX = 40  # team threshold; the reference example shows 60
STAC_LIMIT = 100
BIN_DAYS = 12
WINDOW_DAYS = 30
MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 5

# Region bounding boxes as [min_lon, min_lat, max_lon, max_lat] (WGS84).
# Taken from the verified field tables; printed at the start of every run.
BBOXES = {
    "ZAN": [31.30, 30.48, 31.68, 30.82],   # Zankalon, Sharkia
    "SGZ": [30.90, 31.02, 31.15, 31.38],   # Side Ghazi, Kafr El-Sheikh
    "MLL": [30.70, 27.54, 30.89, 27.80],   # Mallawi, Minya
}
REGIONS_2024 = ["ZAN", "SGZ", "MLL"]
REGIONS_2023 = ["SGZ", "MLL"]  # Zankalon has no 2023 crop map

# (season, start date, end date, bin origin) per year.
SEASONS = {
    2024: [
        ("GS1", "2023-10-01", "2024-04-30", dt.date(2023, 10, 1)),
        ("GS2", "2024-05-01", "2024-10-31", dt.date(2024, 5, 1)),
    ],
    2023: [
        ("GS2", "2023-05-01", "2023-10-31", dt.date(2023, 5, 1)),
    ],
}

ASSET_KEYS = ("red", "green", "nir", "nir08", "rededge1", "swir16", "scl")

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_DAILY = "et0_fao_evapotranspiration,temperature_2m_max,precipitation_sum"
WEATHER_TIMEZONE = "Africa/Cairo"
# Area centroids (latitude, longitude). One centroid per region.
WEATHER_CENTROIDS = {
    "ZAN": (30.615112, 31.4841),
    "SGZ": (31.177504, 31.034483),
    "MLL": (27.676806, 30.797853),
}
WEATHER_DEFAULT_RANGE = {
    2024: ("2023-10-01", "2024-10-31"),
    2023: ("2023-04-01", "2023-10-31"),
}


def resolve_out(name, default_dir):
    """Resolve an --out value: a bare filename lands in default_dir,
    any other path is resolved relative to the repo root."""
    path = Path(name)
    if len(path.parts) == 1:
        return default_dir / name
    return ROOT / path


def post_with_retry(url, payload=None, timeout=120):
    """POST with retries; GET is used when payload is None (paging)."""
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            if payload is None:
                response = requests.get(url, timeout=timeout)
            else:
                response = requests.post(url, json=payload, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except Exception as error:  # noqa: BLE001 - retry then fail loudly
            last_error = error
            print(f"  request attempt {attempt}/{MAX_ATTEMPTS} failed: {error}",
                  flush=True)
            if "SSL" in str(error) or "CERTIFICATE" in str(error).upper():
                print("  hint: this looks like a TLS failure. Only then, set "
                      "GDAL_CURL_CA_BUNDLE (or the requests CA bundle) to a "
                      "CA certificate file that exists.", flush=True)
            if attempt < MAX_ATTEMPTS:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
    raise RuntimeError(f"request failed after {MAX_ATTEMPTS} attempts: "
                       f"{last_error}")


def stac_query_window(bbox, start, end):
    """Query one bounded window, following paging links until exhausted."""
    body = {
        "collections": [COLLECTION],
        "bbox": bbox,
        "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": CLOUD_COVER_MAX}},
        "limit": STAC_LIMIT,
        "fields": {"include": ["id", "properties.datetime",
                                "properties.eo:cloud_cover",
                                "properties.grid:code", "assets"]},
    }
    data = post_with_retry(STAC_URL, payload=body)
    features = data.get("features", [])
    next_url = None
    for link in data.get("links", []):
        if link.get("rel") == "next":
            next_url = link.get("href")
    while next_url:
        data = post_with_retry(next_url)
        features += data.get("features", [])
        next_url = None
        for link in data.get("links", []):
            if link.get("rel") == "next":
                next_url = link.get("href")
    if len(features) >= STAC_LIMIT:
        print(f"  WARNING: window {start}..{end} hit the {STAC_LIMIT} "
              f"result cap; narrow the window", flush=True)
    return features


def split_windows(start, end, window_days=WINDOW_DAYS):
    """Split [start, end] into consecutive windows of window_days days."""
    start_day = dt.date.fromisoformat(start)
    end_day = dt.date.fromisoformat(end)
    windows = []
    cursor = start_day
    while cursor <= end_day:
        window_end = min(cursor + dt.timedelta(days=window_days - 1), end_day)
        windows.append((cursor.isoformat(), window_end.isoformat()))
        cursor = window_end + dt.timedelta(days=1)
    return windows


def thin_to_entries(features, region, season, bin_origin):
    """Thin raw STAC features to normalized scene entries.

    Drops items with a null cloud cover, groups by (grid_code, 12-day
    bin) and keeps the lowest cloud cover per group, ties broken by
    earliest datetime. Items missing any asset key are dropped with a
    warning. Returns normalized entries sorted by datetime.
    """
    bins = {}
    for feature in features:
        props = feature.get("properties", {})
        cloud = props.get("eo:cloud_cover")
        if cloud is None:
            continue
        assets = feature.get("assets", {})
        missing = [name for name in ASSET_KEYS
                   if name not in assets or "href" not in assets[name]]
        if missing:
            # Dropped BEFORE thinning, so an unusable item can never
            # win a bin and leave it empty.
            print(f"  WARNING: dropping {feature.get('id')} "
                  f"(missing assets: {', '.join(missing)})", flush=True)
            continue
        day = dt.date.fromisoformat(props["datetime"][:10])
        bin_index = (day - bin_origin).days // BIN_DAYS
        bin_start = bin_origin + dt.timedelta(days=bin_index * BIN_DAYS)
        key = (props.get("grid:code"), bin_index)
        stamp = props["datetime"]
        if key not in bins or (cloud, stamp) < (bins[key][0], bins[key][1]):
            bins[key] = (cloud, stamp, bin_start, feature)
    entries = []
    for (grid_code, _bin_index), (cloud, _stamp, bin_start, feature) in \
            sorted(bins.items(), key=lambda item: item[1][1]):
        props = feature["properties"]
        assets = feature.get("assets", {})
        hrefs = {name: assets[name]["href"] for name in ASSET_KEYS}
        entries.append({
            "id": feature.get("id"),
            "grid_code": "MGRS-" + str(props.get("grid:code")),
            "datetime": props["datetime"],
            "cloud_cover": cloud,
            "region": region,
            "season": season,
            "bin_start": bin_start.isoformat(),
            "assets": hrefs,
        })
    entries.sort(key=lambda entry: entry["datetime"])
    return entries


def rethin_merged(entries):
    """Re-apply the thinning rule to a merged entry list.

    Groups by (grid_code, bin_start), keeps the lowest cloud cover
    (ties: earliest datetime), drops duplicate ids, sorts by region,
    season, datetime.
    """
    best = {}
    for entry in entries:
        key = (entry["grid_code"], entry["bin_start"])
        stamp = (entry["cloud_cover"], entry["datetime"])
        if key not in best or stamp < (best[key]["cloud_cover"],
                                       best[key]["datetime"]):
            best[key] = entry
    merged = list(best.values())
    seen, unique = set(), []
    for entry in merged:
        if entry["id"] not in seen:
            seen.add(entry["id"])
            unique.append(entry)
    unique.sort(key=lambda e: (e["region"], e["season"], e["datetime"]))
    return unique


def validate_scenes(entries, regions, seasons):
    """Print the validation checks; return True when all pass."""
    ok = True
    for region in regions:
        for season, start, end, _origin in seasons:
            subset = [e for e in entries
                      if e["region"] == region and e["season"] == season]
            if not subset:
                print(f"  CHECK FAIL: {region} {season} has no scenes")
                ok = False
                continue
            first = min(e["datetime"][:10] for e in subset)
            last = max(e["datetime"][:10] for e in subset)
            brackets = first <= start and last >= end
            print(f"  CHECK {region} {season}: {len(subset)} scenes, "
                  f"{first} .. {last}, brackets season window: {brackets}")
            ok = ok and brackets
    ids = [e["id"] for e in entries]
    dup = len(ids) != len(set(ids))
    print(f"  CHECK duplicate ids: {dup}")
    ok = ok and not dup
    bin_keys = [(e["grid_code"], e["bin_start"]) for e in entries]
    dup_bins = len(bin_keys) != len(set(bin_keys))
    print(f"  CHECK two entries sharing one (grid_code, bin): {dup_bins}")
    ok = ok and not dup_bins
    return ok


def run_scenes(args):
    year = args.year
    regions = [args.region] if args.region else (
        REGIONS_2024 if year == 2024 else REGIONS_2023)
    seasons = SEASONS[year]
    if args.season:
        seasons = [s for s in seasons if s[0] == args.season]
        if not seasons:
            print(f"no season {args.season} in year {year}; "
                  f"2023 has GS2 only", file=sys.stderr)
            return 1
    for region in regions:
        print(f"bbox {region}: {BBOXES[region]}")
    entries = []
    for region in regions:
        for season, start, end, origin in seasons:
            features = []
            for win_start, win_end in split_windows(start, end):
                found = stac_query_window(BBOXES[region], win_start, win_end)
                print(f"  {region} {season} {win_start}..{win_end}: "
                      f"{len(found)} scenes", flush=True)
                features += found
            kept = thin_to_entries(features, region, season, origin)
            print(f"  {region} {season}: thinned to {len(kept)} scenes",
                  flush=True)
            entries += kept
    if args.append:
        out_path = resolve_out(args.out, RAW_DIR)
        if out_path.exists():
            existing = json.loads(out_path.read_text())
            print(f"appending to {out_path} ({len(existing)} existing "
                  f"entries)")
            entries = rethin_merged(existing + entries)
    entries.sort(key=lambda e: (e["region"], e["season"], e["datetime"]))
    out_path = resolve_out(args.out, RAW_DIR)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2))
    print(f"wrote {out_path} ({len(entries)} scenes)")
    for region in regions:
        for season, _s, _e, _o in seasons:
            subset = [e for e in entries
                      if e["region"] == region and e["season"] == season]
            if subset:
                dates = sorted(e["datetime"][:10] for e in subset)
                print(f"  {region} {season}: {len(subset)} scenes, "
                      f"{dates[0]} .. {dates[-1]}")
    valid = validate_scenes(entries, regions, seasons)
    print("validation: " + ("PASS" if valid else "FAIL"))
    return 0 if valid else 1


def fetch_weather_file(out_path, lat, lon, start, end):
    """Fetch one daily weather file and write it verbatim."""
    url = (f"{WEATHER_URL}?latitude={lat}&longitude={lon}"
           f"&start_date={start}&end_date={end}"
           f"&daily={WEATHER_DAILY}&timezone=Africa%2FCairo")
    data = post_with_retry(url)
    days = data["daily"]["time"]
    expected = (dt.date.fromisoformat(end)
                - dt.date.fromisoformat(start)).days + 1
    if len(days) != expected:
        print(f"  WARNING: {out_path.name} has {len(days)} days, "
              f"expected {expected}")
    nulls = sum(1 for value in data["daily"]["et0_fao_evapotranspiration"]
                if value is None)
    if nulls:
        print(f"  WARNING: {out_path.name} has {nulls} null et0 values")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data))
    print(f"weather {out_path.name}: fetched {days[0]} -> {days[-1]} "
          f"({len(days)} days)")
    return data


def run_weather(args):
    regions = [args.region] if args.region != "ALL" else (
        REGIONS_2024 if args.year == 2024 else REGIONS_2023)
    start, end = args.start, args.end
    if start is None or end is None:
        default_start, default_end = WEATHER_DEFAULT_RANGE[args.year]
        start = start or default_start
        end = end or default_end
    for region in regions:
        lat, lon = WEATHER_CENTROIDS[region]
        if args.out and args.region != "ALL":
            out_path = resolve_out(args.out, RAW_DIR)
        else:
            out_path = RAW_DIR / (f"wx_{region.lower()}_{args.year}.json")
        print(f"weather {region} centroid ({lat}, {lon}), "
              f"{start} -> {end}")
        fetch_weather_file(out_path, lat, lon, start, end)
    print("done.")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Query Sentinel-2 scenes (STAC) and fetch Open-Meteo "
                    "weather into data/raw/.")
    sub = parser.add_subparsers(dest="command", required=True)

    scenes = sub.add_parser(
        "scenes", help="query STAC, thin scenes, write a scene list")
    scenes.add_argument("--region", choices=["ZAN", "SGZ", "MLL"],
                        help="one region (default: all regions for the year)")
    scenes.add_argument("--season", choices=["GS1", "GS2"],
                        help="one season (default: all seasons for the year)")
    scenes.add_argument("--year", type=int, choices=[2024, 2023],
                        default=2024)
    scenes.add_argument("--out", required=True,
                        help="output filename; a bare name lands in "
                             "data/raw/")
    scenes.add_argument("--append", action="store_true",
                        help="merge into an existing output file instead "
                             "of overwriting it")
    scenes.set_defaults(func=run_scenes)

    weather = sub.add_parser(
        "weather", help="fetch Open-Meteo daily weather for a region")
    weather.add_argument("--region",
                         choices=["ZAN", "SGZ", "MLL", "ALL"], default="ALL")
    weather.add_argument("--year", type=int, choices=[2024, 2023],
                         default=2024)
    weather.add_argument("--out",
                         help="output filename; a bare name lands in "
                              "data/raw/ (single-region mode only)")
    weather.add_argument("--start",
                         help="start date YYYY-MM-DD (default: Jan 1 of "
                              "the year)")
    weather.add_argument("--end",
                         help="end date YYYY-MM-DD (default: Dec 31 of "
                              "the year)")
    weather.set_defaults(func=run_weather)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
