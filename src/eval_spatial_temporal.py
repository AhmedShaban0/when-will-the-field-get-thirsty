"""
Module : Task 6 - Spatial & Temporal Transfer Evaluation (Stage 1 ML, classification)

Inputs  : features_2024.csv, features_2023.csv   (Task 3, schema in hub section 12.3)
Outputs : transfer_results.csv            (spatial + transfer modes)
          temporal_results.csv            (temporal mode)
          temporal_within_year.csv        (temporal mode: within-year reference on the SAME class set)
          *_class_counts.csv              (per-crop train/test field counts for every row, for the write-up)

Three modes:
  spatial   west block -> east block (and back), per region and season, split taken from the `block` column
  transfer  region -> region, zero-shot, per season (never GS1 -> GS2)
  temporal  train 2024, test 2023, per region, identical feature columns, no year feature

Every run asserts that no field (area, location_id) is on both sides of a split BEFORE training.
Model and features are the Task 5 configuration, frozen: HistGradientBoosting + median imputer, RICH (28).

Commands:
  python src/eval_spatial_temporal.py spatial  --features features_2024.csv --out transfer_results.csv
  python src/eval_spatial_temporal.py transfer --features features_2024.csv --pairs ZAN:SGZ,SGZ:ZAN,ZAN:MLL,SGZ:MLL,ZAN+SGZ:MLL --out transfer_results.csv --append
  python src/eval_spatial_temporal.py temporal --train features_2024.csv --test features_2023.csv --region SGZ --out temporal_results.csv
  python src/eval_spatial_temporal.py temporal --train features_2024.csv --test features_2023.csv --region MLL --out temporal_results.csv --append
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

# ndvi_d180 is empty for summer crops; the imputer skips it on purpose
warnings.filterwarnings("ignore", message="Skipping features without any observed values")

# ============================ CONFIG (changes are announced in the team channel) ============================
SEED = 42
MIN_FIELDS = 5      # a crop needs >= MIN_FIELDS fields on EACH side to be scored (our choice, needs team approval)
LOW_N_WARN = 30     # fewer test fields than this is "a hint, not a result"

BASE9 = ["peak_ndvi", "peak_day", "slope_up", "slope_down", "season_length",
         "n_cuts", "ndvi_day60", "ndwi_july", "curve_var"]
RICH = BASE9 + ["n_cuts_raw", "plateau_len", "ndvi_d30", "ndvi_d90", "ndvi_d120", "ndvi_d150",
                "ndvi_d180", "auc", "days_above_06", "max_rise", "ndre_peak", "ndre_day60",
                "ndre_var", "ndre_mean", "ndmi_peak", "ndmi_day60", "ndmi_var", "ndmi_mean",
                "ndmi_min"]
NOT_FEATURES = ["location_id", "area", "block", "season", "crop", "year", "n_dates"]
MODEL_INFO = {"model": "HistGradientBoosting", "featureset": "RICH"}

TRANSFER_COLS = ["direction", "train_region", "test_region", "train_season", "test_season",
                 "model", "featureset", "macro_f1", "balanced_accuracy", "n_train_fields",
                 "n_test_fields", "n_classes_evaluated", "class_set_restriction"]
TEMPORAL_COLS = ["region", "train_season", "test_season", "model", "featureset", "macro_f1",
                 "balanced_accuracy", "n_train_fields", "n_test_fields", "class_set_restriction"]
WITHIN_COLS = ["region", "season", "model", "featureset", "macro_f1", "balanced_accuracy",
               "n_classes_evaluated", "class_set_restriction"]
TRANSFER_KEY = ["direction", "train_region", "test_region", "train_season", "test_season"]
TEMPORAL_KEY = ["region", "train_season", "test_season"]
WITHIN_KEY = ["region", "season"]
# ============================================================================================================


def check_feature_config():
    assert len(RICH) == 28 and len(set(RICH)) == 28, "RICH must be 28 unique features"
    assert not set(RICH) & set(NOT_FEATURES), "ids / year / n_dates must never reach the model"
    assert "year" not in RICH


def load_features(path):
    df = pd.read_csv(path)
    required = ["area", "location_id", "block", "season", "crop"] + RICH
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}")
    return df


def make_model():
    """Task 5 configuration, unchanged."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=SEED),
    )


_PIXEL_NOTE_SHOWN = False


def pixel_keys(df):
    """(region, row, col) parsed from location_id = region_season_block_row_col. None if the format differs."""
    parts = df.location_id.astype(str).str.rsplit("_", n=2, expand=True)
    if parts.shape[1] != 3:
        return None
    r = pd.to_numeric(parts[1], errors="coerce")
    c = pd.to_numeric(parts[2], errors="coerce")
    if r.isna().any() or c.isna().any():
        return None
    return set(zip(df.area, r.astype(int), c.astype(int)))


def leak_check(train, test, strict_pixels=True):
    """Assert an empty train/test field intersection BEFORE training. Returns the number of shared pixels."""
    shared = set(zip(train.area, train.location_id)) & set(zip(test.area, test.location_id))
    assert not shared, f"LEAK: {len(shared)} fields on both sides"
    k_tr, k_te = pixel_keys(train), pixel_keys(test)
    if k_tr is None or k_te is None:
        global _PIXEL_NOTE_SHOWN
        if not _PIXEL_NOTE_SHOWN:
            print("  [note] location_id is not region_season_block_row_col: pixel-level check skipped "
                  "(only the (area, location_id) check runs)")
            _PIXEL_NOTE_SHOWN = True
        return None
    px = k_tr & k_te
    if strict_pixels:
        assert not px, f"LEAK: {len(px)} physical pixels (region,row,col) on both sides"
    return len(px)


def restrict_classes(train, test, classes=None):
    """Crops present on both sides with >= MIN_FIELDS fields each. Every dropped crop states why."""
    n_tr, n_te = train.crop.value_counts(), test.crop.value_counts()
    kept, dropped, rows = [], [], []
    for c in sorted(set(n_tr.index) | set(n_te.index)):
        a, b = int(n_tr.get(c, 0)), int(n_te.get(c, 0))
        if a == 0:
            why = "absent_train"
        elif b == 0:
            why = "absent_test"
        elif a < MIN_FIELDS or b < MIN_FIELDS:
            why = f"<{MIN_FIELDS}_fields"
        elif classes is not None and c not in classes:
            why = "outside_reference_set"
        else:
            why = None
        (dropped.append(f"{c}[{why}]") if why else kept.append(c))
        rows.append({"crop": c, "n_train_fields": a, "n_test_fields": b, "kept": why is None})
    restriction = f"kept={'+'.join(kept) or 'none'}; dropped={'+'.join(dropped) or 'none'}"
    return kept, restriction, pd.DataFrame(rows)


def n_fields(df):
    return int(df[["area", "location_id"]].drop_duplicates().shape[0])


def evaluate(train, test, classes=None, strict_pixels=True):
    """Returns (result dict or None, per-crop counts DataFrame)."""
    leak_check(train, test, strict_pixels)                       # 1) grouping assertion
    kept, restriction, counts = restrict_classes(train, test, classes)   # 2) class set
    if len(kept) < 2:
        print(f"  skipped: fewer than 2 evaluable classes ({restriction})")
        return None, counts
    train, test = train[train.crop.isin(kept)], test[test.crop.isin(kept)]
    model = make_model().fit(train[RICH], train.crop)           # 3) fit on train, score on test
    pred = model.predict(test[RICH])
    res = {
        "macro_f1": round(f1_score(test.crop, pred, labels=kept, average="macro"), 4),
        "balanced_accuracy": round(balanced_accuracy_score(test.crop, pred), 4),
        "n_train_fields": n_fields(train),
        "n_test_fields": n_fields(test),
        "n_classes_evaluated": len(kept),
        "class_set_restriction": restriction,
    }
    if res["n_test_fields"] < LOW_N_WARN:
        print(f"  [warning] only {res['n_test_fields']} test fields: a hint, not a result")
    return res, counts


def write_table(df, path, cols, key, append):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df[cols]
    if append and path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True).drop_duplicates(key, keep="last")
    df.to_csv(path, index=False)
    print(f"saved {path} ({len(df)} rows)")


def counts_path(out):
    out = Path(out)
    return out.with_name(out.stem + "_class_counts.csv")


def tag(counts, meta):
    c = counts.copy()
    for i, (k, v) in enumerate(meta.items()):
        c.insert(i, k, v)
    return c


# ----------------------------------------------------------------------------- modes
def run_spatial(args):
    f = load_features(args.features)
    regions = args.regions.split(",") if args.regions else sorted(f.area.unique())
    rows, cnts = [], []
    for region in regions:
        for season in sorted(f.season.unique()):
            part = f[(f.area == region) & (f.season == season)]
            if part.empty:
                continue
            for a, b in [("west", "east"), ("east", "west")]:
                direction = f"spatial_{a}_to_{b}"
                print(f"{direction} | {region} {season}")
                res, cnt = evaluate(part[part.block == a], part[part.block == b])
                meta = {"direction": direction, "train_region": region, "test_region": region,
                        "train_season": season, "test_season": season}
                cnts.append(tag(cnt, meta))
                if res:
                    rows.append({**meta, **MODEL_INFO, **res})
    out = pd.DataFrame(rows)
    write_table(out, args.out, TRANSFER_COLS, TRANSFER_KEY, args.append)
    write_table(pd.concat(cnts), counts_path(args.out), list(cnts[0].columns),
                TRANSFER_KEY + ["crop"], args.append)
    print(out.drop(columns=["model", "featureset"]).to_string(index=False))


def run_transfer(args):
    f = load_features(args.features)
    rows, cnts = [], []
    for pair in args.pairs.split(","):
        src, dst = pair.split(":")
        srcs, dsts = src.split("+"), dst.split("+")
        assert not set(srcs) & set(dsts), f"{pair}: train and test regions overlap"
        for season in sorted(f.season.unique()):     # same season on both sides, never GS1 -> GS2
            part = f[f.season == season]
            print(f"{src}_to_{dst} | {season}")
            res, cnt = evaluate(part[part.area.isin(srcs)], part[part.area.isin(dsts)])
            meta = {"direction": f"{src}_to_{dst}", "train_region": src, "test_region": dst,
                    "train_season": season, "test_season": season}
            cnts.append(tag(cnt, meta))
            if res:
                rows.append({**meta, **MODEL_INFO, **res})
    out = pd.DataFrame(rows)
    write_table(out, args.out, TRANSFER_COLS, TRANSFER_KEY, args.append)
    write_table(pd.concat(cnts), counts_path(args.out), list(cnts[0].columns),
                TRANSFER_KEY + ["crop"], args.append)
    print(out.drop(columns=["model", "featureset"]).to_string(index=False))


def run_temporal(args):
    f24, f23 = load_features(args.train), load_features(args.test)
    print("features used (no year):", RICH)
    print("year in the features?", "year" in RICH)
    region = args.region
    rows, within, cnts = [], [], []
    for season in sorted(set(f24.season) & set(f23.season)):
        train = f24[(f24.area == region) & (f24.season == season)]
        test = f23[(f23.area == region) & (f23.season == season)]
        print(f"temporal | {region} 2024_{season} -> 2023_{season}")
        # the same physical pixel in both years is reported (not asserted): it is the open question for the team
        res, cnt = evaluate(train, test, strict_pixels=False)
        shared_px = leak_check(train, test, strict_pixels=False)
        if shared_px:
            print(f"  [note] {shared_px} physical pixels (region,row,col) appear in both years")
        meta = {"region": region, "train_season": f"2024_{season}", "test_season": f"2023_{season}"}
        cnts.append(tag(cnt, meta))
        if not res:
            continue
        rows.append({**meta, **MODEL_INFO, **res})
        # within-year reference on the SAME class set, so the drop is like-for-like
        kept = set(cnt.loc[cnt.kept, "crop"])
        refs = [evaluate(train[train.block == a], train[train.block == b], classes=kept)[0]
                for a, b in [("west", "east"), ("east", "west")]]
        if all(refs):
            within.append({"region": region, "season": season, **MODEL_INFO,
                           "macro_f1": round(np.mean([r["macro_f1"] for r in refs]), 4),
                           "balanced_accuracy": round(np.mean([r["balanced_accuracy"] for r in refs]), 4),
                           "n_classes_evaluated": refs[0]["n_classes_evaluated"],
                           "class_set_restriction": refs[0]["class_set_restriction"]})
    out = pd.DataFrame(rows)
    write_table(out, args.out, TEMPORAL_COLS, TEMPORAL_KEY, args.append)
    within_out = args.within_out or Path(args.out).with_name("temporal_within_year.csv")
    if within:
        write_table(pd.DataFrame(within), within_out, WITHIN_COLS, WITHIN_KEY, args.append)
    write_table(pd.concat(cnts), counts_path(args.out), list(cnts[0].columns),
                TEMPORAL_KEY + ["crop"], args.append)
    print(out.drop(columns=["model", "featureset"]).to_string(index=False))


def main():
    check_feature_config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)

    s = sub.add_parser("spatial", help="west block -> east block, per region and season")
    s.add_argument("--features", required=True)
    s.add_argument("--regions", help="comma list, default all regions in the file")
    s.add_argument("--out", required=True)
    s.add_argument("--append", action="store_true")
    s.set_defaults(fn=run_spatial)

    t = sub.add_parser("transfer", help="region -> region zero-shot, per season")
    t.add_argument("--features", required=True)
    t.add_argument("--pairs", required=True, help="e.g. ZAN:SGZ,SGZ:ZAN,ZAN+SGZ:MLL")
    t.add_argument("--out", required=True)
    t.add_argument("--append", action="store_true")
    t.set_defaults(fn=run_transfer)

    m = sub.add_parser("temporal", help="train 2024, test 2023, one region")
    m.add_argument("--train", required=True)
    m.add_argument("--test", required=True)
    m.add_argument("--region", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--within-out", help="default: temporal_within_year.csv next to --out")
    m.add_argument("--append", action="store_true")
    m.set_defaults(fn=run_temporal)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
