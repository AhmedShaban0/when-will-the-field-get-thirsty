"""
Module : Task 6 per-crop diagnostics (confusion matrix + per-crop F1) for transfer directions
Inputs : features_2024.csv
Outputs: transfer_per_crop.csv  (direction, season, crop, f1, n_test, n_predicted_as_crop)
         prints one confusion matrix per direction
Command: python src/per_crop_diagnostics.py --features features_2024.csv --pairs ZAN:SGZ,SGZ:ZAN,ZAN:MLL,SGZ:MLL,ZAN+SGZ:MLL --out transfer_per_crop.csv
Uses exactly the model, features and class restriction of eval_spatial_temporal.py.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).parent))
import eval_spatial_temporal as E


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--pairs", required=True)
    p.add_argument("--out", default="transfer_per_crop.csv")
    a = p.parse_args()
    f = E.load_features(a.features)
    rows = []
    for pair in a.pairs.split(","):
        src, dst = pair.split(":")
        for season in sorted(f.season.unique()):
            part = f[f.season == season]
            tr, te = part[part.area.isin(src.split("+"))], part[part.area.isin(dst.split("+"))]
            E.leak_check(tr, te)
            kept, _, _ = E.restrict_classes(tr, te)
            if len(kept) < 2:
                continue
            tr, te = tr[tr.crop.isin(kept)], te[te.crop.isin(kept)]
            pred = E.make_model().fit(tr[E.RICH], tr.crop).predict(te[E.RICH])
            cm = pd.DataFrame(confusion_matrix(te.crop, pred, labels=kept), index=kept, columns=kept)
            print(f"\n== {src}->{dst} {season} (rows = true crop, columns = predicted)\n{cm}")
            f1s = f1_score(te.crop, pred, labels=kept, average=None, zero_division=0)
            for c, v in zip(kept, f1s):
                rows.append({"direction": f"{src}_to_{dst}", "season": season, "crop": c,
                             "f1": round(v, 4), "n_test": int((te.crop == c).sum()),
                             "n_predicted_as_crop": int((pred == c).sum())})
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
