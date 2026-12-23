"""Write data/raw/WDBC.csv from the copy of the data set that ships with scikit-learn.

    python data/make_wdbc_csv.py

The file gets the column names of the teaching copy used in the labs, so
every stage and every notebook runs on it unchanged. The 30 feature columns
and the diagnosis are identical to the teaching copy, value for value and
row for row. The scikit-learn copy has no sample IDs, so the ID column holds
the row number. No stage uses the ID.
"""
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

TARGET = Path(__file__).resolve().parent / "raw" / "WDBC.csv"
MEASUREMENTS = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity", "concave points", "symmetry",
                "fractual dimension"]          # spelt as in the teaching copy


def build():
    bunch = load_breast_cancer()
    columns = [f"{measurement}_{statistic}" for statistic in ("mean", "se", "worst") for measurement in MEASUREMENTS]
    table = pd.DataFrame(bunch.data, columns=columns)
    table.insert(0, "Diagnosis", ["M" if label == 0 else "B" for label in bunch.target])      # scikit-learn codes malignant as 0
    table.insert(0, "ID", range(1, len(table) + 1))
    return table


if __name__ == "__main__":
    if TARGET.exists():
        raise SystemExit(f"{TARGET} already exists. Delete it first if you want to rebuild it.")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    build().to_csv(TARGET, index=False)
    print(f"Wrote {TARGET} with {len(build())} rows.")
