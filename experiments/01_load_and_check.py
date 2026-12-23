"""Stage 1. Load the raw file, check it, tidy the column names and set the test set aside.

Outputs
    data/processed/wdbc.parquet
    results/raw/01_*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wdbc import config, data  # noqa: E402
from wdbc.reporting import Summary, make_folders, save_table, sha256  # noqa: E402


def geometry_checks(table):
    """How closely perimeter and area follow from the radius, as they would for a circle."""
    radius, perimeter, area = table["radius_mean"], table["perimeter_mean"], table["area_mean"]
    rows = []
    for name, ratio in (("perimeter / (2 pi radius)", perimeter / (2 * np.pi * radius)), ("area / (pi radius squared)", area / (np.pi * radius ** 2))):
        rows.append({"ratio": name, "minimum": ratio.min(), "median": ratio.median(), "maximum": ratio.max()})
    return pd.DataFrame(rows)


def main():
    make_folders()
    summary = Summary("STAGE 1. LOAD AND CHECK")
    raw = data.load_raw()
    inventory = pd.DataFrame([{"file": config.RAW_FILE.name, "bytes": config.RAW_FILE.stat().st_size, "rows": len(raw),
                               "columns": raw.shape[1], "sha256": sha256(config.RAW_FILE)}])
    save_table(inventory, "01_file_inventory")
    summary.add("Raw file", inventory.T)

    renamed = pd.DataFrame({"raw_name": [c for c in raw.columns if c not in ("ID", "Diagnosis")]})
    renamed["tidy_name"] = renamed["raw_name"].map(data.tidy_name)
    renamed = renamed[renamed["raw_name"] != renamed["tidy_name"]]
    save_table(renamed, "01_renamed_columns")
    summary.add("Columns renamed (a space in the name, or the misspelling 'fractual')", renamed)

    table = data.tidy(raw)
    checks = data.check_table(table)
    save_table(checks, "01_data_checks")
    summary.add("Checks on the table", checks)
    if not checks["passed"].all():
        raise SystemExit("A data check failed. See results/raw/01_data_checks.csv.")

    geometry = geometry_checks(table)
    save_table(geometry, "01_geometry_checks")
    summary.add("Radius, perimeter and area measure nearly the same thing", geometry.round(3))

    table = data.add_split(table)
    table.to_parquet(config.DATA_PROCESSED / "wdbc.parquet", index=False)
    counts = table.groupby(["split", "diagnosis"]).size().unstack()
    counts["total"] = counts.sum(axis=1)
    counts["share_malignant"] = counts["M"] / counts["total"]
    counts.loc["all rows"] = [int((table["diagnosis"] == "B").sum()), int((table["diagnosis"] == "M").sum()), len(table),
                              float(table["malignant"].mean())]
    save_table(counts, "01_class_counts_by_split", index=True)
    summary.add(f"Class counts. The test set is {config.TEST_FRACTION:.0%} of the rows, stratified by diagnosis, seed {config.RANDOM_STATE}",
                counts)

    ranges = table[config.FEATURES].describe().T[["min", "50%", "max", "mean", "std"]].rename(columns={"50%": "median"})
    ranges["skewness"] = table[config.FEATURES].skew()
    save_table(ranges, "01_feature_ranges", index=True)
    summary.add("Range of each feature, all rows", ranges)
    summary.write("01_load_and_check")


if __name__ == "__main__":
    main()
