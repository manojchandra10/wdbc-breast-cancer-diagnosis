"""Load, check and split the WDBC table.

The raw file has one row per fine needle aspirate. The columns are an ID,
the diagnosis (M or B) and 30 measurements. Two raw column names contain a
space and one is misspelt, so the loader renames all of them to one pattern.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

# Names in the raw file that differ from the tidy pattern "<measurement>_<statistic>".
RAW_MEASUREMENT_NAMES = {"concave points": "concave_points", "fractual dimension": "fractal_dimension"}


def tidy_name(raw_name):
    """Turn a raw column name such as 'fractual dimension_se' into 'fractal_dimension_se'."""
    measurement, _, statistic = raw_name.rpartition("_")
    return f"{RAW_MEASUREMENT_NAMES.get(measurement, measurement)}_{statistic}"


def load_raw(path=config.RAW_FILE):
    """Read the raw file as it was supplied."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. See data/README.md for the two ways to obtain it.")
    return pd.read_csv(path, index_col=False)


def tidy(raw):
    """Rename the columns, code the diagnosis as 1 for malignant and 0 for benign, and order the features."""
    table = raw.rename(columns={"ID": "id", "Diagnosis": "diagnosis"})
    table = table.rename(columns={name: tidy_name(name) for name in table.columns if name not in ("id", "diagnosis")})
    missing = [name for name in config.FEATURES if name not in table.columns]
    if missing:
        raise ValueError(f"Columns missing from the raw file: {missing}")
    table["malignant"] = (table["diagnosis"] == config.POSITIVE_CLASS).astype(int)
    return table[["id", "diagnosis", "malignant"] + config.FEATURES]


def check_table(table):
    """Checks that the tidy table has the documented shape and content. Returns one row per check."""
    features = table[config.FEATURES]
    worst_below_mean = sum(int((table[f"{m}_worst"] < table[f"{m}_mean"]).sum()) for m in config.MEASUREMENTS)
    worst_equals_mean = np.all([table[f"{m}_worst"] == table[f"{m}_mean"] for m in config.MEASUREMENTS], axis=0)
    zero_concavity = (table["concavity_mean"] == 0)
    checks = [
        ("rows", len(table) == config.N_ROWS, f"{len(table)} rows, {config.N_ROWS} documented"),
        ("feature columns", features.shape[1] == 30, f"{features.shape[1]} feature columns"),
        ("no missing values", int(table.isna().sum().sum()) == 0, f"{int(table.isna().sum().sum())} missing cells"),
        ("unique IDs", not table["id"].duplicated().any(), f"{int(table['id'].duplicated().sum())} repeated IDs"),
        ("no repeated measurement rows", not features.duplicated().any(), f"{int(features.duplicated().sum())} repeated rows"),
        ("diagnosis is M or B", set(table["diagnosis"]) == {"M", "B"}, f"values {sorted(set(table['diagnosis']))}"),
        ("all features numeric", all(pd.api.types.is_numeric_dtype(t) for t in features.dtypes), "30 float columns"),
        ("no negative values", bool((features >= 0).all().all()), f"{int((features < 0).sum().sum())} negative cells"),
        ("worst is never below mean", worst_below_mean == 0, f"{worst_below_mean} cells where worst < mean"),
        ("rows with worst equal to mean in all ten measurements", True, f"{int(worst_equals_mean.sum())} rows (kept)"),
        ("rows with zero concavity", True, f"{int(zero_concavity.sum())} rows, "
                                           f"{int(table.loc[zero_concavity, 'malignant'].sum())} of them malignant (kept)"),
    ]
    return pd.DataFrame(checks, columns=["check", "passed", "detail"])


def add_split(table, test_fraction=config.TEST_FRACTION, seed=config.RANDOM_STATE):
    """Mark each row as development or test. The split is stratified by diagnosis."""
    development, test = train_test_split(np.arange(len(table)), test_size=test_fraction, random_state=seed,
                                         stratify=table["malignant"])
    table = table.copy()
    table["split"] = "development"
    table.loc[test, "split"] = "test"
    return table


def load_processed():
    """The tidy table written by stage 1."""
    path = config.DATA_PROCESSED / "wdbc.parquet"
    if not path.exists():
        raise FileNotFoundError("Run experiments/01_load_and_check.py first.")
    return pd.read_parquet(path)


def development_and_test():
    """Feature tables and labels for the development rows and for the locked test rows."""
    table = load_processed()
    development = table[table["split"] == "development"].reset_index(drop=True)
    test = table[table["split"] == "test"].reset_index(drop=True)
    return (development[config.FEATURES], development["malignant"].to_numpy(),
            test[config.FEATURES], test["malignant"].to_numpy())


def measurement_of(feature):
    """'concave_points_worst' -> 'concave_points'."""
    return feature.rpartition("_")[0]


def statistic_of(feature):
    """'concave_points_worst' -> 'worst'."""
    return feature.rpartition("_")[2]
