"""Tests of the loader, the tidy table, the checks and the split."""
import numpy as np
import pandas as pd
import pytest

from wdbc import config, data


def test_raw_names_are_tidied():
    assert data.tidy_name("fractual dimension_se") == "fractal_dimension_se"
    assert data.tidy_name("concave points_worst") == "concave_points_worst"
    assert data.tidy_name("radius_mean") == "radius_mean"
    assert data.measurement_of("concave_points_worst") == "concave_points" and data.statistic_of("concave_points_worst") == "worst"


def test_tidy_table_has_the_documented_shape(bundled_raw):
    table = data.tidy(bundled_raw)
    assert table.shape == (569, 33)
    assert list(table.columns[3:]) == config.FEATURES and len(config.FEATURES) == 30
    assert int(table["malignant"].sum()) == 212 and set(table["malignant"]) == {0, 1}
    assert (table["malignant"] == (table["diagnosis"] == "M")).all()


def test_every_check_passes_on_the_real_data(bundled_raw):
    checks = data.check_table(data.tidy(bundled_raw))
    assert checks["passed"].all()


def test_a_missing_column_is_reported(bundled_raw):
    with pytest.raises(ValueError, match="radius_mean"):
        data.tidy(bundled_raw.drop(columns=["radius_mean"]))


def test_split_is_stratified_and_repeatable(bundled_raw):
    table = data.tidy(bundled_raw)
    first, second = data.add_split(table), data.add_split(table)
    assert (first["split"] == second["split"]).all()
    counts = first.groupby("split")["malignant"].agg(["size", "sum"])
    assert counts.loc["development"].tolist() == [455, 170] and counts.loc["test"].tolist() == [114, 42]


@pytest.mark.skipif(not config.RAW_FILE.exists(), reason="data/raw/WDBC.csv is not shipped")
def test_raw_file_equals_the_scikit_learn_copy(bundled_raw):
    raw = pd.read_csv(config.RAW_FILE, index_col=False)
    assert list(raw.columns) == list(bundled_raw.columns)
    assert (raw["Diagnosis"] == bundled_raw["Diagnosis"]).all()
    assert np.array_equal(raw.iloc[:, 2:].to_numpy(), bundled_raw.iloc[:, 2:].to_numpy())
