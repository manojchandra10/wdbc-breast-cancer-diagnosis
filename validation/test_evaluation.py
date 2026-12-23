"""Metrics, cross-validation, paired tests and intervals."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wdbc import evaluation


@pytest.fixture(scope="module")
def toy():
    x, y = make_classification(n_samples=200, n_features=6, n_informative=3, weights=[0.63], random_state=0)
    return pd.DataFrame(x * [1, 10, 100, 1000, 1, 1], columns=list("abcdef")), y


def test_scores_of_a_hand_made_case():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    probability = np.array([0.9, 0.8, 0.6, 0.2, 0.7, 0.4, 0.3, 0.2, 0.1, 0.0])
    scores = evaluation.classification_scores(y, probability)
    assert (scores["tp"], scores["fn"], scores["fp"], scores["tn"]) == (3, 1, 1, 5)
    assert scores["sensitivity"] == pytest.approx(3 / 4) and scores["specificity"] == pytest.approx(5 / 6)
    assert scores["precision"] == pytest.approx(3 / 4) and scores["f1"] == pytest.approx(3 / 4)
    assert scores["accuracy"] == pytest.approx(0.8) and scores["balanced_accuracy"] == pytest.approx((3 / 4 + 5 / 6) / 2)
    assert scores["brier"] == pytest.approx(np.mean((probability - y) ** 2))
    assert scores["roc_auc"] == pytest.approx(19.5 / 24)          # 19 of 24 pairs ranked correctly and one tie counted as half
    lowered = evaluation.classification_scores(y, probability, threshold=0.2)
    assert lowered["fn"] == 0 and lowered["fp"] == 4


def test_every_row_is_tested_once_in_each_repeat_with_the_class_mix_kept(toy):
    _, y = toy
    splits = evaluation.cv_splits(y, folds=5, repeats=3)
    assert len(splits) == 15
    for repeat in range(3):
        tested = np.concatenate([test for r, _, _, test in splits if r == repeat])
        assert sorted(tested) == list(range(len(y)))
    shares = [y[test].mean() for _, _, _, test in splits]
    assert max(shares) - min(shares) < 0.06


def test_first_repeats_do_not_depend_on_the_number_of_repeats(toy):
    _, y = toy
    few, many = evaluation.cv_splits(y, repeats=2), evaluation.cv_splits(y, repeats=5)
    assert all(np.array_equal(a[3], b[3]) for a, b in zip(few, many[:len(few)]))


class Recorder(ClassifierMixin, BaseEstimator):
    """Stands in for a classifier and records how far the columns it receives are from mean zero."""
    seen = []

    def fit(self, x, y):
        self.classes_ = np.array([0, 1])
        Recorder.seen.append(float(np.abs(np.asarray(x).mean(axis=0)).max()))
        return self

    def predict_proba(self, x):
        return np.tile([0.5, 0.5], (len(x), 1))


def test_the_scaler_is_fitted_on_the_training_rows_of_each_fold(toy):
    x, y = toy
    Recorder.seen = []
    evaluation.cross_validate("spy", Pipeline([("scale", StandardScaler()), ("model", Recorder())]), x, y, evaluation.cv_splits(y, repeats=1))
    # Training rows scaled with their own means have mean zero. With a scaler fitted on all rows they would not.
    assert len(Recorder.seen) == 5 and max(Recorder.seen) < 1e-9
    all_rows = StandardScaler().fit_transform(x)
    train = evaluation.cv_splits(y, repeats=1)[0][2]
    assert np.abs(all_rows[train].mean(axis=0)).max() > 1e-3


def test_out_of_fold_probabilities_cover_every_row(toy):
    x, y = toy
    scores, out_of_fold = evaluation.cross_validate("lr", Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())]), x, y,
                                                    evaluation.cv_splits(y, repeats=2))
    assert out_of_fold.shape == (2, len(y)) and not np.isnan(out_of_fold).any()
    assert scores["n_test"].sum() == 2 * len(y) and (scores["tp"] + scores["fn"] + scores["tn"] + scores["fp"] == scores["n_test"]).all()


def test_nested_cross_validation_chooses_settings_in_every_outer_fold(toy):
    x, y = toy
    splits = evaluation.cv_splits(y, repeats=1)
    pipeline = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])
    scores, out_of_fold, choices = evaluation.nested_cross_validate("lr", pipeline, {"model__C": [0.01, 1.0]}, x, y, splits, inner_folds=3)
    assert len(choices) == 5 and set(choices["C"]) <= {"0.01", "1.0"}
    assert (scores["inner_best_score"] <= 0).all() and not np.isnan(out_of_fold).any()


def fold_scores(a, b, n_train=80, n_test=20):
    frames = [pd.DataFrame({"model": name, "repeat": np.arange(len(values)) // 5, "fold": np.arange(len(values)) % 5,
                            "n_train": n_train, "n_test": n_test, "brier": values, "accuracy": values})
              for name, values in (("a", a), ("b", b))]
    return pd.concat(frames, ignore_index=True)


def test_corrected_test_matches_the_formula():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.05, 0.01, 10), rng.normal(0.04, 0.01, 10)
    result = evaluation.corrected_paired_test(fold_scores(a, b), "a", "b", "brier")
    difference = a - b
    standard_error = np.sqrt((1 / 10 + 20 / 80) * difference.var(ddof=1))
    assert result["mean_difference"] == pytest.approx(difference.mean())
    assert result["t"] == pytest.approx(difference.mean() / standard_error)
    assert result["p_value"] == pytest.approx(2 * stats.t.sf(abs(difference.mean() / standard_error), 9))
    plain = stats.ttest_rel(a, b).pvalue
    assert result["p_value"] > plain                      # the correction can only make the test more cautious


def test_direction_of_better_follows_the_metric():
    a, b = np.full(10, 0.9), np.full(10, 0.8)
    a[0] = 0.95
    scores = fold_scores(a, b)
    assert evaluation.corrected_paired_test(scores, "a", "b", "accuracy")["share_of_folds_better"] == 1.0
    assert evaluation.corrected_paired_test(scores, "a", "b", "brier")["share_of_folds_better"] == 0.0


def test_rounding_noise_counts_as_no_difference():
    a = np.linspace(0.9, 0.95, 10)
    result = evaluation.corrected_paired_test(fold_scores(a, a + 1e-16), "a", "b", "accuracy")
    assert result["mean_difference"] == 0 and result["p_value"] == 1.0


def test_holm_adjustment():
    assert evaluation.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert evaluation.holm_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_wilson_interval_against_a_textbook_value():
    low, high = evaluation.wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4) and high == pytest.approx(0.9433, abs=1e-4)
    low, high = evaluation.wilson_interval(10, 10)
    assert high == pytest.approx(1.0) and low == pytest.approx(0.7225, abs=1e-4)      # an observed 100% still has an informative lower limit


def test_threshold_keeps_the_required_share_of_malignant_cases():
    rng = np.random.default_rng(2)
    y = np.r_[np.ones(100), np.zeros(150)].astype(int)
    probability = np.r_[rng.permutation(np.linspace(0.02, 1.0, 100)), rng.uniform(0, 0.6, 150)]
    threshold = evaluation.threshold_for_sensitivity(y, probability, 0.98)
    assert ((probability >= threshold) & (y == 1)).sum() == 98
    higher = np.nextafter(threshold, 1)
    assert ((probability >= higher) & (y == 1)).sum() < 98   # any higher threshold would miss too many


def test_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    probability = np.clip(y * 0.6 + rng.uniform(0, 0.4, 300), 0, 1)
    brier = float(np.mean((probability - y) ** 2))
    low, high = evaluation.bootstrap_interval(y, probability, lambda a, b: float(np.mean((b - a) ** 2)), n_resamples=300)
    assert low < brier < high
