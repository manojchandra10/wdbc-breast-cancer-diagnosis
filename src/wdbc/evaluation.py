"""Cross-validation, metrics and paired comparison of classifiers.

Malignant is the positive class throughout, coded 1. Every classifier is
scored on its predicted probability of malignancy. The predicted class is
"malignant" when that probability is at or above a threshold, 0.5 unless a
stage says otherwise.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold

from . import config

METRICS = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc", "brier", "log_loss"]
LOWER_IS_BETTER = {"brier", "log_loss", "fn", "fp", "errors"}
PROBABILITY_FLOOR = 1e-15          # log loss is undefined at 0 and 1, so probabilities are clipped to this distance from them
FLOAT_NOISE = 1e-12                # differences between fold scores below this are rounding and count as zero


def confusion_counts(y_true, y_pred):
    """True negatives, false positives, false negatives and true positives, with malignant as positive."""
    y_true, y_pred = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    return (int((~y_true & ~y_pred).sum()), int((~y_true & y_pred).sum()),
            int((y_true & ~y_pred).sum()), int((y_true & y_pred).sum()))


def classification_scores(y_true, probability, threshold=0.5):
    """Scores of one set of predicted probabilities of malignancy."""
    y_true, probability = np.asarray(y_true), np.asarray(probability, dtype=float)
    tn, fp, fn, tp = confusion_counts(y_true, probability >= threshold)
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    clipped = np.clip(probability, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    both_classes = 0 < y_true.sum() < len(y_true)
    return {
        "accuracy": (tp + tn) / len(y_true),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
        "roc_auc": float(roc_auc_score(y_true, probability)) if both_classes else np.nan,
        "brier": float(np.mean((probability - y_true) ** 2)),
        "log_loss": float(-np.mean(y_true * np.log(clipped) + (1 - y_true) * np.log(1 - clipped))),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def malignancy_probability(model, x):
    """Predicted probability of the malignant class from a fitted classifier."""
    return np.asarray(model.predict_proba(x))[:, list(model.classes_).index(1)]


def cv_splits(y, folds=config.CV_FOLDS, repeats=config.CV_REPEATS, seed=config.RANDOM_STATE):
    """Repeated stratified K-fold splits as a list of (repeat, fold, train rows, test rows)."""
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    return [(i // folds, i % folds, train, test) for i, (train, test) in enumerate(splitter.split(np.zeros(len(y)), y))]


def take(x, rows):
    """Rows of a data frame or of an array, by position."""
    return x.iloc[rows] if hasattr(x, "iloc") else x[rows]


def cross_validate(name, estimator, x, y, splits, threshold=0.5):
    """Score one classifier on every split.

    The estimator is cloned and fitted again in every fold, so any scaling,
    selection or projection inside it is learned from the training rows only.
    Returns the fold scores and the out-of-fold probabilities, one row per repeat.
    """
    y = np.asarray(y)
    rows = []
    out_of_fold = np.full((max(repeat for repeat, _, _, _ in splits) + 1, len(y)), np.nan)
    for repeat, fold, train, test in splits:
        model = clone(estimator).fit(take(x, train), y[train])
        probability = malignancy_probability(model, take(x, test))
        out_of_fold[repeat, test] = probability
        rows.append({"model": name, "repeat": repeat, "fold": fold, "n_train": len(train), "n_test": len(test),
                     **classification_scores(y[test], probability, threshold)})
    return pd.DataFrame(rows), out_of_fold


def nested_cross_validate(name, estimator, grid, x, y, splits, inner_folds=config.INNER_FOLDS, scoring="neg_brier_score",
                          seed=config.RANDOM_STATE, n_jobs=1):
    """Cross-validation in which the settings are chosen again inside every training fold.

    The outer score then includes the cost of choosing, so it is a fair
    estimate for "this classifier, tuned in this way". The best inner score
    is kept as well, because the gap between the two shows how flattering it
    is to report the score that was used to pick the settings.
    """
    y = np.asarray(y)
    rows, choices = [], []
    out_of_fold = np.full((max(repeat for repeat, _, _, _ in splits) + 1, len(y)), np.nan)
    for repeat, fold, train, test in splits:
        inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed + repeat)
        search = GridSearchCV(clone(estimator), grid, cv=inner, scoring=scoring, n_jobs=n_jobs, refit=True)
        search.fit(take(x, train), y[train])
        probability = malignancy_probability(search.best_estimator_, take(x, test))
        out_of_fold[repeat, test] = probability
        rows.append({"model": name, "repeat": repeat, "fold": fold, "n_train": len(train), "n_test": len(test),
                     **classification_scores(y[test], probability), "inner_best_score": float(search.best_score_)})
        choices.append({"model": name, "repeat": repeat, "fold": fold,
                        **{key.split("__")[-1]: str(value) for key, value in search.best_params_.items()}})
    return pd.DataFrame(rows), out_of_fold, pd.DataFrame(choices)


def summarise(fold_scores):
    """Mean of every score per model, the spread of accuracy across repeats and the mean number of errors per repeat."""
    grouped = fold_scores.groupby("model", sort=False)
    summary = grouped[METRICS].mean()
    per_repeat = fold_scores.groupby(["model", "repeat"], sort=False)
    summary["accuracy_sd_across_repeats"] = per_repeat["accuracy"].mean().groupby("model", sort=False).std()
    counts = per_repeat[["fn", "fp"]].sum().groupby("model", sort=False).mean()
    summary["missed_malignant_per_repeat"] = counts["fn"]
    summary["false_alarms_per_repeat"] = counts["fp"]
    summary["folds"] = grouped.size()
    return summary


def corrected_paired_test(fold_scores, model, reference, metric="brier"):
    """Paired comparison of two models over the same repeated K-fold splits.

    Fold scores from repeated cross-validation are not independent, because
    the training sets overlap. The plain paired t-test is then too confident.
    This is the corrected resampled t-test of Nadeau and Bengio (2003), which
    inflates the variance by the factor 1/J + n_test/n_train, where J is the
    number of folds in total.
    """
    a = fold_scores[fold_scores["model"] == model].sort_values(["repeat", "fold"])
    b = fold_scores[fold_scores["model"] == reference].sort_values(["repeat", "fold"])
    difference = a[metric].to_numpy() - b[metric].to_numpy()
    difference[np.abs(difference) < FLOAT_NOISE] = 0.0          # two runs that differ only in the last floating-point digits are equal
    j = len(difference)
    ratio = float((a["n_test"] / a["n_train"]).mean())
    mean, variance = difference.mean(), difference.var(ddof=1)
    standard_error = np.sqrt((1 / j + ratio) * variance)
    t = mean / standard_error if standard_error > 0 else 0.0
    half_width = stats.t.ppf(0.975, j - 1) * standard_error
    better = difference < 0 if metric in LOWER_IS_BETTER else difference > 0
    return {"model": model, "reference": reference, "metric": metric, "mean_difference": mean,
            "ci_low": mean - half_width, "ci_high": mean + half_width, "t": t,
            "p_value": float(2 * stats.t.sf(abs(t), j - 1)) if standard_error > 0 else 1.0,
            "share_of_folds_better": float(better.mean()), "share_of_folds_tied": float((difference == 0).mean())}


def paired_tests(fold_scores, reference, metric="brier"):
    """Every model against one reference, with Holm-adjusted p-values for the family."""
    names = [name for name in fold_scores["model"].unique() if name != reference]
    table = pd.DataFrame([corrected_paired_test(fold_scores, name, reference, metric) for name in names])
    table["p_holm"] = holm_adjust(table["p_value"])
    return table


def holm_adjust(p_values):
    """Holm step-down adjustment for a family of p-values."""
    p = np.asarray(p_values, dtype=float)
    order, m = np.argsort(p), len(p)
    adjusted, running = np.empty(m), 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def wilson_interval(successes, n, level=0.95):
    """Wilson score interval for a proportion. It behaves well near 0 and 1, where the usual interval fails."""
    if n == 0:
        return np.nan, np.nan
    z = stats.norm.ppf(0.5 + level / 2)
    share = successes / n
    centre = (share + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half_width = z * np.sqrt(share * (1 - share) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def bootstrap_interval(y_true, probability, score, n_resamples=2000, level=0.95, seed=config.RANDOM_STATE):
    """Percentile bootstrap interval for a score of predicted probabilities, resampled within each class."""
    y_true, probability = np.asarray(y_true), np.asarray(probability)
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    values = []
    for _ in range(n_resamples):
        rows = np.concatenate([rng.choice(positive, len(positive)), rng.choice(negative, len(negative))])
        values.append(score(y_true[rows], probability[rows]))
    return tuple(np.quantile(values, [(1 - level) / 2, 0.5 + level / 2]))


def threshold_for_sensitivity(y_true, probability, target=config.TARGET_SENSITIVITY):
    """The highest threshold at which at least `target` of the malignant cases are at or above it."""
    positive_scores = np.sort(np.asarray(probability)[np.asarray(y_true) == 1])
    misses_permitted = int(np.floor((1 - target) * len(positive_scores) + 1e-9))
    return float(positive_scores[misses_permitted])


def operating_points(y_true, probability, thresholds):
    """Sensitivity, specificity and error counts at each threshold."""
    rows = []
    for threshold in thresholds:
        scores = classification_scores(y_true, probability, threshold)
        rows.append({"threshold": threshold, **{key: scores[key] for key in ("sensitivity", "specificity", "precision", "fn", "fp")}})
    return pd.DataFrame(rows)
