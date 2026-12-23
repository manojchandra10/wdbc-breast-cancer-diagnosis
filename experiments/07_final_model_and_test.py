"""Stage 7. Choice of the final model, its decision threshold, and one evaluation on the locked test set.

The rule for choosing the model was fixed before the test rows were scored.

    Logistic regression is the default, because its weights can be read and
    checked. Another classifier replaces it only if its Brier score in nested
    cross-validation is lower and the 95% interval of the difference excludes
    zero.

The decision threshold comes from out-of-fold probabilities of the development
rows. It is the highest threshold at which at least 98% of the malignant
cases are at or above it. The test rows are scored once, at the end.

Outputs
    results/raw/07_*.csv, results/figures/fig07*.png,
    results/models/final_model.joblib, final_model.json, model_card.md
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wdbc import config, data, evaluation, models, neural, plotting  # noqa: E402
from wdbc.reporting import Summary, make_folders, save_table, sha256  # noqa: E402

DEFAULT_CHOICE = "Logistic regression"
KERAS_CANDIDATE = "Network on all 30 features (16 units, Adam, early stopping)"
N_BOOTSTRAP = 2000               # resamples for the intervals on the test set and for the stability of the weights
N_PERMUTATIONS = 5               # shuffles of each feature group in every fold
CALIBRATION_BINS = [0.0, 0.05, 0.25, 0.75, 0.95, 1.0]
TRAIN_SHARES = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]


def choose_model():
    """Apply the selection rule to the nested cross-validation results of stages 5 and 6."""
    tuned = pd.read_csv(config.RESULTS_RAW / "05_paired_tests_against_logistic_regression.csv")
    keras_tests = pd.read_csv(config.RESULTS_RAW / "06_paired_tests_against_logistic_regression.csv")
    challengers = pd.concat([tuned[tuned["metric"] == "brier"], keras_tests[(keras_tests["metric"] == "brier") & (keras_tests["model"] == KERAS_CANDIDATE)]],
                            ignore_index=True)[["model", "mean_difference", "ci_low", "ci_high", "p_value"]]
    challengers["beats_logistic_regression"] = challengers["ci_high"] < 0
    challengers["worse_than_logistic_regression"] = challengers["ci_low"] > 0
    winners = challengers[challengers["beats_logistic_regression"]].sort_values("mean_difference")
    chosen = winners["model"].iloc[0] if len(winners) else DEFAULT_CHOICE
    return chosen, challengers


def fit_final(x, y):
    """Logistic regression with C chosen by 5-fold search on all development rows, then refitted on all of them."""
    pipeline, grid = models.tuning_spaces()[DEFAULT_CHOICE]
    inner = StratifiedKFold(n_splits=config.INNER_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    search = GridSearchCV(clone(pipeline), grid, cv=inner, scoring="neg_brier_score", refit=True).fit(x, y)
    by_c = pd.DataFrame({"C": [params["model__C"] for params in search.cv_results_["params"]], "brier": -search.cv_results_["mean_test_score"]})
    return search.best_estimator_, float(search.best_params_["model__C"]), by_c


def scores_with_intervals(y, probability, threshold):
    """Scores on one set of cases, with Wilson intervals for the shares and bootstrap intervals for AUC and Brier."""
    scores = evaluation.classification_scores(y, probability, threshold)
    rows = []
    for name, successes, n in (("sensitivity", scores["tp"], scores["tp"] + scores["fn"]), ("specificity", scores["tn"], scores["tn"] + scores["fp"]),
                               ("accuracy", scores["tp"] + scores["tn"], len(y)), ("precision", scores["tp"], scores["tp"] + scores["fp"])):
        low, high = evaluation.wilson_interval(successes, n)
        rows.append({"score": name, "value": successes / n if n else np.nan, "ci_low": low, "ci_high": high, "numerator": successes, "denominator": n})
    for name, function in (("roc_auc", roc_auc_score), ("brier", brier_score_loss)):
        low, high = evaluation.bootstrap_interval(y, probability, function, N_BOOTSTRAP)
        rows.append({"score": name, "value": function(y, probability), "ci_low": low, "ci_high": high, "numerator": np.nan, "denominator": len(y)})
    return pd.DataFrame(rows), scores


def calibration_table(y, probability):
    """Mean predicted probability against the observed share of malignant cases, in bands of predicted probability."""
    band = pd.cut(probability, CALIBRATION_BINS, include_lowest=True)
    table = pd.DataFrame({"band": band, "predicted": probability, "malignant": y}).groupby("band", observed=True).agg(
        predictions=("malignant", "size"), mean_predicted_probability=("predicted", "mean"), observed_share_malignant=("malignant", "mean"))
    return table.reset_index().assign(band=lambda t: t["band"].astype(str))


def grouped_importance(final, x, y, splits, groups, seed=config.RANDOM_STATE):
    """Loss of accuracy and of Brier score on held-out folds when all columns of a group are shuffled together."""
    rng = np.random.default_rng(seed)
    rows = []
    for repeat, fold, train, test in splits:
        model = clone(final).fit(x.iloc[train], y[train])
        held_out = x.iloc[test]
        base = evaluation.classification_scores(y[test], evaluation.malignancy_probability(model, held_out))
        for group, columns in groups.items():
            for _ in range(N_PERMUTATIONS):
                shuffled = held_out.copy()
                shuffled[columns] = held_out[columns].to_numpy()[rng.permutation(len(held_out))]
                scores = evaluation.classification_scores(y[test], evaluation.malignancy_probability(model, shuffled))
                rows.append({"group": group, "repeat": repeat, "fold": fold, "fall_in_accuracy": base["accuracy"] - scores["accuracy"],
                             "rise_in_brier": scores["brier"] - base["brier"], "fall_in_auc": base["roc_auc"] - scores["roc_auc"]})
    table = pd.DataFrame(rows).groupby("group", sort=False)[["fall_in_accuracy", "rise_in_brier", "fall_in_auc"]].mean()
    table["features"] = [len(columns) for columns in groups.values()]
    return table.sort_values("rise_in_brier", ascending=False)


def weight_stability(final, x, y, n_resamples=N_BOOTSTRAP // 10, seed=config.RANDOM_STATE):
    """Weights of the final model and how they move when the development rows are resampled."""
    rng = np.random.default_rng(seed)
    fitted = final.named_steps["model"].coef_.ravel()
    draws = []
    for _ in range(n_resamples):
        rows = np.concatenate([rng.choice(np.flatnonzero(y == label), int((y == label).sum())) for label in (0, 1)])
        draws.append(clone(final).fit(x.iloc[rows], y[rows]).named_steps["model"].coef_.ravel())
    draws = np.array(draws)
    table = pd.DataFrame({"feature": config.FEATURES, "weight": fitted, "sd_over_resamples": draws.std(axis=0),
                          "share_of_resamples_with_the_same_sign": (np.sign(draws) == np.sign(fitted)).mean(axis=0)})
    return table.reindex(table["weight"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def figure_test(y_test, probability, threshold, at_half, at_threshold, calibration):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    ax = axes[0]
    bins = np.linspace(0, 1, 21)
    for label in (0, 1):
        ax.hist(probability[y_test == label], bins=bins, color=plotting.CLASS_COLOURS[label], alpha=0.8, edgecolor="white", linewidth=0.4)
    for value, text, height in ((0.5, "0.5", 0.93), (threshold, f"{threshold:.2f}", 0.82)):
        ax.axvline(value, color=plotting.INK, lw=1.2, ls="--" if value == 0.5 else "-")
        ax.text(value + 0.012, height, text, transform=ax.get_xaxis_transform(), fontsize=8.5)
    ax.set_yscale("symlog", linthresh=5); ax.set_yticks([0, 1, 2, 5, 10, 20, 50]); ax.set_yticklabels([0, 1, 2, 5, 10, 20, 50])
    ax.set_xlabel("Predicted probability of malignancy"); ax.set_ylabel("Test cases (compressed scale above 5)")
    ax.text(0.30, 0.60, "Benign", transform=ax.transAxes, fontsize=9, bbox={"facecolor": plotting.COLOUR_BENIGN, "alpha": 0.35, "edgecolor": "none", "pad": 2})
    ax.text(0.30, 0.50, "Malignant", transform=ax.transAxes, fontsize=9, bbox={"facecolor": plotting.COLOUR_MALIGNANT, "alpha": 0.35, "edgecolor": "none", "pad": 2})
    ax.set_title(f"Probabilities of the {len(y_test)} test cases", fontsize=10)

    ax = axes[1]
    fpr, tpr, _ = roc_curve(y_test, probability)
    ax.plot(fpr, tpr, color=plotting.INK, lw=1.8)
    for scores, label, position in ((at_threshold, f"threshold {threshold:.2f}", (0.115, 0.925)), (at_half, "threshold 0.5", (0.075, 0.845))):
        point = (scores["fp"] / (scores["fp"] + scores["tn"]), scores["tp"] / (scores["tp"] + scores["fn"]))
        ax.scatter(*point, s=46, color=plotting.COLOUR_MALIGNANT, zorder=3, edgecolor="white", linewidth=0.8)
        alarms = "false alarm" if scores["fp"] == 1 else "false alarms"
        ax.annotate(f"{label}\n{scores['fn']} missed, {scores['fp']} {alarms}", point, xytext=position, fontsize=8.5, va="top",
                    arrowprops={"arrowstyle": "-", "color": plotting.INK_SOFT, "lw": 0.8})
    ax.set_xlim(-0.01, 0.4); ax.set_ylim(0.6, 1.01)
    ax.set_xlabel("False positive rate (1 - specificity)"); ax.set_ylabel("Sensitivity")
    ax.set_title(f"ROC curve on the test set, upper left corner\n(AUC {roc_auc_score(y_test, probability):.3f})", fontsize=10)

    ax = axes[2]
    ax.plot([0, 1], [0, 1], color=plotting.NEUTRAL, lw=1.0)
    ax.plot(calibration["mean_predicted_probability"], calibration["observed_share_malignant"], color=plotting.INK, marker="o", lw=1.6)
    offsets = [(8, -4), (8, -11), (8, -11), (-46, 4), (-26, -44)]
    for (_, row), offset in zip(calibration.iterrows(), offsets):
        ax.annotate(f"n = {int(row['predictions'])}", (row["mean_predicted_probability"], row["observed_share_malignant"]), xytext=offset,
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("Mean predicted probability in the band"); ax.set_ylabel("Share of cases that are malignant")
    ax.set_title("Calibration, out-of-fold predictions\nof the development rows", fontsize=10)
    fig.tight_layout()
    return plotting.save(fig, config.RESULTS_FIG, "fig07a_test_set")


def figure_importance(by_measurement, weights):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
    ordered = by_measurement.sort_values("rise_in_brier")
    left.barh(range(len(ordered)), ordered["rise_in_brier"], color=plotting.INK, height=0.6)
    for i, value in enumerate(ordered["rise_in_brier"]):
        left.text(max(value, 0) + ordered["rise_in_brier"].max() * 0.02, i, f"{value:+.3f}", va="center", fontsize=8.5)
    left.set_yticks(range(len(ordered))); left.set_yticklabels([name.replace("_", " ") for name in ordered.index], color=plotting.INK)
    left.set_xlim(min(0, ordered["rise_in_brier"].min()) - 0.002, ordered["rise_in_brier"].max() * 1.2); left.grid(axis="y", visible=False)
    left.set_xlabel("Rise in Brier score on held-out folds when the three\ncolumns of a measurement are shuffled together")
    left.set_title("Loss of the model without each measurement", fontsize=10)

    top = weights.head(12).iloc[::-1]
    colours = [plotting.INK if share >= 0.95 else plotting.NEUTRAL for share in top["share_of_resamples_with_the_same_sign"]]
    right.barh(range(len(top)), top["weight"], xerr=top["sd_over_resamples"], color=colours, height=0.6, error_kw={"ecolor": plotting.INK_SOFT, "lw": 1})
    right.axvline(0, color=plotting.NEUTRAL, lw=1.0)
    right.set_yticks(range(len(top))); right.set_yticklabels([plotting.pretty(name) for name in top["feature"]], color=plotting.INK, fontsize=8.5)
    right.grid(axis="y", visible=False)
    note = ("All twelve keep their sign in at least 95% of resamples." if all(colour == plotting.INK for colour in colours)
            else "Bars in grey change sign in more than 5% of resamples.")
    right.set_xlabel(f"Weight on the standardised feature. {note}\nWhiskers show one standard deviation over resamples")
    right.set_title("The twelve largest weights of the final model", fontsize=10)
    fig.tight_layout()
    return plotting.save(fig, config.RESULTS_FIG, "fig07b_importance")


def model_card(facts):
    """Text of the model card, filled with the numbers of this run."""
    return f"""# Model card. Logistic regression for WDBC diagnosis

**Purpose.** A worked example of a complete, checked modelling pipeline on a public teaching data set. The model is not a medical device and must not be used for diagnosis.

**Data.** Breast Cancer Wisconsin (Diagnostic), 569 fine needle aspirates described by 30 measurements of cell nuclei. {facts['n_development']} rows were used for development and {facts['n_test']} were locked away for one final test.

**Model.** Standardisation followed by L2-penalised logistic regression with C = {facts['C']:g}. Inputs are the 30 features in the order given in `final_model.json`.

**Decision rule.** A case is flagged as malignant when its predicted probability is at least {facts['threshold']:.3f}. The threshold was set on out-of-fold predictions of the development rows so that at least {config.TARGET_SENSITIVITY:.0%} of malignant cases are flagged.

**Performance on the locked test set ({facts['n_test']} cases, {facts['n_test_malignant']} malignant), scored once.**

| | At the chosen threshold | At 0.5 |
|---|---|---|
| Malignant cases missed | {facts['fn_threshold']} of {facts['n_test_malignant']} | {facts['fn_half']} of {facts['n_test_malignant']} |
| Benign cases flagged | {facts['fp_threshold']} of {facts['n_test_benign']} | {facts['fp_half']} of {facts['n_test_benign']} |
| Sensitivity (95% interval) | {facts['sens_threshold']:.3f} ({facts['sens_threshold_low']:.3f} to {facts['sens_threshold_high']:.3f}) | {facts['sens_half']:.3f} ({facts['sens_half_low']:.3f} to {facts['sens_half_high']:.3f}) |
| Specificity (95% interval) | {facts['spec_threshold']:.3f} ({facts['spec_threshold_low']:.3f} to {facts['spec_threshold_high']:.3f}) | {facts['spec_half']:.3f} ({facts['spec_half_low']:.3f} to {facts['spec_half_high']:.3f}) |

Area under the ROC curve {facts['auc']:.3f} ({facts['auc_low']:.3f} to {facts['auc_high']:.3f}). Brier score {facts['brier']:.4f}.

**Limits.**

- The test set has {facts['n_test_malignant']} malignant cases, so the sensitivity is known only to within the interval shown.
- All cases come from one data set, built by one group of authors with one procedure for measuring the nuclei and donated in 1995. Nothing is known about performance on data collected elsewhere.
- {facts['share_malignant']:.0%} of the cases in the data are malignant. With a different mix of cases the predicted probabilities would need recalibration.
- Several features are near-duplicates of each other. Single weights of the model are therefore unstable and should not be read as effects of single measurements.

**Reproduction.** `python run_all.py` rebuilds the model. Versions used are scikit-learn {sklearn.__version__} and the packages pinned in `requirements.txt`. SHA-256 of the raw data file {facts['data_sha256']}.
"""


def main():
    warnings.filterwarnings("ignore")
    make_folders()
    plotting.use_style()
    summary = Summary("STAGE 7. FINAL MODEL AND LOCKED TEST SET")
    x, y, x_test, y_test = data.development_and_test()

    # --- A. Choice of the model ----------------------------------------------
    chosen, challengers = choose_model()
    save_table(challengers, "07_model_selection")
    summary.add("A. Brier score of each candidate minus that of tuned logistic regression in nested cross-validation (negative would be better)",
                challengers.round(4))
    summary.add("A. Model chosen by the rule", f"{chosen}. Candidates that beat logistic regression by the rule: {int(challengers['beats_logistic_regression'].sum())}. "
                                               f"Candidates that are worse by the same standard: {int(challengers['worse_than_logistic_regression'].sum())}.")
    if chosen != DEFAULT_CHOICE:
        raise SystemExit(f"The rule selects '{chosen}'. This stage is written for logistic regression and needs to be extended before it can continue.")

    # --- B. Final fit and decision threshold ---------------------------------
    final, best_c, by_c = fit_final(x, y)
    save_table(by_c, "07_brier_by_C")
    summary.add("B. Cross-validated Brier score of logistic regression by C, all development rows (5-fold)", by_c.set_index("C").T.round(4))
    saved = np.load(config.DATA_PROCESSED / "oof_tuned_models.npz")
    out_of_fold = saved[DEFAULT_CHOICE][:config.NESTED_REPEATS]
    pooled_y, pooled_probability = np.tile(y, len(out_of_fold)), out_of_fold.ravel()
    threshold = evaluation.threshold_for_sensitivity(pooled_y, pooled_probability, config.TARGET_SENSITIVITY)
    points = evaluation.operating_points(pooled_y, pooled_probability, [0.5, threshold])
    points.insert(0, "rule", ["threshold 0.5", f"threshold for {config.TARGET_SENSITIVITY:.0%} sensitivity"])
    points["malignant_missed_per_repeat"], points["benign_flagged_per_repeat"] = points["fn"] / len(out_of_fold), points["fp"] / len(out_of_fold)
    save_table(points, "07_thresholds_on_development_rows")
    summary.add(f"B. C chosen {best_c:g}. Decision threshold from {len(pooled_y)} out-of-fold predictions ({len(out_of_fold)} repeats of {len(y)} development rows, "
                f"{int(y.sum())} malignant)", points.drop(columns=["fn", "fp"]).round(4))

    # --- C. Calibration on the development rows ------------------------------
    calibration = calibration_table(pooled_y, pooled_probability)
    save_table(calibration, "07_calibration_out_of_fold")
    summary.add("C. Calibration of the out-of-fold probabilities", calibration.round(4))

    # --- D. The locked test set, scored once ---------------------------------
    probability = evaluation.malignancy_probability(final, x_test)
    test_predictions = pd.DataFrame({"malignant": y_test, "probability_malignant": probability, "flagged_at_0.5": probability >= 0.5,
                                     "flagged_at_chosen_threshold": probability >= threshold})
    save_table(test_predictions, "07_test_predictions")
    table_half, at_half = scores_with_intervals(y_test, probability, 0.5)
    table_threshold, at_threshold = scores_with_intervals(y_test, probability, threshold)
    test_table = table_threshold.merge(table_half, on="score", suffixes=("_chosen_threshold", "_at_0.5"))
    save_table(test_table, "07_test_scores")
    confusion = pd.DataFrame([{"rule": f"chosen threshold {threshold:.3f}", **{k: at_threshold[k] for k in ("tn", "fp", "fn", "tp")}},
                              {"rule": "threshold 0.5", **{k: at_half[k] for k in ("tn", "fp", "fn", "tp")}}]).set_index("rule")
    save_table(confusion, "07_test_confusion", index=True)
    summary.add(f"D. Locked test set, {len(y_test)} cases of which {int(y_test.sum())} malignant. Counts of benign cleared (tn), benign flagged (fp), "
                "malignant missed (fn) and malignant found (tp)", confusion)
    summary.add("D. Scores on the test set with 95% intervals (Wilson for shares, bootstrap for AUC and Brier)",
                test_table[["score", "value_chosen_threshold", "ci_low_chosen_threshold", "ci_high_chosen_threshold", "value_at_0.5", "ci_low_at_0.5", "ci_high_at_0.5"]].round(4))

    nested = pd.read_csv(config.RESULTS_RAW / "05_nested_cv_fold_scores.csv")
    nested = nested[nested["model"] == DEFAULT_CHOICE]
    agreement = pd.DataFrame({"nested_cv_mean": nested[["accuracy", "sensitivity", "specificity", "roc_auc", "brier"]].mean(),
                              "lowest_fold": nested[["accuracy", "sensitivity", "specificity", "roc_auc", "brier"]].min(),
                              "highest_fold": nested[["accuracy", "sensitivity", "specificity", "roc_auc", "brier"]].max(),
                              "test_set_at_0.5": [at_half["accuracy"], at_half["sensitivity"], at_half["specificity"], at_half["roc_auc"], at_half["brier"]]})
    save_table(agreement, "07_cross_validation_against_test", index=True)
    summary.add("D. Prediction of nested cross-validation for logistic regression against the result on the test set (threshold 0.5 in both)", agreement.round(4))

    # Every other candidate on the test set, for the record. None of this played a part in the choice.
    record = [{"model": f"{DEFAULT_CHOICE} (final model)", **{k: at_half[k] for k in ("accuracy", "sensitivity", "specificity", "roc_auc", "brier", "fn", "fp")}}]
    inner = StratifiedKFold(n_splits=config.INNER_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    for name, (pipeline, grid) in models.tuning_spaces().items():
        if name == DEFAULT_CHOICE:
            continue
        search = GridSearchCV(clone(pipeline), grid, cv=inner, scoring="neg_brier_score", n_jobs=2).fit(x, y)
        scores = evaluation.classification_scores(y_test, evaluation.malignancy_probability(search.best_estimator_, x_test))
        record.append({"model": name, **{k: scores[k] for k in ("accuracy", "sensitivity", "specificity", "roc_auc", "brier", "fn", "fp")}})
    network = Pipeline([("scale", StandardScaler()), ("model", neural.KerasMLP(hidden=(16,), optimizer="adam", learning_rate=0.01, epochs=300, batch_size=16,
                                                                               early_stopping=True, validation_fraction=0.2, patience=15))]).fit(x, y)
    scores = evaluation.classification_scores(y_test, evaluation.malignancy_probability(network, x_test))
    record.append({"model": "Keras network on all 30 features", **{k: scores[k] for k in ("accuracy", "sensitivity", "specificity", "roc_auc", "brier", "fn", "fp")}})
    record = pd.DataFrame(record).set_index("model")
    record["errors"] = record["fn"] + record["fp"]
    save_table(record, "07_all_candidates_on_test", index=True)
    summary.add("D. All candidates on the test set at threshold 0.5, each tuned on the development rows. Shown for the record. The choice was made before",
                record.round(4))

    # --- E. What the model uses ------------------------------------------------
    splits = evaluation.cv_splits(y)
    by_measurement = grouped_importance(final, x, y, splits, {m: [f"{m}_{s}" for s in config.STATISTICS] for m in config.MEASUREMENTS})
    by_statistic = grouped_importance(final, x, y, splits, {s: [f"{m}_{s}" for m in config.MEASUREMENTS] for s in config.STATISTICS})
    size_group = {"radius, perimeter and area together": [f"{m}_{s}" for m in ("radius", "perimeter", "area") for s in config.STATISTICS],
                  "concavity and concave points together": [f"{m}_{s}" for m in ("concavity", "concave_points") for s in config.STATISTICS]}
    by_family = grouped_importance(final, x, y, splits, size_group)
    save_table(by_measurement, "07_importance_by_measurement", index=True)
    save_table(by_statistic, "07_importance_by_statistic", index=True)
    save_table(by_family, "07_importance_by_family", index=True)
    summary.add("E. Loss on held-out folds when the three columns of one measurement are shuffled together", by_measurement.round(4))
    summary.add("E. Loss when the ten columns of one kind of summary are shuffled together", by_statistic.round(4))
    summary.add("E. Loss when correlated measurements are shuffled as one family", by_family.round(4))
    weights = weight_stability(final, x, y)
    save_table(weights, "07_weights")
    stable = weights["share_of_resamples_with_the_same_sign"] >= 0.95
    summary.add("E. Weights of the final model on the standardised features, with their stability over bootstrap resamples of the development rows", weights.round(4))
    summary.add("E. Stability of the signs", pd.Series({"weights": len(weights), "negative_weights": int((weights["weight"] < 0).sum()),
                                                        "weights_with_the_same_sign_in_95_percent_of_resamples": int(stable.sum()),
                                                        "resamples": N_BOOTSTRAP // 10}))

    # --- F. The errors -----------------------------------------------------------
    wrong = (out_of_fold >= 0.5) != (y[None, :] == 1)
    share_wrong = wrong.mean(axis=0)
    other = {name: ((saved[name][:config.NESTED_REPEATS] >= 0.5) != (y[None, :] == 1)).mean(axis=0) for name in models.LAB_MODEL_NAMES if name != DEFAULT_CHOICE}
    always = share_wrong == 1
    standardised = pd.DataFrame(StandardScaler().fit_transform(x), columns=config.FEATURES)
    errors = pd.Series({"development_cases": len(y), "never_misclassified": int((share_wrong == 0).sum()), "misclassified_in_some_repeats": int(((share_wrong > 0) & ~always).sum()),
                        "misclassified_in_every_repeat": int(always.sum()), "of_which_malignant_missed": int((always & (y == 1)).sum()),
                        "of_which_benign_flagged": int((always & (y == 0)).sum()),
                        "also_misclassified_in_every_repeat_by_all_six_other_tuned_models": int((always & np.all([v == 1 for v in other.values()], axis=0)).sum()),
                        "misclassified_in_every_repeat_by_at_least_one_other_model": int((always & np.any([v == 1 for v in other.values()], axis=0)).sum())})
    save_table(errors.rename("value").to_frame(), "07_error_persistence", index=True)
    summary.add("F. Errors of logistic regression on the development rows over the repeats of nested cross-validation (threshold 0.5)", errors)
    keys = ["radius_worst", "concave_points_worst", "texture_worst", "smoothness_worst"]
    profile = pd.DataFrame({"malignant, missed in every repeat": standardised.loc[always & (y == 1), keys].mean(),
                            "malignant, other": standardised.loc[~always & (y == 1), keys].mean(),
                            "benign, flagged in every repeat": standardised.loc[always & (y == 0), keys].mean(),
                            "benign, other": standardised.loc[~always & (y == 0), keys].mean()})
    save_table(profile, "07_error_profile", index=True)
    summary.add("F. Mean standardised value of four features in the persistent errors and in the other cases", profile.round(2))
    test_errors = test_predictions[(test_predictions["flagged_at_0.5"] != (test_predictions["malignant"] == 1)) |
                                   (test_predictions["flagged_at_chosen_threshold"] != (test_predictions["malignant"] == 1))].copy()
    test_errors["kind_at_0.5"] = np.where(test_errors["flagged_at_0.5"] == (test_errors["malignant"] == 1), "correct",
                                           np.where(test_errors["malignant"] == 1, "malignant missed", "benign flagged"))
    test_errors["kind_at_chosen_threshold"] = np.where(test_errors["flagged_at_chosen_threshold"] == (test_errors["malignant"] == 1), "correct",
                                                        np.where(test_errors["malignant"] == 1, "malignant missed", "benign flagged"))
    save_table(test_errors, "07_test_errors")
    summary.add("F. Test cases that are misclassified under either threshold",
                test_errors[["malignant", "probability_malignant", "kind_at_0.5", "kind_at_chosen_threshold"]].round(4).reset_index(drop=True))

    # --- G. Learning curve -------------------------------------------------------
    sizes, _, validation_brier = learning_curve(clone(final), x, y, train_sizes=TRAIN_SHARES, scoring="neg_brier_score",
                                                cv=RepeatedStratifiedKFold(n_splits=config.CV_FOLDS, n_repeats=config.NESTED_REPEATS, random_state=config.RANDOM_STATE))
    _, _, validation_accuracy = learning_curve(clone(final), x, y, train_sizes=TRAIN_SHARES, scoring="accuracy",
                                               cv=RepeatedStratifiedKFold(n_splits=config.CV_FOLDS, n_repeats=config.NESTED_REPEATS, random_state=config.RANDOM_STATE))
    curve = pd.DataFrame({"training_rows": sizes, "brier": -validation_brier.mean(axis=1), "accuracy": validation_accuracy.mean(axis=1)})
    save_table(curve, "07_learning_curve")
    summary.add("G. Held-out scores of the final model when it is trained on part of the rows", curve.round(4))

    # --- H. Saved model and model card -------------------------------------------
    joblib.dump(final, config.RESULTS_MODELS / "final_model.joblib")
    get = test_table.set_index("score")
    facts = {"n_development": len(y), "n_test": len(y_test), "n_test_malignant": int(y_test.sum()), "n_test_benign": int((y_test == 0).sum()),
             "share_malignant": float(np.concatenate([y, y_test]).mean()), "C": best_c, "threshold": threshold,
             "fn_threshold": at_threshold["fn"], "fp_threshold": at_threshold["fp"], "fn_half": at_half["fn"], "fp_half": at_half["fp"],
             "sens_threshold": get.loc["sensitivity", "value_chosen_threshold"], "sens_threshold_low": get.loc["sensitivity", "ci_low_chosen_threshold"],
             "sens_threshold_high": get.loc["sensitivity", "ci_high_chosen_threshold"], "sens_half": get.loc["sensitivity", "value_at_0.5"],
             "sens_half_low": get.loc["sensitivity", "ci_low_at_0.5"], "sens_half_high": get.loc["sensitivity", "ci_high_at_0.5"],
             "spec_threshold": get.loc["specificity", "value_chosen_threshold"], "spec_threshold_low": get.loc["specificity", "ci_low_chosen_threshold"],
             "spec_threshold_high": get.loc["specificity", "ci_high_chosen_threshold"], "spec_half": get.loc["specificity", "value_at_0.5"],
             "spec_half_low": get.loc["specificity", "ci_low_at_0.5"], "spec_half_high": get.loc["specificity", "ci_high_at_0.5"],
             "auc": get.loc["roc_auc", "value_at_0.5"], "auc_low": get.loc["roc_auc", "ci_low_at_0.5"], "auc_high": get.loc["roc_auc", "ci_high_at_0.5"],
             "brier": get.loc["brier", "value_at_0.5"], "data_sha256": sha256(config.RAW_FILE)}
    metadata = {"model": "StandardScaler + LogisticRegression", "C": best_c, "threshold": threshold, "target_sensitivity": config.TARGET_SENSITIVITY,
                "positive_class": "malignant", "features": config.FEATURES, "scikit_learn": sklearn.__version__,
                "development_rows": len(y), "test_rows": len(y_test), "raw_file_sha256": facts["data_sha256"]}
    (config.RESULTS_MODELS / "final_model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (config.RESULTS_MODELS / "model_card.md").write_text(model_card({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in facts.items()}))
    summary.add("H. Files written", "results/models/final_model.joblib, final_model.json and model_card.md")

    figure_test(y_test, probability, threshold, at_half, at_threshold, calibration)
    figure_importance(by_measurement, weights)
    summary.write("07_final_model_and_test")


if __name__ == "__main__":
    main()
