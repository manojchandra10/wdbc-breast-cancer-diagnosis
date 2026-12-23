"""Stage 4. Comparison of the seven classifiers of Labs 3 and 4 with the settings of the lab sheets.

    A. The seven classifiers on standardised features, next to two simple baselines.
    B. Paired tests against logistic regression.
    C. The effect of standardising the features, classifier by classifier.
    D. Fewer dimensions, by principal components and by a feature filter.
    E. The three kinds of summary (mean, standard error, worst).

Every figure comes from the same 50 folds (10 repeats of stratified 5-fold).

Outputs
    results/raw/04_*.csv, results/figures/fig04*.png
"""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wdbc import config, data, evaluation, models, plotting  # noqa: E402
from wdbc.reporting import Summary, make_folders, save_table  # noqa: E402

REFERENCE = "Logistic regression"
REDUCTION_MODELS = ["Logistic regression", "Gaussian naive Bayes", "k-nearest neighbours", "Support vector machine"]   # the Lab 3 classifiers
COMPONENT_COUNTS = [1, 2, 3, 5, 7, 10, 15, 30]
FILTER_COUNTS = [1, 2, 3, 5, 7, 10, 15, 30]
FILTER_SHOWN = 10        # filter size that is tested against all 30 features and listed by name
RAW_ITERATION_CAP = 100          # default cap of LogisticRegression, reached on unscaled features


def load_lab_scores():
    """Fold scores and out-of-fold probabilities of the seven lab classifiers, written by stage 3."""
    scores = pd.read_csv(config.RESULTS_RAW / "03_cv_fold_scores_lab_models.csv")
    saved = np.load(config.DATA_PROCESSED / "oof_lab_models.npz")
    return scores, {name: saved[name] for name in models.LAB_MODEL_NAMES}


def run(candidates, x, y, splits):
    """Cross-validate a dict of estimators and stack their fold scores."""
    frames = []
    for name, estimator in candidates.items():
        fold_scores, _ = evaluation.cross_validate(name, estimator, x, y, splits)
        frames.append(fold_scores)
        print(f"{name:<62} accuracy {fold_scores['accuracy'].mean():.4f}  Brier {fold_scores['brier'].mean():.4f}", flush=True)
    return pd.concat(frames, ignore_index=True)


def figure_comparison(summary_table, n_malignant):
    order = summary_table.loc[models.LAB_MODEL_NAMES].sort_values("brier").index
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    for i, name in enumerate(order):
        row = summary_table.loc[name]
        ax.plot([row["sensitivity"], row["specificity"]], [i, i], color=plotting.NEUTRAL, lw=1.4, zorder=1)
        ax.scatter([row["sensitivity"]], [i], s=58, color=plotting.COLOUR_MALIGNANT, zorder=3, edgecolor="white", linewidth=0.8)
        ax.scatter([row["specificity"]], [i], s=58, color=plotting.COLOUR_BENIGN, zorder=3, edgecolor="white", linewidth=0.8)
        ax.text(1.008, i, f"{row['brier']:.3f}", va="center", fontsize=9, color=plotting.INK)
        ax.text(1.028, i, f"{row['missed_malignant_per_repeat']:.1f} of {n_malignant}", va="center", fontsize=9, color=plotting.INK)
    ax.text(1.008, -0.95, "Brier", fontsize=8.5, color=plotting.INK_SOFT)
    ax.text(1.028, -0.95, "Malignant missed", fontsize=8.5, color=plotting.INK_SOFT)
    top = summary_table.loc[order[0]]
    ax.annotate("Sensitivity\n(malignant found)", (top["sensitivity"], 0), xytext=(top["sensitivity"] - 0.012, -1.25), fontsize=8.5,
                color=plotting.INK, ha="center", va="bottom")
    ax.annotate("Specificity\n(benign cleared)", (top["specificity"], 0), xytext=(top["specificity"] + 0.004, -1.25), fontsize=8.5,
                color=plotting.INK, ha="center", va="bottom")
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, color=plotting.INK)
    ax.set_ylim(len(order) - 0.5, -1.4); ax.set_xlim(0.86, 1.0); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of cases classified correctly within each class (10 repeats of 5-fold cross-validation)")
    ax.set_title("Every classifier clears benign cases more reliably than it finds malignant ones", pad=26)
    return plotting.save(fig, config.RESULTS_FIG, "fig04a_model_comparison")


def figure_scaling(scaling):
    ordered = scaling.sort_values("gain_in_accuracy", ascending=False)
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    for i, (name, row) in enumerate(ordered.iterrows()):
        ax.plot([row["accuracy_raw"], row["accuracy_standardised"]], [i, i], color=plotting.NEUTRAL, lw=1.6, zorder=1)
        ax.scatter([row["accuracy_raw"]], [i], s=46, facecolor="white", edgecolor=plotting.INK, linewidth=1.3, zorder=3)
        ax.scatter([row["accuracy_standardised"]], [i], s=46, color=plotting.INK, zorder=3)
        note = "no change" if abs(row["gain_in_accuracy"]) < 1e-9 else f"{100 * row['gain_in_accuracy']:+.1f} points  ({100 * row['ci_low']:+.1f} to {100 * row['ci_high']:+.1f})"
        ax.text(1.012, i, note, va="center", fontsize=8.5, color=plotting.INK)
    first = ordered.iloc[0]
    ax.annotate("original units", (first["accuracy_raw"], 0), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5)
    ax.annotate("standardised", (first["accuracy_standardised"], 0), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_yticks(range(len(ordered))); ax.set_yticklabels(ordered.index, color=plotting.INK)
    ax.set_ylim(len(ordered) - 0.5, -0.9); ax.set_xlim(0.62, 1.0); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cross-validated accuracy. Text shows the gain from standardising with its 95% interval")
    ax.set_title("Standardising decides the result for the SVM and changes nothing for trees")
    return plotting.save(fig, config.RESULTS_FIG, "fig04b_effect_of_standardising")


def figure_reduction(reduction):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), sharey=True, gridspec_kw={"width_ratios": [1, 1.38]})
    last = len(COMPONENT_COUNTS) - 1
    for ax, method, label in zip(axes, ("principal components", "features with the largest F statistic"),
                                 ("Principal components kept", "Features kept, ranked by the F test")):
        block = reduction[reduction["method"] == method]
        ends = []
        for name in REDUCTION_MODELS:
            line = block[block["classifier"] == name].sort_values("dimensions")
            ax.plot(range(len(line)), line["accuracy"], color=plotting.MODEL_COLOURS[name], marker="o", markersize=4.5, lw=1.8)
            ends.append((line["accuracy"].iloc[-1], name))
        ax.set_xticks(range(len(COMPONENT_COUNTS))); ax.set_xticklabels(COMPONENT_COUNTS)
        ax.set_xlabel(label, loc="left")
        if ax is axes[1]:
            placed = []
            for value, name in sorted(ends):
                height = value
                while any(abs(height - other) < 0.009 for other in placed):
                    height += 0.009
                placed.append(height)
                ax.plot([last + 0.12, last + 0.5], [value, height], color=plotting.MODEL_COLOURS[name], lw=1.0)
                ax.scatter([last + 0.62], [height], s=30, color=plotting.MODEL_COLOURS[name], zorder=3)
                ax.text(last + 0.82, height, name, fontsize=8.5, va="center", color=plotting.INK)
            ax.set_xlim(-0.3, last + 3.6); ax.spines["bottom"].set_bounds(-0.3, last + 0.3)
    axes[0].set_ylabel("Cross-validated accuracy")
    fig.suptitle("Accuracy against the number of dimensions kept. Every reduction is fitted inside the training folds",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return plotting.save(fig, config.RESULTS_FIG, "fig04c_fewer_dimensions")


def main():
    warnings.filterwarnings("ignore")
    make_folders()
    plotting.use_style()
    summary = Summary("STAGE 4. COMPARISON OF THE LAB CLASSIFIERS")
    x, y, _, _ = data.development_and_test()
    splits = evaluation.cv_splits(y)
    lab_scores, _ = load_lab_scores()

    # --- A. Seven classifiers and two baselines ------------------------------
    baselines = run({"Always benign": DummyClassifier(strategy="prior"),
                     "Logistic regression on the single best feature": models.on_best_features(LogisticRegression(), 1)}, x, y, splits)
    scores = pd.concat([baselines, lab_scores], ignore_index=True)
    save_table(scores, "04_cv_fold_scores")
    table = evaluation.summarise(scores)
    save_table(table, "04_cv_summary", index=True)
    summary.add(f"A. Cross-validated scores on standardised features, {config.CV_REPEATS} repeats of {config.CV_FOLDS}-fold "
                f"({len(y)} development rows, {int(y.sum())} malignant)", table.round(4))

    # --- B. Paired tests against logistic regression -------------------------
    tests = pd.concat([evaluation.paired_tests(lab_scores, REFERENCE, metric) for metric in ("brier", "sensitivity", "accuracy")], ignore_index=True)
    save_table(tests, "04_paired_tests_against_logistic_regression")
    summary.add(f"B. Paired difference from '{REFERENCE}' (corrected resampled t-test, Holm adjustment within each score). "
                "Brier is better when lower, sensitivity and accuracy when higher",
                tests[["model", "metric", "mean_difference", "ci_low", "ci_high", "p_value", "p_holm", "share_of_folds_better"]].round(4))

    # --- C. Effect of standardising -------------------------------------------
    raw_scores = run({f"{name}, original units": models.unscaled(estimator) for name, estimator in models.lab_estimators().items()}, x, y, splits)
    raw_scores["classifier"] = raw_scores["model"].str.replace(", original units", "")
    scaled_scores = lab_scores.assign(classifier=lab_scores["model"])
    rows = []
    for name in models.LAB_MODEL_NAMES:
        pair = pd.concat([raw_scores[raw_scores["classifier"] == name].assign(model="raw"),
                          scaled_scores[scaled_scores["classifier"] == name].assign(model="standardised")])
        accuracy = evaluation.corrected_paired_test(pair, "standardised", "raw", "accuracy")
        brier = evaluation.corrected_paired_test(pair, "standardised", "raw", "brier")
        means = pair.groupby("model")[["accuracy", "brier", "sensitivity"]].mean()
        rows.append({"classifier": name, "accuracy_raw": means.loc["raw", "accuracy"], "accuracy_standardised": means.loc["standardised", "accuracy"],
                     "gain_in_accuracy": accuracy["mean_difference"], "ci_low": accuracy["ci_low"], "ci_high": accuracy["ci_high"],
                     "p_value": accuracy["p_value"], "brier_raw": means.loc["raw", "brier"], "brier_standardised": means.loc["standardised", "brier"],
                     "change_in_brier": brier["mean_difference"], "brier_ci_low": brier["ci_low"], "brier_ci_high": brier["ci_high"],
                     "sensitivity_raw": means.loc["raw", "sensitivity"], "sensitivity_standardised": means.loc["standardised", "sensitivity"]})
    scaling = pd.DataFrame(rows).set_index("classifier")
    save_table(scaling, "04_effect_of_standardising", index=True)
    summary.add("C. Each classifier on the original units and on standardised features (the scaler is fitted inside each training fold)", scaling.round(4))

    # Logistic regression on raw features stops at the default cap of 100 iterations.
    capped = sum(int(clone(LogisticRegression()).fit(x.iloc[train], y[train]).n_iter_[0] >= RAW_ITERATION_CAP) for _, _, train, _ in splits)
    converged = run({"Logistic regression, original units, run to convergence": models.unscaled(LogisticRegression(max_iter=20000))}, x, y, splits)
    convergence = pd.DataFrame([{"folds_in_which_the_default_100_iterations_were_used_up": capped, "folds": len(splits),
                                 "accuracy_at_the_cap": scaling.loc["Logistic regression", "accuracy_raw"],
                                 "accuracy_run_to_convergence": converged["accuracy"].mean(),
                                 "accuracy_standardised": scaling.loc["Logistic regression", "accuracy_standardised"],
                                 "brier_at_the_cap": scaling.loc["Logistic regression", "brier_raw"],
                                 "brier_run_to_convergence": converged["brier"].mean(),
                                 "brier_standardised": scaling.loc["Logistic regression", "brier_standardised"]}])
    save_table(convergence, "04_logistic_regression_on_raw_features")
    summary.add("C. Logistic regression on the original units", convergence.T)

    # The RBF kernel on the two scales. gamma='auto' is 1 / number of features, and the kernel of two cases is exp(-gamma * squared distance).
    gamma = 1 / x.shape[1]
    area_columns = [name for name in x.columns if data.measurement_of(name) == "area"]
    kernel_rows = []
    for label, frame in (("original units", x), ("standardised", pd.DataFrame(StandardScaler().fit_transform(x), columns=x.columns))):
        squared = pdist(frame.to_numpy(), "sqeuclidean")
        kernel = np.exp(-gamma * squared)
        kernel_rows.append({"features": label, "pairs_of_cases": len(squared), "median_squared_distance": np.median(squared),
                            "median_share_of_that_distance_from_the_three_area_columns": np.median(pdist(frame[area_columns].to_numpy(), "sqeuclidean") / squared),
                            "median_kernel_value": np.median(kernel), "share_of_pairs_with_kernel_below_0.000001": (kernel < 1e-6).mean()})
    kernel_table = pd.DataFrame(kernel_rows).set_index("features")
    save_table(kernel_table, "04_rbf_kernel_by_scale", index=True)
    summary.add("C. Squared distances between cases and the RBF kernel with gamma = 1/30, the value that gamma='auto' takes", kernel_table.T)

    # --- D. Fewer dimensions ---------------------------------------------------
    candidates = {}
    for name in REDUCTION_MODELS:
        estimator = models.lab_estimators()[name]
        for k in COMPONENT_COUNTS:
            candidates[f"{name} | principal components | {k}"] = models.on_components(clone(estimator), k)
        for k in FILTER_COUNTS:
            candidates[f"{name} | features with the largest F statistic | {k}"] = models.on_best_features(clone(estimator), k)
        candidates[f"{name} | principal components for 95% of variance | 0"] = models.on_components(clone(estimator), 0.95)
    reduced = run(candidates, x, y, splits)
    reduced[["classifier", "method", "dimensions"]] = reduced["model"].str.split(" | ", expand=True, regex=False)
    reduced["dimensions"] = reduced["dimensions"].astype(int)
    save_table(reduced, "04_fewer_dimensions_fold_scores")
    rows = []
    for (classifier, method, dimensions), block in reduced.groupby(["classifier", "method", "dimensions"], sort=False):
        full = lab_scores[lab_scores["model"] == classifier].assign(model="all 30 features")
        test = evaluation.corrected_paired_test(pd.concat([block.assign(model="reduced"), full]), "reduced", "all 30 features", "accuracy")
        rows.append({"classifier": classifier, "method": method, "dimensions": dimensions, "accuracy": block["accuracy"].mean(),
                     "sensitivity": block["sensitivity"].mean(), "specificity": block["specificity"].mean(), "roc_auc": block["roc_auc"].mean(),
                     "brier": block["brier"].mean(), "difference_from_all_30": test["mean_difference"], "ci_low": test["ci_low"],
                     "ci_high": test["ci_high"], "p_value": test["p_value"]})
    reduction = pd.DataFrame(rows)
    save_table(reduction, "04_fewer_dimensions")
    for method in ("principal components", "features with the largest F statistic"):
        wide = reduction[reduction["method"] == method].pivot(index="classifier", columns="dimensions", values="accuracy").loc[REDUCTION_MODELS]
        summary.add(f"D. Accuracy by number of {method} kept (30 means all features, rotated in the case of components)", wide.round(4))
    lab_six = reduction[(reduction["method"] == "principal components") & (reduction["dimensions"] == 3)]
    summary.add("D. Three principal components, the choice of the Lab 6 sheet, against all 30 features",
                lab_six[["classifier", "accuracy", "difference_from_all_30", "ci_low", "ci_high", "p_value"]].round(4))
    ninety_five = reduction[reduction["method"] == "principal components for 95% of variance"]
    summary.add("D. Components for 95% of the variance (ten in every fold) against all 30 features",
                ninety_five[["classifier", "accuracy", "difference_from_all_30", "ci_low", "ci_high", "p_value"]].round(4))
    filtered = reduction[(reduction["method"] == "features with the largest F statistic") & (reduction["dimensions"] == FILTER_SHOWN)]
    summary.add(f"D. The {FILTER_SHOWN} features with the largest F statistic against all 30 features",
                filtered[["classifier", "accuracy", "difference_from_all_30", "ci_low", "ci_high", "p_value"]].round(4))
    # Which features the filter keeps. The F statistic does not depend on the scale of a feature.
    f_statistic = pd.Series(f_classif(x, y)[0], index=x.columns).sort_values(ascending=False).head(FILTER_SHOWN)
    kept = pd.DataFrame({"feature": f_statistic.index, "f_statistic": f_statistic.to_numpy()})
    kept["measurement"] = kept["feature"].map(data.measurement_of)
    kept["statistic"] = kept["feature"].map(data.statistic_of)
    save_table(kept, "04_filter_features_kept")
    summary.add(f"D. The {FILTER_SHOWN} features that the filter keeps when it is fitted on all development rows", kept.round(1))
    summary.add(f"D. Measurements among those {FILTER_SHOWN} features", kept["measurement"].value_counts().rename("features"))

    # --- E. Kind of summary ----------------------------------------------------
    groups = {f"{statistic} only (10 features)": [f for f in config.FEATURES if data.statistic_of(f) == statistic] for statistic in config.STATISTICS}
    groups["mean and worst (20 features)"] = [f for f in config.FEATURES if data.statistic_of(f) != "se"]
    by_kind = run({label: models.on_columns(LogisticRegression(), columns) for label, columns in groups.items()}, x, y, splits)
    kind_table = evaluation.summarise(pd.concat([by_kind, lab_scores[lab_scores["model"] == REFERENCE].assign(model="all 30 features")]))
    kind_tests = evaluation.paired_tests(pd.concat([by_kind, lab_scores[lab_scores["model"] == REFERENCE].assign(model="all 30 features")]),
                                         "all 30 features", "brier").set_index("model")
    kind_table = kind_table.join(kind_tests[["mean_difference", "ci_low", "ci_high", "p_holm"]].add_prefix("brier_"))
    save_table(kind_table, "04_kind_of_summary", index=True)
    summary.add("E. Logistic regression on one kind of summary at a time",
                kind_table[["accuracy", "sensitivity", "specificity", "roc_auc", "brier", "brier_mean_difference", "brier_ci_low", "brier_ci_high", "brier_p_holm"]].round(4))

    figure_comparison(table, int(y.sum()))
    figure_scaling(scaling)
    figure_reduction(reduction)
    summary.write("04_model_comparison")


if __name__ == "__main__":
    main()
