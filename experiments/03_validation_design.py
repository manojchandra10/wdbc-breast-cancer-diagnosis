"""Stage 3. How the models should be validated.

Three questions about the workflow of the lab sheets are settled here with
measurements, before any model is compared.

    A. How far a single 70/30 split can be trusted.
    B. What five folds taken in file order look like.
    C. Whether fitting the scaler, the principal components or a feature
       filter on all rows before splitting flatters the score.

Outputs
    results/raw/03_*.csv, results/figures/fig03*.png
"""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wdbc import config, data, evaluation, models, plotting  # noqa: E402
from wdbc.reporting import Summary, make_folders, save_table  # noqa: E402

N_SPLITS = 200                  # random 70/30 splits used to see how much one split moves
LEAK_MODELS = ["Logistic regression", "Gaussian naive Bayes", "k-nearest neighbours", "Support vector machine"]
LEAK_COMPONENTS = 3             # the Lab 6 sheet keeps three principal components
LEAK_FEATURES = 5               # features kept by the filter in the leak audit
CONTROL_NOISE_FEATURES = 2000   # pure noise columns in the control experiment
CONTROL_KEPT = 20               # columns the filter keeps in the control experiment
CONTROL_DRAWS = 20              # independent data sets in the control experiment


def one_split(seed, x, y):
    """Scores of the seven lab classifiers on one stratified 70/30 split."""
    warnings.filterwarnings("ignore")
    train, test = train_test_split(np.arange(len(y)), test_size=config.LAB_TEST_FRACTION, random_state=seed, stratify=y)
    estimators = models.lab_estimators()
    estimators["Random forest"].set_params(n_jobs=1)
    rows = []
    for name, estimator in estimators.items():
        model = models.scaled(estimator).fit(x.iloc[train], y[train])
        scores = evaluation.classification_scores(y[test], evaluation.malignancy_probability(model, x.iloc[test]))
        rows.append({"seed": seed, "model": name, "accuracy": scores["accuracy"], "sensitivity": scores["sensitivity"],
                     "specificity": scores["specificity"], "fn": scores["fn"], "fp": scores["fp"]})
    return rows


def leak_audit(x, y, splits):
    """Fold scores with each preprocessing step fitted on all rows, and with the same step fitted inside the folds."""
    scaler = StandardScaler().fit(x)
    all_scaled = scaler.transform(x)
    steps = {
        "scaling": (all_scaled, models.scaled),
        f"scaling and {LEAK_COMPONENTS} principal components":
            (PCA(n_components=LEAK_COMPONENTS, random_state=config.RANDOM_STATE).fit_transform(all_scaled),
             lambda estimator: models.on_components(estimator, LEAK_COMPONENTS)),
        f"scaling and the {LEAK_FEATURES} best features by F test":
            (SelectKBest(f_classif, k=LEAK_FEATURES).fit_transform(all_scaled, y),
             lambda estimator: models.on_best_features(estimator, LEAK_FEATURES)),
    }
    frames = []
    for step, (matrix, wrap) in steps.items():
        for name in LEAK_MODELS:
            estimator = models.lab_estimators()[name]
            before, _ = evaluation.cross_validate("fitted on all rows before splitting", clone(estimator), matrix, y, splits)
            inside, _ = evaluation.cross_validate("fitted inside each training fold", wrap(clone(estimator)), x, y, splits)
            for frame in (before, inside):
                frame.insert(0, "step", step); frame.insert(1, "classifier", name)
                frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def preprocessing_stability(x, y, splits):
    """How far each step fitted on one training fold is from the same step fitted on all development rows.

    This is the mechanism behind the leak audit. If the fitted scaler, the
    principal directions and the filtered features hardly depend on the fold
    that is left out, then a fit on all rows cannot change the scores much.
    """
    full_scaler = StandardScaler().fit(x)
    full_scaled = full_scaler.transform(x)
    full_pca = PCA(n_components=LEAK_COMPONENTS, random_state=config.RANDOM_STATE).fit(full_scaled)
    full_filter = set(np.flatnonzero(SelectKBest(f_classif, k=LEAK_FEATURES).fit(full_scaled, y).get_support()))
    rows = []
    for repeat, fold, train, _ in splits:
        scaler = StandardScaler().fit(x.iloc[train])
        scaled = scaler.transform(x.iloc[train])
        pca = PCA(n_components=LEAK_COMPONENTS, random_state=config.RANDOM_STATE).fit(scaled)
        kept = set(np.flatnonzero(SelectKBest(f_classif, k=LEAK_FEATURES).fit(scaled, y[train]).get_support()))
        # The sign of a principal direction is arbitrary, so the absolute cosine is taken.
        cosines = np.abs((pca.components_ * full_pca.components_).sum(axis=1))
        sd_change = np.abs(scaler.scale_ / full_scaler.scale_ - 1)
        rows.append({"repeat": repeat, "fold": fold,
                     "largest_shift_of_a_feature_mean_in_sd": np.abs((scaler.mean_ - full_scaler.mean_) / full_scaler.scale_).max(),
                     "largest_relative_change_of_a_feature_sd": sd_change.max(),
                     "feature_with_that_change": x.columns[int(sd_change.argmax())],
                     **{f"cosine_of_component_{i + 1}": cosines[i] for i in range(LEAK_COMPONENTS)},
                     "features_shared_with_the_filter_on_all_rows": len(kept & full_filter)})
    return pd.DataFrame(rows)


def control_experiment(y, seed=config.RANDOM_STATE):
    """The same audit where the right answer is known.

    Shuffled labels and noise features leave nothing to learn, so an honest
    procedure must score an area under the ROC curve of 0.5 on average. Each
    draw is a new set of noise features and a new shuffle of the labels.
    """
    rng = np.random.default_rng(seed)
    classifier = LogisticRegression(max_iter=2000)
    inside_folds = Pipeline([("select", SelectKBest(f_classif, k=CONTROL_KEPT)), ("model", classifier)])
    rows = []
    for draw in range(CONTROL_DRAWS):
        noise = rng.normal(size=(len(y), CONTROL_NOISE_FEATURES))
        shuffled = rng.permutation(y)
        splits = evaluation.cv_splits(shuffled, repeats=1, seed=seed + draw)
        chosen = SelectKBest(f_classif, k=CONTROL_KEPT).fit_transform(noise, shuffled)
        before, _ = evaluation.cross_validate("filter fitted on all rows before splitting", classifier, chosen, shuffled, splits)
        inside, _ = evaluation.cross_validate("filter fitted inside each training fold", inside_folds, noise, shuffled, splits)
        for frame in (before, inside):
            rows.append({"draw": draw, "procedure": frame["model"].iloc[0], "accuracy": frame["accuracy"].mean(),
                         "balanced_accuracy": frame["balanced_accuracy"].mean(), "roc_auc": frame["roc_auc"].mean()})
    return pd.DataFrame(rows)


def figure_split_spread(holdout, spread):
    order = spread.sort_values("mean_accuracy").index
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    rng = np.random.default_rng(0)
    for i, name in enumerate(order):
        values = holdout.loc[holdout["model"] == name, "accuracy"].to_numpy()
        ax.scatter(values, i + rng.uniform(-0.22, 0.22, len(values)), s=7, color=plotting.NEUTRAL, alpha=0.6, linewidth=0)
        ax.plot([np.quantile(values, 0.025), np.quantile(values, 0.975)], [i, i], color=plotting.INK, lw=1.6)
        ax.scatter([values.mean()], [i], s=42, color=plotting.INK, zorder=3)
        ax.text(1.003, i, f"{values.mean():.3f}  ({np.quantile(values, 0.025):.3f} to {np.quantile(values, 0.975):.3f})",
                va="center", fontsize=8.5, color=plotting.INK)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, color=plotting.INK)
    ax.set_xlim(holdout["accuracy"].min() - 0.005, 1.002); ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Accuracy on the 30% held out. Each grey dot is one of {N_SPLITS} random splits, the bar covers 95% of them")
    ax.set_title("One 70/30 split can move a classifier's accuracy by several points")
    return plotting.save(fig, config.RESULTS_FIG, "fig03a_single_split_spread")


def figure_leak(differences, control):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.6), gridspec_kw={"width_ratios": [1.9, 1]})
    ticks, labels, position = [], [], 0.0
    for step, block in differences.groupby("step", sort=False):
        left.text(0.0, position - 0.75, step[0].upper() + step[1:], fontsize=8.5, color=plotting.INK_SOFT, style="italic",
                  transform=left.get_yaxis_transform(), ha="left", va="center")
        for _, row in block.iterrows():
            left.plot([row["ci_low"], row["ci_high"]], [position, position], color=plotting.INK, lw=1.4)
            left.scatter([row["mean_difference"]], [position], s=34, color=plotting.INK, zorder=3)
            ticks.append(position); labels.append(row["classifier"]); position += 1
        position += 1.3
    left.set_yticks(ticks); left.set_yticklabels(labels, fontsize=8.5, color=plotting.INK)
    left.set_ylim(position - 1.6, -1.4)
    left.axvline(0, color=plotting.NEUTRAL, lw=1.0); left.grid(axis="y", visible=False)
    left.set_xlabel("Accuracy with the step fitted on all rows, minus accuracy with it fitted\ninside the folds, in percentage points (95% interval)")
    left.set_title("On these data, fitting a step before\nthe split changes nothing measurable", fontsize=10)
    bars = right.bar([0, 1], control["roc_auc"], color=[plotting.NEUTRAL, plotting.INK], width=0.55)
    for bar, value in zip(bars, control["roc_auc"]):
        right.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.2f}", ha="center", fontsize=9.5)
    right.axhline(0.5, color=plotting.INK_SOFT, lw=1.0, ls="--")
    right.text(1.45, 0.51, "chance", fontsize=8.5, color=plotting.INK_SOFT, ha="right", va="bottom")
    right.set_xticks([0, 1]); right.set_xticklabels(["Filter fitted\nbefore the split", "Filter fitted\ninside the folds"], color=plotting.INK)
    right.set_ylim(0, 1.0); right.set_ylabel("Area under the ROC curve"); right.grid(axis="x", visible=False)
    right.set_title("Control with nothing to learn.\nThe same mistake invents a signal", fontsize=10)
    fig.tight_layout()
    return plotting.save(fig, config.RESULTS_FIG, "fig03b_leak_audit")


def main():
    warnings.filterwarnings("ignore")
    make_folders()
    plotting.use_style()
    summary = Summary("STAGE 3. VALIDATION DESIGN")
    x, y, _, _ = data.development_and_test()
    splits = evaluation.cv_splits(y)

    # --- A. One split against repeated cross-validation ----------------------
    rows = Parallel(n_jobs=2)(delayed(one_split)(seed, x, y) for seed in range(N_SPLITS))
    holdout = pd.DataFrame([row for block in rows for row in block])
    save_table(holdout, "03_single_split_scores")
    best = holdout.groupby("seed")["accuracy"].transform("max")
    holdout["is_best"] = holdout["accuracy"] == best
    holdout["share_of_win"] = holdout["is_best"] / holdout.groupby("seed")["is_best"].transform("sum")
    spread = holdout.groupby("model", sort=False).agg(
        mean_accuracy=("accuracy", "mean"), sd_accuracy=("accuracy", "std"), lowest=("accuracy", "min"), highest=("accuracy", "max"),
        low_2_5_percent=("accuracy", lambda v: v.quantile(0.025)), high_97_5_percent=("accuracy", lambda v: v.quantile(0.975)),
        share_of_splits_ranked_first=("share_of_win", "mean"), mean_sensitivity=("sensitivity", "mean"), sd_sensitivity=("sensitivity", "std"))

    cv_scores, out_of_fold = [], {}
    for name, estimator in models.lab_estimators().items():
        fold_scores, out_of_fold[name] = evaluation.cross_validate(name, models.scaled(estimator), x, y, splits)
        cv_scores.append(fold_scores)
        print(f"{name:<26} accuracy {fold_scores['accuracy'].mean():.4f}  Brier {fold_scores['brier'].mean():.4f}", flush=True)
    cv_scores = pd.concat(cv_scores, ignore_index=True)
    save_table(cv_scores, "03_cv_fold_scores_lab_models")
    # Out-of-fold probabilities, one row per repeat, for the later stages.
    np.savez(config.DATA_PROCESSED / "oof_lab_models.npz", y=y, **out_of_fold)
    per_repeat = cv_scores.groupby(["model", "repeat"], sort=False)["accuracy"].mean()
    spread["sd_of_one_5_fold_cv"] = per_repeat.groupby("model", sort=False).std()
    spread["mean_of_10x5_fold_cv"] = per_repeat.groupby("model", sort=False).mean()
    # Size of the held-out part as scikit-learn cuts it (it rounds the test part up).
    n_test = len(train_test_split(np.arange(len(y)), test_size=config.LAB_TEST_FRACTION, random_state=0, stratify=y)[1])
    spread["binomial_sd_for_one_split"] = np.sqrt(spread["mean_accuracy"] * (1 - spread["mean_accuracy"]) / n_test)
    save_table(spread, "03_single_split_spread", index=True)
    summary.add(f"A. Accuracy over {N_SPLITS} stratified 70/30 splits of the development rows ({len(y) - n_test} to fit, {n_test} held out), "
                "next to repeated 5-fold cross-validation", spread.round(4))
    widest = (spread["high_97_5_percent"] - spread["low_2_5_percent"])
    top_two = spread["mean_accuracy"].nlargest(2)
    facts = pd.Series({"gap_between_best_and_worst_mean_accuracy": spread["mean_accuracy"].max() - spread["mean_accuracy"].min(),
                       "gap_between_the_two_best": top_two.iloc[0] - top_two.iloc[1],
                       "typical_width_of_95_percent_range_of_one_split": widest.median(),
                       "typical_sd_of_one_split": spread["sd_accuracy"].median(),
                       "typical_sd_of_one_5_fold_cv": spread["sd_of_one_5_fold_cv"].median(),
                       "typical_sd_of_the_mean_of_ten_5_fold_cvs": (spread["sd_of_one_5_fold_cv"] / np.sqrt(config.CV_REPEATS)).median()})
    save_table(facts.rename("value").to_frame(), "03_single_split_facts", index=True)
    summary.add("A. Size of the split effect against the size of the differences between classifiers", facts.round(4))

    # --- B. Folds in file order ----------------------------------------------
    fold_rows = []
    for label, splitter in (("KFold(5), file order, as in the Lab 5 sheet", KFold(n_splits=5)),
                            ("StratifiedKFold(5), shuffled", StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE))):
        for fold, (_, test) in enumerate(splitter.split(x, y), start=1):
            fold_rows.append({"splitter": label, "fold": fold, "cases": len(test), "share_malignant": y[test].mean()})
    folds = pd.DataFrame(fold_rows)
    save_table(folds, "03_class_share_by_fold")
    summary.add("B. Share of malignant cases in each test fold", folds.pivot(index="splitter", columns="fold", values="share_malignant").round(3))

    # --- C. Leak audit --------------------------------------------------------
    audit = leak_audit(x, y, splits)
    save_table(audit, "03_leak_audit_fold_scores")
    rows = []
    for (step, classifier), block in audit.groupby(["step", "classifier"], sort=False):
        means = block.groupby("model", sort=False)[["accuracy", "brier", "roc_auc"]].mean()
        for metric in ("accuracy", "brier"):
            test = evaluation.corrected_paired_test(block, "fitted on all rows before splitting", "fitted inside each training fold", metric)
            rows.append({"step": step, "classifier": classifier, "metric": metric,
                         "before_the_split": means.loc["fitted on all rows before splitting", metric],
                         "inside_the_folds": means.loc["fitted inside each training fold", metric],
                         "mean_difference": test["mean_difference"], "ci_low": test["ci_low"], "ci_high": test["ci_high"], "p_value": test["p_value"]})
    differences = pd.DataFrame(rows)
    save_table(differences, "03_leak_audit")
    summary.add("C. Leak audit. Each preprocessing step fitted on all development rows before cross-validation, against the same step "
                "fitted inside each training fold (difference is before minus inside)", differences.round(4))

    stability = preprocessing_stability(x, y, splits)
    save_table(stability, "03_leak_stability_by_fold")
    worst_sd = stability.loc[stability["largest_relative_change_of_a_feature_sd"].idxmax()]
    stability_facts = pd.Series({
        "training_folds": len(stability),
        "largest_shift_of_a_feature_mean_in_sd": stability["largest_shift_of_a_feature_mean_in_sd"].max(),
        "median_over_folds_of_the_largest_change_of_a_feature_sd": stability["largest_relative_change_of_a_feature_sd"].median(),
        "largest_relative_change_of_a_feature_sd": worst_sd["largest_relative_change_of_a_feature_sd"],
        "feature_with_that_change": worst_sd["feature_with_that_change"],
        **{f"smallest_cosine_of_component_{i + 1}": stability[f"cosine_of_component_{i + 1}"].min() for i in range(LEAK_COMPONENTS)},
        f"folds_where_the_filter_keeps_the_same_{LEAK_FEATURES}_features": int((stability["features_shared_with_the_filter_on_all_rows"] == LEAK_FEATURES).sum()),
        "fewest_features_shared_in_a_fold": int(stability["features_shared_with_the_filter_on_all_rows"].min())})
    save_table(stability_facts.rename("value").to_frame(), "03_leak_stability", index=True)
    summary.add("C. Distance between each step fitted on one training fold and the same step fitted on all development rows",
                stability_facts.map(lambda value: round(value, 4) if isinstance(value, float) else value))

    control_scores = control_experiment(y)
    save_table(control_scores, "03_leak_control_draws")
    control = control_scores.groupby("procedure", sort=False)[["accuracy", "balanced_accuracy", "roc_auc"]].mean()
    control["sd_of_auc_across_draws"] = control_scores.groupby("procedure", sort=False)["roc_auc"].std()
    wide = control_scores.pivot(index="draw", columns="procedure", values="roc_auc")
    gap = wide["filter fitted on all rows before splitting"] - wide["filter fitted inside each training fold"]
    half_width = stats.t.ppf(0.975, len(gap) - 1) * gap.std(ddof=1) / np.sqrt(len(gap))
    honest = wide["filter fitted inside each training fold"]
    honest_half_width = stats.t.ppf(0.975, len(honest) - 1) * honest.std(ddof=1) / np.sqrt(len(honest))
    control_facts = pd.Series({"mean_difference_in_auc": gap.mean(), "ci_low": gap.mean() - half_width, "ci_high": gap.mean() + half_width,
                               "auc_inside_folds_ci_low": honest.mean() - honest_half_width,
                               "auc_inside_folds_ci_high": honest.mean() + honest_half_width})
    save_table(control, "03_leak_control", index=True)
    save_table(control_facts.rename("value").to_frame(), "03_leak_control_facts", index=True)
    summary.add(f"C. Control experiment with nothing to learn ({CONTROL_DRAWS} independent data sets, each with {CONTROL_NOISE_FEATURES} "
                f"noise features and shuffled labels, {CONTROL_KEPT} features kept by the F test, logistic regression, 5-fold)", control.round(4))
    summary.add("C. Control experiment, difference between the two procedures (the data sets are independent, so a plain t interval applies)",
                control_facts.round(4))

    figure_split_spread(holdout, spread)
    accuracy_points = differences[differences["metric"] == "accuracy"].copy()
    accuracy_points[["mean_difference", "ci_low", "ci_high"]] *= 100
    figure_leak(accuracy_points, control)
    summary.write("03_validation_design")


if __name__ == "__main__":
    main()
