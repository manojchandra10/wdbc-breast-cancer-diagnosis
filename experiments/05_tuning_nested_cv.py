"""Stage 5. Tuning the seven classifiers with nested cross-validation.

The settings of each classifier are chosen by a grid search inside every
training fold. The outer folds, which the search never sees, give the score.
The outer folds are the first repeats of the folds used in stage 4, so the
tuned classifiers can be compared with the lab settings fold by fold.

Outputs
    results/raw/05_*.csv, results/figures/fig05*.png, data/processed/oof_tuned_models.npz
"""
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wdbc import config, data, evaluation, models, plotting  # noqa: E402
from wdbc.reporting import Summary, make_folders, save_table  # noqa: E402

REFERENCE = "Logistic regression"
SELECTION_SCORE = "neg_brier_score"      # the grid search keeps the settings with the lowest Brier score


def grid_size(grid):
    """Number of settings in a grid, which may be one dict or a list of dicts."""
    grids = grid if isinstance(grid, list) else [grid]
    return int(sum(np.prod([len(values) for values in g.values()]) for g in grids))


def figure_tuning(comparison):
    ordered = comparison.sort_values("brier_tuned")
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    right = ordered[["brier_lab_settings", "brier_tuned"]].max().max()
    for i, (name, row) in enumerate(ordered.iterrows()):
        ax.plot([row["brier_lab_settings"], row["brier_tuned"]], [i, i], color=plotting.NEUTRAL, lw=1.6, zorder=1)
        ax.scatter([row["brier_lab_settings"]], [i], s=46, facecolor="white", edgecolor=plotting.INK, linewidth=1.3, zorder=3)
        ax.scatter([row["brier_tuned"]], [i], s=46, color=plotting.INK, zorder=3)
        ax.text(right + 0.004, i, f"{row['brier_change']:+.3f}  ({row['ci_low']:+.3f} to {row['ci_high']:+.3f})", va="center", fontsize=8.5, color=plotting.INK)
    widest = ordered["brier_change"].abs().idxmax()
    position, row = list(ordered.index).index(widest), ordered.loc[widest]
    ax.annotate("lab settings", (row["brier_lab_settings"], position), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5)
    ax.annotate("tuned", (row["brier_tuned"], position), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_yticks(range(len(ordered))); ax.set_yticklabels(ordered.index, color=plotting.INK); ax.invert_yaxis()
    ax.set_xlim(0, right + 0.034); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Brier score in the outer folds, lower is better. Text shows the change from tuning with its 95% interval")
    outside = int(((comparison["ci_low"] > 0) | (comparison["ci_high"] < 0)).sum())
    ax.set_title("No classifier gains measurably from tuning inside the folds" if outside == 0
                 else f"Tuning inside the folds changes {outside} of {len(comparison)} classifiers by more than the 95% interval")
    return plotting.save(fig, config.RESULTS_FIG, "fig05a_effect_of_tuning")


def main():
    warnings.filterwarnings("ignore")
    make_folders()
    plotting.use_style()
    summary = Summary("STAGE 5. TUNING WITH NESTED CROSS-VALIDATION")
    x, y, _, _ = data.development_and_test()
    n_outer = config.NESTED_REPEATS * config.CV_FOLDS
    splits = evaluation.cv_splits(y)[:n_outer]
    lab_scores = pd.read_csv(config.RESULTS_RAW / "03_cv_fold_scores_lab_models.csv")
    lab_scores = lab_scores[lab_scores["repeat"] < config.NESTED_REPEATS]

    frames, chosen, out_of_fold, sizes = [], [], {}, []
    for name, (pipeline, grid) in models.tuning_spaces().items():
        start = time.time()
        scores, out_of_fold[name], choices = evaluation.nested_cross_validate(name, pipeline, grid, x, y, splits, scoring=SELECTION_SCORE, n_jobs=2)
        frames.append(scores); chosen.append(choices)
        sizes.append({"classifier": name, "settings_in_grid": grid_size(grid), "seconds": time.time() - start})
        print(f"{name:<26} Brier {scores['brier'].mean():.4f}  accuracy {scores['accuracy'].mean():.4f}  {time.time() - start:6.1f} s", flush=True)
    tuned = pd.concat(frames, ignore_index=True)
    save_table(tuned, "05_nested_cv_fold_scores")
    np.savez(config.DATA_PROCESSED / "oof_tuned_models.npz", y=y, **out_of_fold)
    summary.add("Grid searched for each classifier", pd.DataFrame(sizes).set_index("classifier").round(1))

    table = evaluation.summarise(tuned)
    save_table(table, "05_nested_cv_summary", index=True)
    summary.add(f"A. Tuned classifiers, scored on {n_outer} outer folds ({config.NESTED_REPEATS} repeats of {config.CV_FOLDS}-fold). "
                f"Settings chosen by {config.INNER_FOLDS}-fold search inside each training fold", table.round(4))

    # --- B. Tuned against the lab settings on the same folds -----------------
    rows = []
    for name in models.LAB_MODEL_NAMES:
        pair = pd.concat([tuned[tuned["model"] == name].assign(model="tuned"), lab_scores[lab_scores["model"] == name].assign(model="lab settings")])
        brier = evaluation.corrected_paired_test(pair, "tuned", "lab settings", "brier")
        accuracy = evaluation.corrected_paired_test(pair, "tuned", "lab settings", "accuracy")
        means = pair.groupby("model")[["brier", "accuracy", "sensitivity", "roc_auc"]].mean()
        rows.append({"classifier": name, "brier_lab_settings": means.loc["lab settings", "brier"], "brier_tuned": means.loc["tuned", "brier"],
                     "brier_change": brier["mean_difference"], "ci_low": brier["ci_low"], "ci_high": brier["ci_high"], "p_value": brier["p_value"],
                     "accuracy_lab_settings": means.loc["lab settings", "accuracy"], "accuracy_tuned": means.loc["tuned", "accuracy"],
                     "accuracy_change": accuracy["mean_difference"], "accuracy_ci_low": accuracy["ci_low"], "accuracy_ci_high": accuracy["ci_high"],
                     "sensitivity_lab_settings": means.loc["lab settings", "sensitivity"], "sensitivity_tuned": means.loc["tuned", "sensitivity"]})
    comparison = pd.DataFrame(rows).set_index("classifier")
    comparison["p_holm"] = evaluation.holm_adjust(comparison["p_value"])
    save_table(comparison, "05_tuned_against_lab_settings", index=True)
    summary.add("B. Tuned against the lab settings on the same outer folds (change is tuned minus lab settings)", comparison.round(4))

    # --- C. The score that picked the settings against the score on unseen folds
    optimism = tuned.assign(inner_brier=-tuned["inner_best_score"]).groupby("model", sort=False).agg(
        brier_of_the_chosen_settings_in_the_inner_folds=("inner_brier", "mean"), brier_in_the_outer_folds=("brier", "mean"))
    optimism["gap"] = optimism["brier_in_the_outer_folds"] - optimism["brier_of_the_chosen_settings_in_the_inner_folds"]
    optimism["gap_as_share_of_outer"] = optimism["gap"] / optimism["brier_in_the_outer_folds"]
    save_table(optimism, "05_selection_optimism", index=True)
    summary.add("C. Brier score that selected the settings (inner folds) against the score on folds the search never saw (outer folds)",
                optimism.round(4))

    # --- D. Settings chosen ----------------------------------------------------
    choices = pd.concat(chosen, ignore_index=True)
    save_table(choices, "05_settings_chosen_by_fold")
    lines = []
    for name, block in choices.groupby("model", sort=False):
        setting = block.drop(columns=["model", "repeat", "fold"]).apply(
            lambda row: ", ".join(f"{key}={value}" for key, value in row.items() if pd.notna(value)), axis=1)
        counts = setting.value_counts()
        lines.append({"classifier": name, "most_frequent_settings": counts.index[0], "chosen_in_folds": int(counts.iloc[0]),
                      "of": len(block), "different_settings_chosen": len(counts)})
    frequent = pd.DataFrame(lines).set_index("classifier")
    save_table(frequent, "05_settings_most_often_chosen", index=True)
    summary.add("D. Settings chosen most often", frequent)

    # --- E. Tuned classifiers against tuned logistic regression ---------------
    tests = pd.concat([evaluation.paired_tests(tuned, REFERENCE, metric) for metric in ("brier", "sensitivity", "accuracy")], ignore_index=True)
    save_table(tests, "05_paired_tests_against_logistic_regression")
    summary.add(f"E. Tuned classifiers against tuned '{REFERENCE}' (corrected resampled t-test, Holm adjustment within each score)",
                tests[["model", "metric", "mean_difference", "ci_low", "ci_high", "p_value", "p_holm", "share_of_folds_better"]].round(4))

    figure_tuning(comparison)
    summary.write("05_tuning_nested_cv")


if __name__ == "__main__":
    main()
