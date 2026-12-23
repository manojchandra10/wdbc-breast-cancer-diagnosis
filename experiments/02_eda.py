"""Stage 2. Exploratory analysis of the development rows.

The locked test rows are not used here, so that nothing learned in this
stage can leak into the final evaluation.

Outputs
    results/raw/02_*.csv, results/figures/fig02*.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wdbc import config, data, evaluation, plotting  # noqa: E402
from wdbc.reporting import Summary, make_folders, save_table  # noqa: E402

HIGH_CORRELATION = 0.90          # pairs above this are treated as near-duplicates
FENCE = 1.5                      # box-plot rule for outliers, in units of the interquartile range
DIVERGING = LinearSegmentedColormap.from_list("violet_grey_green", [plotting.VIOLET, "#ececec", plotting.GREEN])
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#f3f8fe"] + plotting.SEQUENTIAL)


def separation_table(x, y):
    """How well each feature alone separates the two classes."""
    rows = []
    for feature in config.FEATURES:
        benign, malignant = x.loc[y == 0, feature], x.loc[y == 1, feature]
        pooled_sd = np.sqrt(((len(benign) - 1) * benign.var() + (len(malignant) - 1) * malignant.var()) / (len(x) - 2))
        rows.append({"feature": feature, "measurement": data.measurement_of(feature), "statistic": data.statistic_of(feature),
                     "mean_benign": benign.mean(), "mean_malignant": malignant.mean(),
                     "standardised_difference": (malignant.mean() - benign.mean()) / pooled_sd,
                     "auc_alone": roc_auc_score(y, x[feature]),
                     "p_mann_whitney": stats.mannwhitneyu(malignant, benign).pvalue})
    table = pd.DataFrame(rows)
    table["p_holm"] = evaluation.holm_adjust(table["p_mann_whitney"])
    return table.sort_values("auc_alone", ascending=False).reset_index(drop=True)


def outlier_table(x, y):
    """Values beyond the box-plot fences, per feature, and how many of them belong to malignant cases."""
    rows = []
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    low, high = q1 - FENCE * (q3 - q1), q3 + FENCE * (q3 - q1)
    for feature in config.FEATURES:
        above, below = x[feature] > high[feature], x[feature] < low[feature]
        rows.append({"feature": feature, "above_upper_fence": int(above.sum()), "below_lower_fence": int(below.sum()),
                     "malignant_among_those_above": int(y[above.to_numpy()].sum())})
    flagged = ((x > high) | (x < low)).any(axis=1).to_numpy()
    return pd.DataFrame(rows), flagged


def figure_separation(separation):
    grid = separation.pivot(index="measurement", columns="statistic", values="auc_alone").loc[list(config.MEASUREMENTS), list(config.STATISTICS)]
    grid = grid.loc[grid.max(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.imshow(grid.to_numpy(), cmap=SEQUENTIAL, vmin=0.5, vmax=1.0, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            value = grid.iat[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9, color="white" if value > 0.86 else plotting.INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(["mean", "standard error", "worst"])
    ax.set_yticks(range(len(grid))); ax.set_yticklabels([name.replace("_", " ") for name in grid.index])
    ax.grid(False); ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Separation of malignant from benign by each\nfeature alone (area under the ROC curve)", fontsize=10.5)
    return plotting.save(fig, config.RESULTS_FIG, "fig02a_single_feature_separation")


def figure_distributions(x, y, separation):
    chosen = list(separation["feature"].head(3)) + list(separation["feature"].tail(3))
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
    for ax, feature in zip(axes.ravel(), chosen):
        bins = np.linspace(x[feature].min(), x[feature].max(), 28)
        for label in (0, 1):
            ax.hist(x.loc[y == label, feature], bins=bins, color=plotting.CLASS_COLOURS[label], alpha=0.75, edgecolor="white", linewidth=0.4)
        auc = separation.set_index("feature").loc[feature, "auc_alone"]
        ax.set_title(f"{plotting.pretty(feature)}, AUC {auc:.2f}", fontsize=9.5)
        ax.set_ylabel("Cases")
    axes[0, 0].text(0.97, 0.93, "Benign", color=plotting.INK, transform=axes[0, 0].transAxes, ha="right", fontsize=9,
                    bbox={"facecolor": plotting.COLOUR_BENIGN, "alpha": 0.35, "edgecolor": "none", "pad": 2})
    axes[0, 0].text(0.97, 0.80, "Malignant", color=plotting.INK, transform=axes[0, 0].transAxes, ha="right", fontsize=9,
                    bbox={"facecolor": plotting.COLOUR_MALIGNANT, "alpha": 0.35, "edgecolor": "none", "pad": 2})
    fig.suptitle("The three features that separate the classes best (top row) and the three that separate them least (bottom row)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return plotting.save(fig, config.RESULTS_FIG, "fig02b_best_and_worst_features")


def figure_correlation(correlation, order):
    ordered = correlation.iloc[order, order]
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    image = ax.imshow(ordered.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    labels = [plotting.pretty(name) for name in ordered.index]
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7.5)
    ax.grid(False); ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    bar.set_label("Pearson correlation", fontsize=9); bar.outline.set_visible(False)
    ax.set_title("Correlation between the 30 features, ordered so that similar features sit together")
    return plotting.save(fig, config.RESULTS_FIG, "fig02c_correlation")


def figure_pca(variance, scores, y):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    cumulative = np.cumsum(variance)
    left.bar(range(1, 11), variance[:10], color=plotting.NEUTRAL, width=0.62)
    left.plot(range(1, 11), cumulative[:10], color=plotting.INK, marker="o", lw=1.6)
    for k in (1, 2, 3, 10):
        left.annotate(f"{cumulative[k - 1]:.0%}", (k, cumulative[k - 1]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5)
    left.set_xticks(range(1, 11)); left.set_ylim(0, 1.08)
    left.set_xlabel("Principal component"); left.set_ylabel("Share of variance")
    left.set_title("Bars show each component,\nthe line shows the running total", fontsize=10)
    for label in (0, 1):
        right.scatter(scores[y == label, 0], scores[y == label, 1], s=16, color=plotting.CLASS_COLOURS[label], alpha=0.75,
                      edgecolor="white", linewidth=0.4)
    for label, height in ((0, 0.94), (1, 0.86)):
        right.text(0.03, height, plotting.CLASS_NAMES[label], transform=right.transAxes, fontsize=9, color=plotting.INK,
                   bbox={"facecolor": plotting.CLASS_COLOURS[label], "alpha": 0.35, "edgecolor": "none", "pad": 2})
    right.set_xlabel(f"First component ({variance[0]:.0%} of variance)"); right.set_ylabel(f"Second component ({variance[1]:.0%})")
    right.set_title("Cases on the first two components", fontsize=10)
    return plotting.save(fig, config.RESULTS_FIG, "fig02d_pca")


def main():
    make_folders()
    plotting.use_style()
    summary = Summary("STAGE 2. EXPLORATORY ANALYSIS (DEVELOPMENT ROWS ONLY)")
    x, y, _, _ = data.development_and_test()
    summary.add("Rows used", f"{len(x)} development rows, {int((y == 0).sum())} benign and {int(y.sum())} malignant "
                             f"({y.mean():.1%} malignant). A classifier that always answers benign is right {1 - y.mean():.1%} of the time.")

    # --- Scale of the features ----------------------------------------------
    spread = x.std()
    scale = pd.DataFrame([{"largest_standard_deviation": spread.max(), "feature_with_largest": spread.idxmax(),
                           "smallest_standard_deviation": spread.min(), "feature_with_smallest": spread.idxmin(),
                           "ratio": spread.max() / spread.min()}])
    save_table(scale, "02_scale_of_features")
    summary.add("Scale of the features", scale.T)

    # --- Separation of the classes by single features -----------------------
    separation = separation_table(x, y)
    save_table(separation, "02_single_feature_separation")
    summary.add("Each feature alone, ordered by area under the ROC curve", separation.round(4))
    by_statistic = separation.groupby("statistic")["auc_alone"].agg(["mean", "min", "max"]).loc[list(config.STATISTICS)]
    save_table(by_statistic, "02_separation_by_statistic", index=True)
    summary.add("Area under the ROC curve of single features, by type of summary", by_statistic.round(3))

    # --- Outliers ------------------------------------------------------------
    outliers, flagged = outlier_table(x, y)
    save_table(outliers, "02_outliers_by_feature")
    overview = pd.DataFrame([{"rows_with_at_least_one_value_beyond_a_fence": int(flagged.sum()), "share_of_rows": flagged.mean(),
                              "malignant_share_among_those_rows": y[flagged].mean(), "malignant_share_among_other_rows": y[~flagged].mean(),
                              "values_above_upper_fence": int(outliers["above_upper_fence"].sum()),
                              "of_which_from_malignant_cases": int(outliers["malignant_among_those_above"].sum()),
                              "values_below_lower_fence": int(outliers["below_lower_fence"].sum())}])
    save_table(overview, "02_outlier_overview")
    summary.add(f"Outliers by the box-plot rule ({FENCE} interquartile ranges beyond the quartiles)", overview.T)

    # --- Skewness and the effect of a log transform --------------------------
    skew = pd.DataFrame({"skewness": x.skew(), "skewness_after_log": np.log1p(x).skew()})
    skew_summary = pd.DataFrame([{"features_with_skewness_above_1": int((skew["skewness"] > 1).sum()),
                                  "after_log_transform": int((skew["skewness_after_log"] > 1).sum()),
                                  "median_skewness": skew["skewness"].median(), "median_after_log": skew["skewness_after_log"].median()}])
    save_table(skew, "02_skewness", index=True)
    summary.add("Skewness", skew_summary.T)

    # --- Correlation ---------------------------------------------------------
    correlation = x.corr()
    pairs = correlation.where(np.triu(np.ones(correlation.shape, dtype=bool), k=1)).stack().dropna().rename("correlation").reset_index()
    pairs.columns = ["feature_a", "feature_b", "correlation"]
    pairs = pairs.reindex(pairs["correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    save_table(pairs, "02_correlation_pairs")
    tree = linkage(squareform(1 - correlation.abs().to_numpy(), checks=False), method="average")
    clusters = fcluster(tree, t=1 - HIGH_CORRELATION, criterion="distance")
    cluster_table = pd.DataFrame({"feature": correlation.index, "cluster": clusters}).sort_values(["cluster", "feature"])
    save_table(cluster_table, "02_correlation_clusters")
    groups = cluster_table.groupby("cluster")["feature"].apply(list)
    eigenvalues = np.linalg.eigvalsh(correlation.to_numpy())
    structure = pd.DataFrame([{"pairs_with_absolute_correlation_above_0.9": int((pairs["correlation"].abs() > HIGH_CORRELATION).sum()),
                               "pairs_in_total": len(pairs), "largest_correlation": pairs["correlation"].iloc[0],
                               "pair": f"{pairs['feature_a'].iloc[0]} and {pairs['feature_b'].iloc[0]}",
                               "most_negative_correlation": pairs["correlation"].min(),
                               "clusters_at_average_absolute_correlation_0.9": int(clusters.max()),
                               "features_in_the_largest_cluster": int(groups.map(len).max()),
                               "condition_number_of_correlation_matrix": eigenvalues.max() / eigenvalues.min()}])
    save_table(structure, "02_correlation_structure")
    summary.add("Correlation structure", structure.T)
    summary.add("Ten strongest correlations", pairs.head(10).round(4))
    summary.add("Groups of features that move together (average absolute correlation of 0.9 or more)",
                "\n".join(", ".join(members) for members in groups if len(members) > 1))

    # --- Principal components ------------------------------------------------
    scaler = StandardScaler().fit(x)
    pca = PCA().fit(scaler.transform(x))
    scores = pca.transform(scaler.transform(x))
    variance = pca.explained_variance_ratio_
    variance_table = pd.DataFrame({"component": range(1, 31), "share_of_variance": variance, "cumulative_share": np.cumsum(variance)})
    save_table(variance_table, "02_pca_variance")
    components_for = {f"components_for_{int(level * 100)}_percent": int(np.argmax(np.cumsum(variance) >= level) + 1) for level in (0.80, 0.90, 0.95, 0.99)}
    summary.add("Principal components of the standardised features", pd.concat([variance_table.head(10).set_index("component").T.round(4)]))
    summary.add("Components needed for a given share of variance", pd.Series(components_for))
    loadings = pd.DataFrame(pca.components_[:3].T, index=config.FEATURES, columns=["pc1", "pc2", "pc3"])
    save_table(loadings, "02_pca_loadings", index=True)
    summary.add("Largest loadings on the first two components",
                pd.DataFrame({"pc1": loadings["pc1"].abs().sort_values(ascending=False).head(6).index,
                              "pc2": loadings["pc2"].abs().sort_values(ascending=False).head(6).index}))
    class_gap = pd.DataFrame([{"component": k + 1, "auc_alone": max(roc_auc_score(y, scores[:, k]), 1 - roc_auc_score(y, scores[:, k]))} for k in range(5)])
    save_table(class_gap, "02_pca_class_separation")
    summary.add("Separation of the classes by each of the first five components alone", class_gap.round(3))

    figure_separation(separation)
    figure_distributions(x, y, separation)
    figure_correlation(correlation, leaves_list(tree))
    figure_pca(variance, scores, y)
    summary.write("02_eda")


if __name__ == "__main__":
    main()
