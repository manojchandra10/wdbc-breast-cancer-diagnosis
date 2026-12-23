# %% [markdown]
# # Lab 2. Feature analysis
#
# COMP4139 Machine Learning. Breast cancer diagnosis data (WDBC).
#
# The lab sheet gives code to run and asks questions along the way. This notebook runs every block of the sheet, does the tasks the sheet leaves open ("try yourself", "check how to use") and answers each question next to the output that supports the answer. Section 1 covers part 2.1 of the sheet, section 2 covers part 2.2, section 3 covers the additional questions and section 4 lists all answers in one place.
#
# Where the code of the sheet no longer runs unchanged on current library versions, the change is stated.

# %% [markdown]
# ## 0. Setup

# %%
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import seaborn as sns
import scipy
from scipy.stats import pearsonr

import sklearn
from sklearn import datasets, linear_model
from sklearn import preprocessing
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_RAW = PROJECT_ROOT / "data" / "raw"

RANDOM_STATE = 42
FENCE = 1.5                  # box-plot rule for outliers, in interquartile ranges
N_SELECTED = 5               # features kept by each selection method in section 3
LAB_SPLIT_SEED = 1           # the split that Lab 3 uses, needed for section 3B

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 80, "axes.spines.top": False, "axes.spines.right": False})
print("pandas", pd.__version__, "| numpy", np.__version__, "| scikit-learn", sklearn.__version__, "| seaborn", sns.__version__)

# %% [markdown]
# ## 1. Load the WDBC data and look at it (sheet part 2.1)
#
# ### A. Load the file and display its structure

# %%
all_df = pd.read_csv(DATA_RAW / "WDBC.csv", index_col=False)
print(all_df.shape)
all_df.head()

# %% [markdown]
# **Meaning of the columns.** The file has 569 rows and 32 columns. Each row is one fine needle aspirate of a breast mass. A digitised image of the sample was analysed and ten measurements were taken on every cell nucleus in it. The file stores three summaries of each measurement over the nuclei of one image, which gives the 30 features.
#
# | Measurement | Meaning in the dataset document |
# |---|---|
# | radius | mean distance from the centre of the nucleus to points on its outline |
# | texture | standard deviation of the grey-scale values |
# | perimeter | length of the outline |
# | area | area inside the outline |
# | smoothness | local variation in the radius lengths |
# | compactness | perimeter² / area - 1 |
# | concavity | severity of the concave parts of the outline |
# | concave points | number of concave parts of the outline |
# | symmetry | symmetry of the outline |
# | fractal dimension | "coastline approximation" - 1 |
#
# | Suffix | Summary over the nuclei of one image |
# |---|---|
# | `_mean` | mean |
# | `_se` | standard error |
# | `_worst` | mean of the three largest values |
#
# Two column names in the file differ from the document. `fractual dimension` is a misspelling of fractal dimension, and `concave points` contains a space. They are kept as they are in this notebook, so that the code of the sheet runs unchanged.

# %% [markdown]
# ### B. Drop the ID column

# %%
print("IDs are unique:", all_df["ID"].is_unique)
all_df.drop("ID", axis=1, inplace=True)
all_df.head()

# %% [markdown]
# ### C. Quick description of the data

# %%
all_df.info()

# %%
print("Missing cells:", int(all_df.isna().sum().sum()))
print("Repeated rows:", int(all_df.duplicated().sum()))

# %% [markdown]
# ### D. Basic statistics and the value range of each feature

# %%
all_df.describe()

# %%
# The same statistics with one feature per row, which is easier to scan for ranges.
ranges = all_df.describe().T[["min", "max", "mean", "std"]]
ranges["max / min"] = ranges["max"] / ranges["min"].replace(0, np.nan)
display(ranges.sort_values("std", ascending=False).round(4))
print(f"Largest standard deviation  {ranges['std'].max():10.4f}  ({ranges['std'].idxmax()})")
print(f"Smallest standard deviation {ranges['std'].min():10.4f}  ({ranges['std'].idxmin()})")
print(f"Ratio                       {ranges['std'].max() / ranges['std'].min():10,.0f}")

# %% [markdown]
# **Observation on the value ranges.** The features live on very different scales. `area_worst` runs from 185 to 4,254 and has a standard deviation of 569. `fractual dimension_se` runs from 0.0009 to 0.0298 and has a standard deviation of 0.0026. The ratio of the two standard deviations is about 215,000. Six columns have a minimum of exactly zero (the three concavity columns and the three concave points columns), and no value is negative.

# %% [markdown]
# ### E. Distribution of benign and malignant

# %%
counts = all_df["Diagnosis"].value_counts()
print(counts)
print((counts / counts.sum()).round(4))

# %% [markdown]
# **Question. Is the benign/malignant balance? Why is it important to check the distribution?**
#
# 357 cases are benign (62.7%) and 212 are malignant (37.3%). The classes are not balanced, although the imbalance is mild, about 1.7 to 1.
#
# The check matters for three reasons.
#
# 1. It sets the baseline. A rule that always answers "benign" is right for 62.7% of the cases, so an accuracy figure only means something above that level.
# 2. It decides how to split. With unequal classes a random split can give a training part and a test part with different class shares, so the splits in Lab 3 and Lab 5 should be stratified.
# 3. It warns about the choice of metric. Accuracy counts both kinds of error equally and is dominated by the larger class. Here the smaller class is the one that matters most, because a missed malignant tumour costs more than a false alarm. Lab 5 comes back to this with recall and precision.

# %% [markdown]
# ### F. Bar chart of the two classes
#
# The two `replace` lines are the code of the sheet. In pandas 3 they leave the column with the generic `object` type, which later code would treat as text, so the column is converted to integers afterwards.

# %%
all_df['Diagnosis'] = all_df['Diagnosis'].replace('B', 0, regex=True)
all_df['Diagnosis'] = all_df['Diagnosis'].replace('M', 1, regex=True)
print("Type after the two replace calls:", all_df['Diagnosis'].dtype)
all_df['Diagnosis'] = all_df['Diagnosis'].astype(int)
print("Type after conversion:           ", all_df['Diagnosis'].dtype)

fig, ax = plt.subplots(figsize=(4.5, 3.2))
sns.countplot(x="Diagnosis", data=all_df, ax=ax)
ax.set_xticks([0, 1]); ax.set_xticklabels(["0 = benign", "1 = malignant"])
for bar in ax.patches:
    ax.annotate(int(bar.get_height()), (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom")
plt.show()

# %% [markdown]
# ### G. Box plots of every feature, value range and outliers

# %%
data_mean = all_df.iloc[:, :]
data_mean.plot(kind='box', subplots=True, layout=(8, 4), sharex=False, sharey=False, fontsize=12, figsize=(15, 20));
plt.tight_layout()
plt.show()

# %% [markdown]
# The first panel is the diagnosis itself, because the column is numeric now. The other 30 panels show points beyond the whiskers in almost every feature, nearly all of them on the high side. The next cell counts them and checks which class they come from.

# %%
features = all_df.drop("Diagnosis", axis=1)
q1, q3 = features.quantile(0.25), features.quantile(0.75)
upper, lower = q3 + FENCE * (q3 - q1), q1 - FENCE * (q3 - q1)
above, below = features.gt(upper), features.lt(lower)
malignant = all_df["Diagnosis"].eq(1)

outliers = pd.DataFrame({"above upper whisker": above.sum(), "below lower whisker": below.sum(),
                         "malignant among those above": above[malignant].sum()})
display(outliers.sort_values("above upper whisker", ascending=False).head(10))
flagged = (above | below).any(axis=1)
print(f"Values above an upper whisker        {int(above.sum().sum())}, of which {int(above[malignant].sum().sum())} belong to malignant cases")
print(f"Values below a lower whisker         {int(below.sum().sum())}")
print(f"Rows with at least one such value    {int(flagged.sum())} of {len(all_df)} ({flagged.mean():.1%})")
print(f"Share malignant among those rows     {all_df.loc[flagged, 'Diagnosis'].mean():.1%}")
print(f"Share malignant among the other rows {all_df.loc[~flagged, 'Diagnosis'].mean():.1%}")

# %%
# Three ways to handle outliers without deleting rows, shown on the most skewed feature.
from sklearn.preprocessing import RobustScaler, StandardScaler

most_skewed = features.skew().idxmax()
column = features[most_skewed]
clipped = column.clip(upper=column.quantile(0.99))
handled = pd.DataFrame({
    "as recorded": column,
    "clipped at the 99th percentile": clipped,
    "log(1 + x)": np.log1p(column),
})
summary = pd.DataFrame({"skewness": handled.skew(), "largest value in standard deviations from the mean": (handled.max() - handled.mean()) / handled.std()})
print("Feature:", most_skewed)
display(summary.round(2))
print("Features with skewness above 1, as recorded:", int((features.skew() > 1).sum()), "| after log(1 + x):", int((np.log1p(features).skew() > 1).sum()))

# The median and interquartile range barely move when extreme values are present, unlike the mean and standard deviation.
standard, by_quartiles = StandardScaler().fit(features[[most_skewed]]), RobustScaler().fit(features[[most_skewed]])
print(f"StandardScaler centre {standard.mean_[0]:.2f}, scale {standard.scale_[0]:.2f} | RobustScaler centre {by_quartiles.center_[0]:.2f}, scale {by_quartiles.scale_[0]:.2f}")

# %% [markdown]
# **Question. How can we handle outliers?**
#
# Before choosing a treatment it is worth asking what the outliers are. The box-plot rule flags 605 values above an upper whisker and only 3 below a lower one. 469 of the 605 high values (78%) belong to malignant cases. 171 rows (30.1%) have at least one flagged value, and two thirds of those rows are malignant, against a quarter of the other rows. Most of these points are large, irregular nuclei, which is the signal a classifier needs. They are the upper tails of skewed distributions, and nothing suggests that they are measurement errors.
#
# The options, in the order I would consider them:
#
# 1. **Check for errors first.** An impossible value, such as a negative area, should be corrected or removed. None was found here.
# 2. **Keep the rows.** Deleting the flagged rows would remove 30% of the data and a disproportionate share of the malignant cases.
# 3. **Transform.** A logarithm pulls in a long right tail. For `area_se` it lowers the skewness from 5.45 to 0.85 and brings the largest value from 11 standard deviations above the mean to 4. Over all features, the number with skewness above 1 falls from 22 to 15.
# 4. **Clip.** Capping `area_se` at its 99th percentile lowers the skewness to 2.03. The cap has to be learned from the training rows only.
# 5. **Scale with the median and the interquartile range.** `RobustScaler` centres on the median (24.5) and scales by the interquartile range (27.3), which extreme values barely move. `StandardScaler` uses the mean (40.3) and the standard deviation (45.5), which they inflate.
# 6. **Use a model that is not sensitive to them.** Trees and forests split on the order of the values, so extreme values have little effect on them.

# %% [markdown]
# ### H. Value ranges of the features side by side

# %%
fig, ax = plt.subplots(1, figsize=(20, 8))
sns.boxplot(data=all_df.iloc[:, 1:11], ax=ax)
plt.show()

# %% [markdown]
# The sheet says to try more features. The next figure shows all 30 on one axis, first on the original scale and then on a logarithmic scale, which is the only way to see the small ones at all.

# %%
fig, axes = plt.subplots(2, 1, figsize=(20, 12))
sns.boxplot(data=features, ax=axes[0])
axes[0].set_title("All 30 features, original scale", loc="left")
sns.boxplot(data=features.replace(0, np.nan), ax=axes[1])
axes[1].set_yscale("log")
axes[1].set_title("All 30 features, logarithmic scale (zeros left out)", loc="left")
for ax in axes:
    ax.tick_params(axis="x", rotation=90)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Question. What do you observe? Any potential problems?**
#
# On a shared axis only `area_mean` is visible among the first ten features. Its box spans hundreds of units, while smoothness, compactness, concavity, symmetry and fractal dimension are squeezed into a line near zero. With all 30 features the three area columns dominate, and the logarithmic axis shows values from about 0.001 to more than 4,000.
#
# The difference in scale comes from the units and says nothing about importance. It is a problem for every method that adds up or compares raw feature values.
#
# - k-nearest neighbours and support vector machines with an RBF kernel work on Euclidean distances, which the area columns would dominate (section 2C measures this).
# - PCA looks for directions of largest variance and would simply return the area columns.
# - A penalised linear model such as logistic regression shrinks all coefficients with the same strength, which hits small-scale features much harder.
# - Gradient-based training (logistic regression, neural networks) converges slowly when the inputs differ in scale.
#
# Trees are the exception. This is the reason for standardising the features in section 2C.

# %% [markdown]
# ### I. Box plots by diagnosis

# %%
fig, axes = plt.subplots(nrows=8, ncols=4, figsize=(15, 20))
fig.subplots_adjust(hspace=.2, wspace=.5)
axes = axes.ravel()

for i, col in enumerate(all_df.columns[1:]):
    _ = sns.boxplot(y=col, x='Diagnosis', data=all_df, ax=axes[i])
for ax in axes[len(all_df.columns) - 1:]:
    ax.set_visible(False)
plt.show()

# %% [markdown]
# Reading 30 panels by eye is slow and subjective, so the next cell puts a number on each panel. The area under the ROC curve of a single feature is the probability that a randomly chosen malignant case has a larger value than a randomly chosen benign case. A value of 0.5 means the feature does not separate the classes at all.

# %%
from sklearn.metrics import roc_auc_score

y_all = all_df["Diagnosis"].to_numpy()
separation = pd.DataFrame({
    "mean, benign": features[y_all == 0].mean(),
    "mean, malignant": features[y_all == 1].mean(),
    "AUC alone": [roc_auc_score(y_all, features[c]) for c in features.columns],
})
pooled_sd = np.sqrt(((y_all == 0).sum() - 1) * features[y_all == 0].var() + ((y_all == 1).sum() - 1) * features[y_all == 1].var()) / np.sqrt(len(y_all) - 2)
separation["difference in pooled standard deviations"] = (separation["mean, malignant"] - separation["mean, benign"]) / pooled_sd
separation = separation.sort_values("AUC alone", ascending=False)
display(separation.round(4))
print("Features with AUC above 0.9:", int((separation["AUC alone"] > 0.9).sum()))
print("Features with AUC between 0.45 and 0.55:", list(separation.index[separation["AUC alone"].between(0.45, 0.55)]))

# %% [markdown]
# **Question. Can you identify some useful features?**
#
# Yes. In the panels the two boxes barely overlap for the size features (radius, perimeter, area), for concavity and for concave points, in their `mean` and `worst` versions. The table puts numbers on it. Eleven features have an AUC above 0.9 on their own. The best is `perimeter_worst` with 0.976, followed by `radius_worst` (0.970), `area_worst` (0.970), `concave points_worst` (0.967) and `concave points_mean` (0.964). Malignant cases have larger nuclei with more irregular outlines.
#
# At the other end, `texture_se`, `fractual dimension_mean`, `smoothness_se` and `symmetry_se` have an AUC between 0.44 and 0.51, so each of them alone is no better than a coin. The `worst` version of a measurement separates the classes better than its `mean` for eight of the ten measurements, and the `se` version is the weakest of the three for nine of the ten.
#
# Two cautions. A feature that is useless alone can still help in combination with others. And the eleven strong features are not eleven independent pieces of evidence, as the correlation matrix in the next section shows.

# %% [markdown]
# ### J. Correlation matrix
#
# The Pearson correlation of two features x and y is their covariance divided by the product of their standard deviations,
#
# r = Σ (xᵢ - x̄)(yᵢ - ȳ) / sqrt( Σ (xᵢ - x̄)² · Σ (yᵢ - ȳ)² ).
#
# It lies between -1 and +1. A value of +1 means the points lie exactly on a rising straight line, -1 on a falling one, and 0 means there is no linear relation. It measures linear association only, so two features can be strongly related and still have a correlation near zero. The next cell checks the formula against `pearsonr`, which the sheet imports, and against pandas.

# %%
x_values, y_values = all_df["radius_mean"].to_numpy(), all_df["perimeter_mean"].to_numpy()
by_formula = ((x_values - x_values.mean()) * (y_values - y_values.mean())).sum() / np.sqrt(((x_values - x_values.mean()) ** 2).sum() * ((y_values - y_values.mean()) ** 2).sum())
print(f"By the formula {by_formula:.6f} | scipy pearsonr {pearsonr(x_values, y_values)[0]:.6f} | pandas {all_df['radius_mean'].corr(all_df['perimeter_mean']):.6f}")

# %%
corrMatt = all_df.corr(numeric_only=True)

# Generate a mask for the upper triangle
mask = np.zeros_like(corrMatt)
mask[np.triu_indices_from(mask)] = True

# Set up the matplotlib figure
fig, ax = plt.subplots(figsize=(20, 12))
plt.title('Breast Cancer Feature Correlation')

# Generate a custom diverging colour map
cmap = sns.diverging_palette(260, 10, as_cmap=True)

# Draw the heatmap with the mask and correct aspect ratio
sns.heatmap(corrMatt, vmax=1.2, square=False, cmap=cmap, mask=mask, ax=ax, annot=True, fmt='.2g', linewidths=1, annot_kws={"size": 7});
plt.show()

# %%
feature_corr = features.corr()
pairs = feature_corr.where(np.triu(np.ones(feature_corr.shape, dtype=bool), k=1)).stack().dropna().rename("r").reset_index()
pairs.columns = ["feature a", "feature b", "r"]
pairs = pairs.reindex(pairs["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)
display(pairs.head(12).round(4))
print(f"Pairs of features: {len(pairs)} | with |r| above 0.9: {(pairs['r'].abs() > 0.9).sum()} | with |r| above 0.75: {(pairs['r'].abs() > 0.75).sum()}")
print(f"Most negative correlation: {pairs['r'].min():.3f} ({pairs.loc[pairs['r'].idxmin(), 'feature a']} and {pairs.loc[pairs['r'].idxmin(), 'feature b']})")
with_target = features.corrwith(all_df["Diagnosis"]).sort_values(ascending=False)
print("\nCorrelation of each feature with the diagnosis, largest and smallest")
print(pd.concat([with_target.head(5), with_target.tail(5)]).round(3).to_string())

print("\nSelected correlations")
for a, b in (("radius_mean", "radius_worst"), ("concavity_mean", "area_mean"), ("concavity_mean", "perimeter_mean"),
             ("concavity_mean", "concave points_mean"), ("compactness_mean", "concavity_mean"), ("compactness_mean", "concave points_mean")):
    print(f"  {a} and {b}: {feature_corr.loc[a, b]:.3f}")

# Radius, perimeter and area describe the same size. For a circle, perimeter = 2 pi r and area = pi r squared.
print(f"\nperimeter_mean / (2 pi radius_mean): median {np.median(all_df['perimeter_mean'] / (2 * np.pi * all_df['radius_mean'])):.3f}")
print(f"area_mean / (pi radius_mean squared): median {np.median(all_df['area_mean'] / (np.pi * all_df['radius_mean'] ** 2)):.3f}")

# %% [markdown]
# **Question. What can you observe from the above correlation table?**
#
# - **Radius, perimeter and area are the same information three times.** `radius_mean` and `perimeter_mean` have r = 0.998, and the correlations among radius, perimeter and area are all above 0.97 within the `mean` group and within the `worst` group. This is geometry. For a circle the perimeter is 2πr and the area is πr², and the nuclei are close to that (the median ratios are 1.03 and 0.98). This agrees with the first observation printed in the sheet.
# - **The `mean` and `worst` versions of a measurement move together**, for example r = 0.970 between `radius_mean` and `radius_worst`.
# - **Concavity, concave points and compactness form a second group**, with correlations of 0.83 to 0.92 among their `mean` versions. Their correlations with the size group are moderate, 0.69 between `concavity_mean` and `area_mean` and 0.72 with `perimeter_mean`. This matches the second observation printed in the sheet.
# - In total 21 of the 435 pairs of features have |r| above 0.9 and 53 have |r| above 0.75. Negative correlations are few and weak. The strongest is -0.31, between `radius_mean` and `fractual dimension_mean`.
# - The `Diagnosis` row of the heatmap repeats the finding of section I. The strongest linear links with the diagnosis are `concave points_worst` (0.79) and `perimeter_worst` (0.78), and five features have a correlation between -0.07 and +0.08 with it.
#
# The consequence is that 30 columns hold far fewer than 30 independent pieces of information. That is the case for PCA and for feature selection in the next sections. Strong correlation also makes the coefficients of a linear model unstable, and it splits the importance of one signal between duplicate columns in a random forest (Lab 4).

# %% [markdown]
# ### K. Scatter plots of the first ten "mean" features

# %%
sns.pairplot(all_df[list(all_df.columns[1:11]) + ['Diagnosis']], hue="Diagnosis", height=1.3, plot_kws={"s": 6});
plt.show()

# %% [markdown]
# The sheet says other features may be plotted as well. The grid below takes the five features with the highest single-feature AUC from section I.

# %%
top_five = list(separation.index[:5])
sns.pairplot(all_df[top_five + ["Diagnosis"]], hue="Diagnosis", height=1.9, plot_kws={"s": 10});
plt.show()

# %%
# Spread of each of the ten mean features within each class.
spread = all_df.groupby("Diagnosis")[list(all_df.columns[1:11])].std().T
spread.columns = ["sd, benign", "sd, malignant"]
spread["ratio"] = spread["sd, malignant"] / spread["sd, benign"]
display(spread.round(4))

# %% [markdown]
# **Question. What do you observe from the above scatter plots?**
#
# - On the diagonal the two class distributions stand well apart for radius, perimeter, area, concavity and concave points, and they overlap heavily for smoothness, symmetry and fractal dimension. This agrees with the two observations printed in the sheet, with one refinement. Texture sits in between (AUC 0.78 in section I), so it does carry some information.
# - Radius, perimeter and area plot as thin curves against each other. Radius against perimeter is a straight line and radius against area is a parabola, as the geometry says.
# - Malignant cases vary much more among themselves than benign cases. The table of standard deviations shows a ratio of 1.6 to 2.7 for the size, compactness, concavity and concave points features, and a ratio close to 1 for texture, smoothness, symmetry and fractal dimension.
# - The classes overlap in a band in every panel. No pair of features separates them completely, so some cases will be hard for any classifier built on two features.
# - In the second grid, with the five best single features, the boundary between the classes is close to a straight line in each panel. A linear classifier should therefore already do well.

# %% [markdown]
# ## 2. Data pre-processing and analysis (sheet part 2.2)
#
# ### A. Missing data
#
# The file has no missing values, so the four tools the sheet names are tried on a copy in which values have been removed on purpose. Because the true values are known, the size of the imputation error can be measured.

# %%
from sklearn.impute import SimpleImputer

rng = np.random.default_rng(RANDOM_STATE)
with_gaps = features.copy()
gap_columns = ["area_mean", "texture_mean"]
truth = {}
for column in gap_columns:
    rows = rng.choice(len(with_gaps), size=40, replace=False)       # 7% of the rows
    truth[column] = (rows, features[column].to_numpy()[rows])
    with_gaps.loc[rows, column] = np.nan
print("Missing values per column\n", with_gaps.isna().sum()[lambda s: s > 0].to_string(), sep="")

print("\ndropna() on rows       ", with_gaps.dropna().shape, "rows with a gap are removed")
print("dropna(axis=1)         ", with_gaps.dropna(axis=1).shape, "columns with a gap are removed")
print("drop(columns=[...])    ", with_gaps.drop(columns=gap_columns).shape, "named columns are removed")
print("fillna(median)         ", with_gaps.fillna(with_gaps.median()).isna().sum().sum(), "missing values left")

# check how to use
imputer = SimpleImputer(strategy="median")
imputed = pd.DataFrame(imputer.fit_transform(with_gaps), columns=with_gaps.columns)
print("SimpleImputer(median)  ", int(imputed.isna().sum().sum()), "missing values left. Medians it learned:",
      {c: round(float(imputer.statistics_[with_gaps.columns.get_loc(c)]), 2) for c in gap_columns})

errors = []
for strategy in ("mean", "median"):
    filled = SimpleImputer(strategy=strategy).fit_transform(with_gaps)
    for column in gap_columns:
        rows, true_values = truth[column]
        errors.append({"strategy": strategy, "column": column,
                       "mean absolute error of the filled values": np.abs(filled[rows, with_gaps.columns.get_loc(column)] - true_values).mean(),
                       "standard deviation of the column": features[column].std()})
display(pd.DataFrame(errors).round(2))

# %% [markdown]
# **Task. Check how to use `dropna()`, `drop()`, `fillna()` and `SimpleImputer()`.**
#
# With 40 values removed from each of two columns, `dropna()` on rows keeps 494 of the 569 rows, so 13% of the cases are lost to gaps in two columns. Dropping the two columns keeps every row and loses two features. Filling keeps everything and puts one typical value in each gap.
#
# Filling has a cost too. With the median strategy the filled values of `area_mean` are off by 230 on average, about two thirds of the standard deviation of the column (352). The median does better than the mean for `area_mean` (230 against 256) because the column is skewed, and the two are practically equal for `texture_mean`, which is close to symmetric.
#
# Three practical points.
#
# - `SimpleImputer` learns its medians in `fit` and applies them in `transform`. It has to be fitted on the training rows and then applied to the test rows. Otherwise the test rows shape the values that are filled in.
# - A constant fill shrinks the variance of the column and weakens its correlations with other columns. When many values are missing, an imputer that uses the other features (`KNNImputer` or `IterativeImputer`) is the better tool, and it would work well here because the features are so strongly correlated.
# - The fact that a value is missing can itself be informative. `SimpleImputer(add_indicator=True)` adds a 0/1 column that records it.

# %% [markdown]
# ### B. Categorical text to numbers
#
# WDBC has one text column, the diagnosis, and it has two values, so a single 0/1 column is enough. To see the difference between the two encoders of the sheet, the next cell uses the weather example from the sheet.

# %%
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

weather = pd.DataFrame({"weather": ["sunny", "windy", "cloudy", "snowy", "sunny", "cloudy"]})

# check how to use:
ordinal_encoder = OrdinalEncoder()
weather["ordinal code"] = ordinal_encoder.fit_transform(weather[["weather"]]).ravel()
print("Categories in the order of their codes:", list(ordinal_encoder.categories_[0]))

# check how to use:
cat_encoder = OneHotEncoder()
one_hot = cat_encoder.fit_transform(weather[["weather"]])
print("One-hot output type:", type(one_hot).__name__, "with shape", one_hot.shape)
display(pd.concat([weather, pd.DataFrame(one_hot.toarray(), columns=cat_encoder.get_feature_names_out())], axis=1))

# %% [markdown]
# **Task. Check how to use `OrdinalEncoder` and `OneHotEncoder`.**
#
# `OrdinalEncoder` gives each category one number, in alphabetical order unless told otherwise (cloudy 0, snowy 1, sunny 2, windy 3). A model then reads "windy" as three times "snowy", and "sunny" as lying between "snowy" and "windy", which means nothing for weather. Ordinal codes fit categories that have a real order, such as a tumour grade of 1, 2 or 3, and the order should then be passed in with `categories=[...]`.
#
# `OneHotEncoder` gives each category its own 0/1 column, so no order and no distance is implied. The result is a sparse matrix by default, because most entries are zero. The price is one column per category. For a linear model one of those columns is redundant, and `drop="first"` removes it.
#
# In WDBC the only text column is the label. `LabelEncoder`, which Lab 3 uses, is the encoder meant for labels. With two classes the ordinal view and the one-hot view come to the same thing, a single 0/1 column.

# %% [markdown]
# ### C. Feature normalisation

# %%
# Assign features to X
X = all_df.drop('Diagnosis', axis=1)

# Normalise the features to use zero mean normalisation
# only for the first 10 features, but try yourself to visualise more features

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
Xs = scaler.fit_transform(X)
fig, ax = plt.subplots(1, figsize=(20, 8))
sns.boxplot(data=Xs, ax=ax)
ax.set_xticks(range(X.shape[1])); ax.set_xticklabels(X.columns, rotation=90)
plt.show()
print("Means after scaling, largest absolute value:", f"{np.abs(Xs.mean(axis=0)).max():.2e}")
print("Standard deviations after scaling, range:", Xs.std(axis=0).min().round(6), "to", Xs.std(axis=0).max().round(6))

# %%
# What the scale does to a distance. Share of the squared Euclidean distance between two cases that comes from the two area features.
area_columns = [X.columns.get_loc(c) for c in ("area_mean", "area_worst")]
pairs_of_rows = np.random.default_rng(RANDOM_STATE).choice(len(X), size=(2000, 2))
for label, matrix in (("original units", X.to_numpy()), ("standardised", Xs)):
    squared = (matrix[pairs_of_rows[:, 0]] - matrix[pairs_of_rows[:, 1]]) ** 2
    print(f"{label:<15} share of squared distance from area_mean and area_worst: {squared[:, area_columns].sum() / squared.sum():.1%}")

# %% [markdown]
# **Question. Why do we need to normalise the feature values?**
#
# Because many methods treat a difference of one unit as the same in every feature. In the original units, 99.2% of the squared Euclidean distance between two cases comes from the two columns `area_mean` and `area_worst`. A nearest-neighbour classifier on the raw data is therefore a classifier on area alone. After standardisation the same two columns contribute 7.1%, close to the 6.7% that two columns out of 30 get with equal weights.
#
# Standardisation subtracts the mean of each feature and divides by its standard deviation, z = (x - mean) / sd. Every feature then has mean 0 and standard deviation 1. The shape of each distribution is unchanged, so the long right tails are still visible in the box plot above.
#
# Scale matters for distance-based methods (k-nearest neighbours, support vector machines with an RBF kernel, k-means), for PCA, for penalised linear models and for anything trained by gradient descent. It does not matter for trees and forests. Gaussian naive Bayes is hardly affected either, because it models each feature on its own scale. Lab 3 and Lab 4 test these statements.
#
# One caution for the later labs. `scaler.fit_transform(X)` above uses all 569 rows. When a model is evaluated on held-out rows, the scaler should be fitted on the training rows only and then applied to the others. A `Pipeline` does this automatically.

# %% [markdown]
# ### D. PCA with NumPy
#
# The code of the sheet, followed by checks of what each object is.

# %%
Xs_centered = Xs - Xs.mean(axis=0)
U, s, Vt = np.linalg.svd(Xs_centered)
c1 = Vt.T[:, 0]  # first mode of PC
c2 = Vt.T[:, 1]  # second mode of PC

W2 = Vt.T[:, :2]  # only retain the first two principle components.
X2D = Xs_centered.dot(W2)  # project the data into PCA space

PCA_df = pd.DataFrame()
PCA_df['PCA_1'] = X2D[:, 0]
PCA_df['PCA_2'] = X2D[:, 1]

# %%
n = Xs_centered.shape[0]
print("Shapes: U", U.shape, "| s", s.shape, "| Vt", Vt.shape)
print("The rows of Vt are orthonormal:", np.allclose(Vt @ Vt.T, np.eye(Vt.shape[0])))

# The principal directions are the eigenvectors of the covariance matrix, and its eigenvalues are s squared / (n - 1).
covariance = np.cov(Xs_centered, rowvar=False)
eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]
print("Eigenvalues of the covariance matrix equal s^2 / (n - 1):", np.allclose(eigenvalues, s ** 2 / (n - 1)))
print("c1 is an eigenvector of the covariance matrix:", np.allclose(covariance @ c1, eigenvalues[0] * c1))

# The variance of the projected data on each direction is that eigenvalue, and the two scores are uncorrelated.
print("Variance of PCA_1 and PCA_2:", X2D.var(axis=0, ddof=1).round(4), "| first two eigenvalues:", eigenvalues[:2].round(4))
print("Correlation between PCA_1 and PCA_2:", f"{np.corrcoef(X2D[:, 0], X2D[:, 1])[0, 1]:.1e}")
share = s ** 2 / (s ** 2).sum()
print("Share of variance of the first three directions:", share[:3].round(5), "| cumulative:", share[:3].cumsum().round(5))

# %% [markdown]
# **Task. Understand the working principle of PCA.**
#
# Line by line.
#
# 1. `Xs_centered` subtracts the column means. `Xs` is already standardised, so nothing changes here, but PCA needs centred data and the line makes the code safe for any input.
# 2. `np.linalg.svd` factorises the centred matrix as X = U S Vᵀ. The rows of `Vt` are the principal directions, 30 orthonormal vectors in feature space. They are the eigenvectors of the covariance matrix of the features, and the eigenvalues are s² / (n - 1). Both statements are checked above.
# 3. `c1` is the direction along which the projected data have the largest variance. `c2` has the largest variance among all directions at right angles to `c1`, and so on.
# 4. `W2` puts the first two directions side by side, and `Xs_centered.dot(W2)` gives each case two coordinates, its scores on those directions.
#
# The checks show what is gained. The two new features have variances of 13.3 and 5.7, where each standardised feature had a variance of 1, and they are uncorrelated. Together they hold 63.2% of the total variance of the 30 features (44.3% and 19.0%). A third direction adds 9.4%.
#
# PCA never looks at the diagnosis. It keeps directions of large variance, and large variance is not the same thing as class separation. Section F checks how well the components happen to separate the classes.

# %% [markdown]
# ### E. PCA with scikit-learn

# %%
from sklearn.decomposition import PCA

feature_names = list(X.columns)
pca = PCA(n_components=10)
Xs_pca = pca.fit_transform(Xs)

PCA_df = pd.DataFrame()
PCA_df['PCA_1'] = Xs_pca[:, 0]
PCA_df['PCA_2'] = Xs_pca[:, 1]

# %%
# The two implementations agree up to the sign of each direction, which is arbitrary.
for k in range(2):
    same = np.allclose(Xs_pca[:, k], X2D[:, k]) or np.allclose(Xs_pca[:, k], -X2D[:, k])
    print(f"Component {k + 1}: NumPy and scikit-learn scores agree up to sign: {same}")
print("Share of variance by component (scikit-learn):", pca.explained_variance_ratio_.round(5))
print("Same as from the singular values:", np.allclose(pca.explained_variance_ratio_, share[:10]))

# %% [markdown]
# The sheet asks to retain more components. The table and the figure show how much of the variance each choice keeps.

# %%
full_pca = PCA().fit(Xs)
cumulative = np.cumsum(full_pca.explained_variance_ratio_)
retained = pd.DataFrame({"components kept": [1, 2, 3, 5, 7, 10, 15, 20, 30]})
retained["share of variance kept"] = [cumulative[k - 1] for k in retained["components kept"]]
display(retained.round(5).T)

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(range(1, 31), full_pca.explained_variance_ratio_, color="#b8b8b8")
ax.plot(range(1, 31), cumulative, color="#191919", marker="o", markersize=3)
ax.axhline(0.95, color="#666666", ls="--", lw=1); ax.text(30.3, 0.95, "95%", va="center")
ax.set_xlabel("Principal component"); ax.set_ylabel("Share of variance (bars), running total (line)")
plt.show()

# %% [markdown]
# **Question. Could you try to retain more principal components?**
#
# `PCA(n_components=10)` already computes ten components, and the code of the sheet uses the first two of them. Two components keep 63.2% of the variance, three keep 72.6%, five keep 84.7%, seven keep 91.0% and ten keep 95.2%. Beyond fifteen components (98.6%) almost nothing is left. Ten components replace 30 features at a cost of 5% of the variance, which reflects the redundancy seen in the correlation matrix.
#
# More variance kept does not have to mean better classification. Whether a classifier needs 2, 3 or 10 components is an empirical question, and Lab 3 section 2.6 tests it.

# %% [markdown]
# ### F. The two classes on the PCA features

# %%
plt.figure(figsize=(6, 6))
plt.plot(PCA_df['PCA_1'][all_df['Diagnosis'] == 1], PCA_df['PCA_2'][all_df['Diagnosis'] == 1], 'ro', alpha=0.7, markeredgecolor='k')
plt.plot(PCA_df['PCA_1'][all_df['Diagnosis'] == 0], PCA_df['PCA_2'][all_df['Diagnosis'] == 0], 'bo', alpha=0.7, markeredgecolor='k')

plt.xlabel('PCA_1')
plt.ylabel('PCA_2')
plt.legend(['Malignant', 'Benign']);
plt.show()

# %% [markdown]
# The sheet asks for a view with three PCA features. A static 3D plot hides part of the cloud behind itself, so it is shown together with the three flat views of the same components.

# %%
PCA_df['PCA_3'] = Xs_pca[:, 2]
is_malignant = all_df['Diagnosis'].to_numpy() == 1

fig = plt.figure(figsize=(15, 4.4))
ax3d = fig.add_subplot(1, 4, 1, projection="3d")
for mask_, colour, label in ((is_malignant, "r", "Malignant"), (~is_malignant, "b", "Benign")):
    ax3d.scatter(PCA_df['PCA_1'][mask_], PCA_df['PCA_2'][mask_], PCA_df['PCA_3'][mask_], c=colour, s=8, alpha=0.6, label=label)
ax3d.set_xlabel('PCA_1'); ax3d.set_ylabel('PCA_2'); ax3d.set_zlabel('PCA_3'); ax3d.view_init(elev=20, azim=-60); ax3d.legend(loc="upper left", fontsize=8)
for position, (a, b) in enumerate((("PCA_1", "PCA_2"), ("PCA_1", "PCA_3"), ("PCA_2", "PCA_3")), start=2):
    ax = fig.add_subplot(1, 4, position)
    ax.scatter(PCA_df[a][is_malignant], PCA_df[b][is_malignant], c="r", s=8, alpha=0.6)
    ax.scatter(PCA_df[a][~is_malignant], PCA_df[b][~is_malignant], c="b", s=8, alpha=0.6)
    ax.set_xlabel(a); ax.set_ylabel(b)
plt.tight_layout()
plt.show()

# How well each component alone separates the classes, and what the first two are made of.
for k in range(3):
    auc = roc_auc_score(is_malignant, Xs_pca[:, k])
    print(f"PCA_{k + 1}: AUC alone {max(auc, 1 - auc):.3f}")
loadings = pd.DataFrame(pca.components_[:3].T, index=feature_names, columns=["PCA_1", "PCA_2", "PCA_3"])
print("\nLargest loadings on PCA_1:", ", ".join(f"{name} ({value:+.2f})" for name, value in loadings["PCA_1"].sort_values(key=np.abs, ascending=False).head(5).items()))
print("Largest loadings on PCA_2:", ", ".join(f"{name} ({value:+.2f})" for name, value in loadings["PCA_2"].sort_values(key=np.abs, ascending=False).head(5).items()))
print("Loadings on PCA_1 all have the same sign:", bool((loadings["PCA_1"] > 0).all() or (loadings["PCA_1"] < 0).all()))

# %% [markdown]
# **Question. Could you visualise using three PCA features?**
#
# Yes, as above. The two classes separate mainly along PCA_1. Malignant cases have high scores on it and benign cases low scores, with an overlap around zero. PCA_1 alone has an AUC of 0.970, as good as the best single original feature. All 30 loadings on PCA_1 have the same sign, so it is a weighted average of all standardised features, an overall index of how large and how irregular the nuclei are. Its largest weights are on concave points, concavity, compactness and perimeter.
#
# PCA_2 contrasts fractal dimension (positive loadings) with radius (negative loading). It spreads the cases out but separates the classes only weakly (AUC 0.62), and the same holds for PCA_3 (0.62). The three flat views show this. In the two panels with PCA_1 the classes sit side by side, and in the panel of PCA_2 against PCA_3 they lie on top of each other. The third component adds 9.4% of variance and little visible separation.
#
# The sign of a component is arbitrary. The NumPy version and the scikit-learn version agree up to sign, as checked in section E.

# %% [markdown]
# ## 3. Additional questions
#
# ### A. Feature selection with scikit-learn
#
# PCA builds new features as mixtures of all 30. Feature selection keeps some of the original ones, which stay readable. The scikit-learn guide groups the methods into three families, and one or two of each are tried here. Each method is asked for five features.
#
# - **Filter.** Score each feature on its own against the label and keep the best. Fast, and blind to redundancy between features.
# - **Wrapper.** Fit a model repeatedly on different subsets and keep the subset that works best.
# - **Embedded.** Let a model that selects as it fits do the work, such as a linear model with an L1 penalty or a forest.

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, SequentialFeatureSelector, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression

selectors = {
    "filter, ANOVA F": SelectKBest(f_classif, k=N_SELECTED),
    "filter, mutual information": SelectKBest(lambda a, b: mutual_info_classif(a, b, random_state=RANDOM_STATE), k=N_SELECTED),
    "wrapper, recursive elimination": RFE(LogisticRegression(max_iter=1000), n_features_to_select=N_SELECTED),
    "wrapper, forward selection": SequentialFeatureSelector(LogisticRegression(max_iter=1000), n_features_to_select=N_SELECTED, direction="forward", cv=5),
    "embedded, L1 logistic regression": SelectFromModel(LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.05), max_features=N_SELECTED, threshold=-np.inf),
    "embedded, random forest": SelectFromModel(RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE), max_features=N_SELECTED, threshold=-np.inf),
}
chosen = {}
for label, selector in selectors.items():
    selector.fit(Xs, y_all)
    chosen[label] = [name for name, keep in zip(feature_names, selector.get_support()) if keep]
    print(f"{label:<34} {', '.join(chosen[label])}")

votes = pd.Series([name for names in chosen.values() for name in names]).value_counts()
print("\nTimes each feature was chosen by the six methods")
print(votes.to_string())
print("\nFeatures chosen by every method:", sorted(set.intersection(*map(set, chosen.values()))) or "none")
print("Different features chosen in total:", votes.size)

# %%
# Redundancy inside each selection. Largest absolute correlation between two of the five chosen features.
for label, names in chosen.items():
    block = features[names].corr().abs().to_numpy()
    print(f"{label:<34} largest |r| between two chosen features {block[np.triu_indices(len(names), k=1)].max():.3f}")

# %% [markdown]
# **Task. Check how to perform feature selection using scikit-learn.**
#
# - **The six methods agree on a core and differ in the rest.** `radius_worst` and `concave points_worst` are chosen by five of the six methods, `concave points_mean` and `perimeter_worst` by four. Eleven different features appear in total, and no feature is chosen by all six.
# - **Filters pick duplicates.** The F test and mutual information score each feature alone, so they take the top of the ranking from section I. Their five features include `radius_worst` and `perimeter_worst`, which have r = 0.994, so the second adds almost nothing to the first. The random forest ends up with the same pair.
# - **Forward selection avoids duplicates.** At each step it adds the feature that improves cross-validated accuracy most, given the features already chosen. Its five features have a largest pairwise correlation of only 0.43 and come from five different measurements (perimeter, texture, smoothness, symmetry and concavity). It needs far more model fits than a filter.
# - **L1 logistic regression and recursive elimination** sit in between. Both add `texture_worst` and `radius_se` to the size and concave points features.
#
# Which set is best for classification is tested in Lab 3 section 2.6. One rule applies to all six methods, because all six use the labels. When a model is evaluated, the selection has to be run on the training rows only. Selecting on all rows and then cross-validating gives an optimistic score. The selection above uses all rows because it describes the data, and no accuracy is reported for it.

# %% [markdown]
# ### B. Choosing the number of retained dimensions
#
# The code of the sheet uses `X_train`, which does not exist yet at this point of the labs. Lab 3 creates it with a 70/30 split, so the same split is made here. The scaler and the PCA are then fitted on the training part only, which is what the name `X_train` in the sheet implies.

# %%
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y_all, test_size=0.3, random_state=LAB_SPLIT_SEED, stratify=y_all)
train_scaler = StandardScaler().fit(X_train_raw)
X_train, X_test = train_scaler.transform(X_train_raw), train_scaler.transform(X_test_raw)

pca = PCA()
pca.fit(X_train)
cumsum = np.cumsum(pca.explained_variance_ratio_)
d = np.argmax(cumsum >= 0.95) + 1
# d is the retained dimension to keep 95%
# of the variance of the training set.
print("d =", d, "| share kept by d components:", round(float(cumsum[d - 1]), 4), "| by d - 1 components:", round(float(cumsum[d - 2]), 4))

# %%
pca = PCA(n_components=0.95)
X_reduced = pca.fit_transform(X_train)
print("PCA(n_components=0.95) keeps", pca.n_components_, "components, shape", X_reduced.shape)
print("The test rows are projected with the directions learned from the training rows:", pca.transform(X_test).shape)

levels = pd.DataFrame({"share of variance to keep": [0.80, 0.90, 0.95, 0.99]})
levels["components, training rows"] = [int(np.argmax(cumsum >= level) + 1) for level in levels["share of variance to keep"]]
levels["components, all rows"] = [int(np.argmax(cumulative >= level) + 1) for level in levels["share of variance to keep"]]
display(levels)

# %% [markdown]
# **Question. How do we choose the right number of retained dimensions using PCA?**
#
# Both versions of the code give d = 10 on the training rows of the Lab 3 split. Ten components keep 95.4% of the variance and nine keep 94.3%, so ten is the smallest number that reaches 95%. `PCA(n_components=0.95)` finds the same number in one line. The answer is the same whether the PCA is fitted on the 398 training rows or on all 569 rows, for every level tried (5, 7, 10 and 17 components for 80, 90, 95 and 99%).
#
# The 95% rule is a convention. Three other ways to choose d:
#
# - look for the bend in the scree plot of section 2E, which comes after the second or third component here,
# - treat d as a setting of the model and choose it by cross-validation on the training rows, which ties the choice to the task,
# - for a plot, d is 2 or 3 by necessity.
#
# For a classifier I would use cross-validation, because variance kept and classification accuracy are different things.

# %% [markdown]
# ## 4. Answers to the questions of the sheet
#
# | Question or task in the sheet | Short answer | Section |
# |---|---|---|
# | Meaning of each feature | Ten measurements of the cell nuclei in an image, each summarised by its mean, its standard error and the mean of its three largest values | 1A |
# | Value range of each feature | Standard deviations from 0.0026 to 569, a ratio of about 215,000 | 1D |
# | Is benign/malignant balanced, and why check | 357 benign (62.7%) and 212 malignant (37.3%). The check sets the accuracy baseline, calls for stratified splits and warns against accuracy as the only metric | 1E |
# | How can we handle outliers | First find out what they are. 78% of the high values belong to malignant cases, so the rows are kept. Log transform, clipping, scaling by median and interquartile range or a tree model deal with the tails | 1G |
# | Ranges side by side, observations and problems | The area columns dwarf all others. Distance-based methods, PCA, penalised linear models and gradient training are distorted by this | 1H |
# | Useful features | Size, concavity and concave points. Eleven features have an AUC above 0.9 alone, the best being `perimeter_worst` (0.976) | 1I |
# | Definition and range of Pearson correlation | Covariance over the product of the standard deviations, between -1 and +1, linear association only | 1J |
# | Observations from the correlation table | Radius, perimeter and area are near-duplicates (r up to 0.998). 21 of 435 pairs have r above 0.9 | 1J |
# | Observations from the scatter plots | Classes separate along size and concavity, overlap in a band, and malignant cases are more spread out | 1K |
# | `dropna`, `drop`, `fillna`, `SimpleImputer` | Shown on a copy with gaps. Dropping rows loses 13% of the cases, and a median fill is off by two thirds of a standard deviation | 2A |
# | Ordinal and one-hot encoding | Ordinal codes imply an order, one-hot columns do not | 2B |
# | Why normalise | 99.2% of raw Euclidean distance comes from two area columns, 7.1% after standardisation | 2C |
# | Working principle of PCA | Eigenvectors of the covariance matrix, obtained by SVD. Scores are uncorrelated with decreasing variance | 2D |
# | Retain more components | 2 keep 63.2%, 3 keep 72.6%, 10 keep 95.2% | 2E |
# | Three PCA features | Shown. The third component adds little separation (AUC 0.62 alone, against 0.97 for the first) | 2F |
# | Feature selection with scikit-learn | Six methods compared. Filters pick duplicates, forward selection does not | 3A |
# | Number of retained dimensions | d = 10 for 95% of the variance, by both versions of the code | 3B |
