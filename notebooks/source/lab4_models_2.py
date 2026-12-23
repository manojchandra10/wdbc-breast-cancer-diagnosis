# %% [markdown]
# # Lab 4. Machine learning models (2)
#
# COMP4139 Machine Learning. Breast cancer diagnosis data (WDBC).
#
# This notebook continues from Lab 3 with three non-linear models, a decision tree, a random forest and a multi-layer perceptron. It runs every block of the sheet, does the open tasks ("observe", "play with the parameters") and answers each question next to the output that supports the answer. Sections 1 to 3 follow parts 2.1 to 2.3 of the sheet, section 4 covers the additional questions and section 5 lists all answers.
#
# As in Lab 3, the accuracies come from one test set of 171 cases, where one case is worth 0.006 of accuracy.

# %% [markdown]
# ## 0. Setup
#
# The first cell repeats the steps of Labs 2 and 3 that this lab needs, the standardised features `Xs`, the labels `y` and the 70/30 split with `random_state=1`.

# %%
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sklearn
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_RAW = PROJECT_ROOT / "data" / "raw"

RANDOM_STATE = 42            # seed for the tree and the forest, which the sheet leaves unseeded
CV_FOLDS = 5                 # folds used inside the training rows
N_PERMUTATIONS = 30          # repeats for permutation importance

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 80, "axes.spines.top": False, "axes.spines.right": False})

all_df = pd.read_csv(DATA_RAW / "WDBC.csv", index_col=False)
all_df.drop('ID', axis=1, inplace=True)
X = all_df.drop('Diagnosis', axis=1)
Xs = StandardScaler().fit_transform(X)
all_df['Diagnosis'] = LabelEncoder().fit_transform(all_df['Diagnosis'])
y = all_df['Diagnosis']

Xs_train, Xs_test, y_train, y_test = train_test_split(Xs, y, test_size=0.3, random_state=1, stratify=y)
X_train, X_test, _, _ = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)      # the same rows in original units
inner_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
print("scikit-learn", sklearn.__version__, "| training rows", len(y_train), "| test rows", len(y_test), "| malignant in test", int(y_test.sum()))

# %% [markdown]
# ## 1. Predictive model using decision trees (sheet part 2.1)
#
# ### A. Train a tree with `max_depth=2`
#
# The call of the sheet has no seed. A seed is added so that the tree is the same on every run.

# %%
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree

tree_clf = DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE)
tree_clf.fit(Xs_train, y_train)
print("Depth of the fitted tree:", tree_clf.get_depth(), "| leaves:", tree_clf.get_n_leaves(), "| nodes in total:", tree_clf.tree_.node_count)

# %% [markdown]
# **Question. What does the parameter max_depth mean?**
#
# `max_depth` is the largest number of questions on any path from the root of the tree to a leaf. With `max_depth=2` the tree asks at most two yes/no questions about a case, so it can have at most 2² = 4 leaves. The fitted tree uses all of them (4 leaves, 7 nodes).
#
# The parameter limits how finely the tree can cut up the feature space. A depth of 1 gives a single threshold on one feature. No limit lets the tree grow until every leaf is pure. It is the main control on the complexity of a tree, and section E varies it.

# %% [markdown]
# ### B. Predicted probabilities

# %%
probabilities = tree_clf.predict_proba(Xs_test)
print("Shape:", probabilities.shape, "| classes in column order:", tree_clf.classes_, "| every row sums to 1:", np.allclose(probabilities.sum(axis=1), 1))
print(probabilities[:6].round(4))

# %%
# Each test case falls into one leaf and receives the class shares of the training rows in that leaf.
leaf_of_training_row = tree_clf.apply(Xs_train)
leaves = pd.DataFrame({"leaf": leaf_of_training_row, "malignant": y_train.to_numpy()}).groupby("leaf")["malignant"].agg(training_rows="size", malignant="sum")
leaves["benign"] = leaves["training_rows"] - leaves["malignant"]
leaves["share benign"] = leaves["benign"] / leaves["training_rows"]
leaves["share malignant"] = leaves["malignant"] / leaves["training_rows"]
leaves["test rows in this leaf"] = pd.Series(tree_clf.apply(Xs_test)).value_counts()
display(leaves.round(4))
distinct = np.unique(probabilities.round(6), axis=0)
print("Distinct rows in the output of predict_proba:", len(distinct))
print(distinct.round(4))

# %% [markdown]
# **Question. Why do we have two columns in the output array?**
#
# There is one column per class, in the order of `tree_clf.classes_`. The first column is the probability of class 0 (benign) and the second the probability of class 1 (malignant). Each row sums to 1, so for two classes the second column carries all the information. With K classes there would be K columns.
#
# For a tree the probability is the share of each class among the training rows in the leaf that the case falls into. The depth-2 tree has four leaves, so `predict_proba` can return only four different rows. The largest leaf holds 251 training rows, 242 benign and 9 malignant, which gives [0.9641, 0.0359]. Another leaf holds 121 rows, all malignant, which gives [0, 1]. `predict` returns the class with the larger probability.
#
# A probability of exactly 0 or 1 only says that the leaf was pure in the training rows. That is weak evidence for a small leaf, such as the one with 2 training rows here.

# %% [markdown]
# ### C. Accuracy, compared with the models of Lab 3

# %%
classifier_score = tree_clf.score(Xs_test, y_test)
print('The classifier accuracy score of Decision Tree is {:03.2f}'.format(classifier_score))
print('With four decimals: {:.4f}'.format(classifier_score))

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

def scores_on_test(model, test_x=Xs_test):
    """Accuracy and the two kinds of error on the test rows, with malignant as the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_test, model.predict(test_x), labels=[0, 1]).ravel()
    return {"test accuracy": (tp + tn) / len(y_test), "malignant missed": int(fn), "benign flagged": int(fp)}

lab3_models = {"Logistic regression": LogisticRegression(), "Gaussian naive Bayes": GaussianNB(),
               "3-nearest neighbours": KNeighborsClassifier(n_neighbors=3), "SVM (RBF, C = 1)": SVC(C=1.0, kernel='rbf', gamma='auto')}
comparison = {name: scores_on_test(model.fit(Xs_train, y_train)) for name, model in lab3_models.items()}
comparison["Decision tree, depth 2"] = scores_on_test(tree_clf)
comparison = pd.DataFrame(comparison).T
comparison["cross-validated accuracy (training rows)"] = [cross_val_score(model, Xs_train, y_train, cv=inner_cv).mean()
                                                          for model in list(lab3_models.values()) + [tree_clf]]
display(comparison.round(4))

# %% [markdown]
# **Task. Compare the accuracy to the previously trained linear models.**
#
# The depth-2 tree scores 0.918 on the test rows. It makes 14 errors, 11 of them malignant cases missed. That is below all four models of Lab 3 (logistic regression 0.959, k-nearest neighbours and SVM 0.953, naive Bayes 0.930). Cross-validation inside the training rows gives the same order, 0.930 for the tree against 0.937 to 0.990 for the others.
#
# Two remarks. First, of the four earlier models only logistic regression is linear in the features. The RBF support vector machine and k-nearest neighbours draw curved boundaries, and Gaussian naive Bayes with a variance per class gives a quadratic one. Second, the weakness of the shallow tree has a clear cause. Its three questions are thresholds on three single features. In Lab 2 the classes were separated by a slanted boundary that involves many features at once. A linear model fits such a boundary directly, and a tree can only approximate it with steps.

# %% [markdown]
# ### D. The trained tree, gini, samples and value

# %%
fig, ax = plt.subplots(figsize=(11, 5))
tree.plot_tree(tree_clf, feature_names=list(X.columns), class_names=["benign", "malignant"], filled=True, ax=ax, fontsize=9)
plt.show()

# %%
# The numbers in the root box, recomputed by hand.
n_benign, n_malignant = int((y_train == 0).sum()), int((y_train == 1).sum())
n = n_benign + n_malignant
gini_root = 1 - (n_benign / n) ** 2 - (n_malignant / n) ** 2
print(f"Root: samples = {n}, benign = {n_benign}, malignant = {n_malignant}")
print(f"Gini by hand 1 - ({n_benign}/{n})^2 - ({n_malignant}/{n})^2 = {gini_root:.4f} | stored in the tree: {tree_clf.tree_.impurity[0]:.4f}")

# The first split, and how much it lowers the impurity.
t = tree_clf.tree_
feature, threshold, left, right = X.columns[t.feature[0]], t.threshold[0], t.children_left[0], t.children_right[0]
weighted_children = (t.n_node_samples[left] * t.impurity[left] + t.n_node_samples[right] * t.impurity[right]) / n
print(f"First split: {feature} <= {threshold:.3f} (in standardised units). {t.n_node_samples[left]} rows go left and {t.n_node_samples[right]} go right.")
print(f"Gini of the children: {t.impurity[left]:.4f} (left) and {t.impurity[right]:.4f} (right). Weighted average {weighted_children:.4f}, a drop of {gini_root - weighted_children:.4f}.")
print("Shape of tree_.value:", t.value.shape, "| value stored for the root:", t.value[0].round(4), "(class shares in this scikit-learn version)")

# Would another feature have done as well at the root? Best single threshold for every feature.
def best_split_impurity(column):
    order = np.argsort(column)
    labels = y_train.to_numpy()[order]
    left_malignant = np.cumsum(labels)[:-1]
    left_n = np.arange(1, n)
    right_malignant, right_n = n_malignant - left_malignant, n - left_n
    gini_left = 1 - (left_malignant / left_n) ** 2 - (1 - left_malignant / left_n) ** 2
    gini_right = 1 - (right_malignant / right_n) ** 2 - (1 - right_malignant / right_n) ** 2
    valid = np.diff(column[order]) > 0
    return ((left_n * gini_left + right_n * gini_right) / n)[valid].min()

root_candidates = pd.Series({name: best_split_impurity(Xs_train[:, j]) for j, name in enumerate(X.columns)}).sort_values()
print("\nWeighted Gini after the best split on each feature, five lowest:")
print(root_candidates.head(5).round(4).to_string())

# %% [markdown]
# **Question. Check the values of gini, samples and value. Do you understand their meanings? What is Gini impurity?**
#
# Each box of the plot describes one node.
#
# - **The first line** of a split node is the question asked there. Rows for which it is true go to the left child. The root asks whether `perimeter_worst` is at most 0.262, in standardised units, which is 116.05 in the original units (section 4A).
# - **samples** is the number of training rows that reach the node, 398 at the root.
# - **value** is the class mix of those rows, benign first. This version of scikit-learn shows shares, [0.628, 0.372] at the root, which stands for 250 benign and 148 malignant rows. Older versions print the counts.
# - **class** is the majority class of the node, the prediction the tree would make there.
# - **gini** is the Gini impurity of the node.
#
# **Gini impurity** is 1 - Σ pₖ², where pₖ is the share of class k in the node. It is the probability that two rows drawn at random from the node, with replacement, belong to different classes. It is 0 for a pure node and has its maximum of 0.5 for two classes in equal shares. At the root, 1 - 0.628² - 0.372² = 0.467, the value stored in the tree.
#
# The tree is grown greedily. At each node it tries every feature and every threshold and keeps the split with the lowest weighted impurity of the two children. The first split sends 275 rows to the left (gini 0.177) and 123 to the right (gini 0.032). The weighted average is 0.132, a drop of 0.335 from 0.467.
#
# The last table of the cell shows that the choice of `perimeter_worst` was a close one. The best split on `concave points_worst` reaches 0.134 and the best on `area_worst` 0.139. With correlated features a small change in the training rows can change which feature is picked first. This is one reason why single trees are unstable and why forests average many of them.

# %% [markdown]
# ### E. Changing `max_depth`

# %%
rows = []
for depth in [1, 2, 3, 4, 5, 6, 7, 8, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE).fit(Xs_train, y_train)
    rows.append({"max_depth": "None" if depth is None else depth, "depth reached": model.get_depth(), "leaves": model.get_n_leaves(),
                 "training accuracy": model.score(Xs_train, y_train),
                 "cross-validated accuracy (training rows)": cross_val_score(model, Xs_train, y_train, cv=inner_cv).mean(),
                 "test accuracy": model.score(Xs_test, y_test)})
by_depth = pd.DataFrame(rows).set_index("max_depth")
display(by_depth.round(4))

fig, ax = plt.subplots(figsize=(8, 3.6))
positions = range(len(by_depth))
for column, style in zip(["training accuracy", "cross-validated accuracy (training rows)", "test accuracy"], ("--", "-", ":")):
    ax.plot(positions, by_depth[column], style, marker="o", markersize=4, label=column)
ax.set_xticks(list(positions)); ax.set_xticklabels(by_depth.index); ax.set_xlabel("max_depth"); ax.set_ylabel("Accuracy"); ax.legend(frameon=False)
plt.show()

fig, ax = plt.subplots(figsize=(16, 7))
tree.plot_tree(DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE).fit(Xs_train, y_train), feature_names=list(X.columns),
               class_names=["benign", "malignant"], filled=True, ax=ax, fontsize=7, impurity=False)
ax.set_title("The same tree grown to depth 4", loc="left")
plt.show()

# %% [markdown]
# **Task. Observe what happens if the max_depth of the tree changes.**
#
# - Training accuracy rises with every level, from 0.927 at depth 1 to 1.000 at depth 7, where every leaf is pure. Without a limit the tree stops there by itself, with 14 leaves.
# - Cross-validated accuracy rises from 0.887 at depth 1 to 0.942 at depth 4 and then stays between 0.937 and 0.940. Test accuracy follows the same course and is 0.936 from depth 4 on.
# - The gap between training accuracy and cross-validated accuracy grows from 3 points at depth 2 to 6 points for the full tree. That gap is the overfitting. The deeper levels fit individual training rows, which adds nothing for new cases, although here it costs little.
# - The depth of 2 in the sheet is too shallow by this measure. Depth 4 is the best value in cross-validation, about 1 point above depth 2 and 3 test cases better.
# - Even the best tree stays below logistic regression, which reaches 0.990 in the same cross-validation.

# %% [markdown]
# ## 2. Predictive model using random forests (sheet part 2.2)
#
# ### A. Train and test
#
# A seed is added to the call of the sheet for the same reason as for the tree.

# %%
from sklearn.ensemble import RandomForestClassifier

rnd_clf = RandomForestClassifier(n_estimators=500, max_leaf_nodes=10, n_jobs=-1, random_state=RANDOM_STATE)
rnd_clf.fit(Xs_train, y_train)

y_pred_rf = rnd_clf.predict(Xs_test)

classifier_score = rnd_clf.score(Xs_test, y_test)
print('The classifier accuracy score of Random Forest is {:03.2f}'.format(classifier_score))
print('With four decimals: {:.4f}'.format(classifier_score), scores_on_test(rnd_clf))

# %%
# Without a seed the forest changes from run to run. Twenty seeds show by how much.
seed_scores = [RandomForestClassifier(n_estimators=500, max_leaf_nodes=10, n_jobs=-1, random_state=seed).fit(Xs_train, y_train).score(Xs_test, y_test)
               for seed in range(20)]
print("Test accuracy over 20 seeds: lowest", round(min(seed_scores), 4), "| highest", round(max(seed_scores), 4),
      "| distinct values", sorted({round(s, 4) for s in seed_scores}))

# %% [markdown]
# ### B. The model parameters
#
# A forest averages many trees. Each tree is grown on a bootstrap sample of the training rows and considers only a random subset of the features at each split. Three parameters control this, and each is varied in turn with the others at the values of the sheet. The out-of-bag accuracy is the accuracy of each training row when predicted only by the trees that did not see it. It is a validation score that costs nothing extra and leaves the test rows alone.

# %%
def forest_row(label, value, **settings):
    options = {"n_estimators": 500, "max_leaf_nodes": 10, "n_jobs": -1, "random_state": RANDOM_STATE, "oob_score": True}
    options.update(settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                      # with very few trees some rows are never out of bag
        model = RandomForestClassifier(**options).fit(Xs_train, y_train)
    return {"parameter": label, "value": str(value), "training accuracy": model.score(Xs_train, y_train),
            "out-of-bag accuracy": model.oob_score_, "test accuracy": model.score(Xs_test, y_test)}

rows = [forest_row("n_estimators", v, n_estimators=v) for v in (5, 20, 100, 500, 1000)]
rows += [forest_row("max_leaf_nodes", v, max_leaf_nodes=v) for v in (2, 4, 10, 30, None)]
rows += [forest_row("max_features", v, max_features=v) for v in (1, "sqrt", 10, 30)]
forest_table = pd.DataFrame(rows).set_index(["parameter", "value"])
display(forest_table.round(4))
print("max_features='sqrt' means", int(np.sqrt(Xs_train.shape[1])), "of the 30 features are tried at each split. With 30 every tree sees all features (bagged trees).")

# %% [markdown]
# **Task. Understand and play with the model parameters.**
#
# The forest of the sheet scores 0.936 on the test rows (9 malignant missed, 2 benign flagged). That is 3 cases better than the depth-2 tree and equal to the unrestricted single tree. Its out-of-bag accuracy is 0.962, against a cross-validated accuracy of 0.937 for the single tree. The two figures are computed in different ways. Both are out-of-sample estimates on the training rows, and they suggest that the forest is the better model even though the two tie on this test split. Twenty different seeds give 0.936 or 0.942, so the forest is stable to within one test case.
#
# - **`n_estimators`, the number of trees.** More trees do not hurt and only cost time. The out-of-bag accuracy climbs from 0.945 with 20 trees to 0.962 with 500 and 0.965 with 1,000, so it has levelled off after a few hundred. With 5 trees the out-of-bag figure (0.902) rests on very few trees per row and is not reliable.
# - **`max_leaf_nodes`, the size of each tree.** With 2 leaves every tree is a single threshold and the forest underfits (0.930 out of bag). From 10 leaves on the out-of-bag accuracy is 0.962 to 0.970. Unlike a single tree, a forest of fully grown trees does not suffer, because the averaging takes over the role of pruning.
# - **`max_features`, the number of features tried at each split.** A small number makes the trees differ more from each other. Here every value from 1 to 30 gives an out-of-bag accuracy between 0.957 and 0.972.
# - **`n_jobs=-1`** uses all processor cores and does not change the result.
#
# Leaving the 2-leaf forest aside, test accuracy over all settings lies between 0.930 and 0.942, a spread of two test cases. The random forest hardly reacts to its settings on these data, and no setting brings it level with logistic regression.

# %% [markdown]
# ### C. Feature importance by mean decrease in impurity

# %%
importances = rnd_clf.feature_importances_
std = np.std([tree.feature_importances_ for tree in rnd_clf.estimators_], axis=0)
feature_names = all_df.columns[1:]

forest_importances = pd.Series(importances, index=feature_names)

fig, ax = plt.subplots(figsize=(11, 4.5))
forest_importances.plot.bar(yerr=std, ax=ax)
ax.set_title("Feature importance using MDI")
ax.set_ylabel("Mean decrease in impurity")
fig.tight_layout()
plt.show()

# %%
ranking = pd.DataFrame({"MDI": forest_importances, "sd across trees": std}).sort_values("MDI", ascending=False)
ranking["trees that never use it"] = [int(sum(t.feature_importances_[list(feature_names).index(name)] == 0 for t in rnd_clf.estimators_)) for name in ranking.index]
display(ranking.head(10).round(4))
print("Sum of all importances:", round(float(importances.sum()), 4))
print("Share of the importance held by the ten strongest features:", round(float(ranking['MDI'].head(10).sum()), 3))
print("Features whose error bar (one sd) reaches below zero:", int((ranking['MDI'] - ranking['sd across trees'] < 0).sum()), "of 30")

# %% [markdown]
# ### D. Another way to rank the features, permutation importance
#
# The sheet notes that there is more than one method and links to the scikit-learn example that compares two of them. Permutation importance shuffles one feature in held-out rows and measures how much the accuracy falls. It is computed here on the test rows.

# %%
from sklearn.inspection import permutation_importance

permutation = permutation_importance(rnd_clf, Xs_test, y_test, n_repeats=N_PERMUTATIONS, random_state=RANDOM_STATE, n_jobs=-1)
ranking["permutation importance"] = pd.Series(permutation.importances_mean, index=feature_names)
ranking["permutation sd"] = pd.Series(permutation.importances_std, index=feature_names)
ranking["rank by MDI"] = ranking["MDI"].rank(ascending=False).astype(int)
ranking["rank by permutation"] = ranking["permutation importance"].rank(ascending=False, method="first").astype(int)
display(ranking[["MDI", "rank by MDI", "permutation importance", "permutation sd", "rank by permutation"]].head(10).round(4))
print("Largest fall in accuracy from shuffling one feature:", round(float(ranking['permutation importance'].max()), 4),
      f"({ranking['permutation importance'].idxmax()}), that is {ranking['permutation importance'].max() * len(y_test):.1f} test cases")
print("Features with a permutation importance of zero or below:", int((ranking["permutation importance"] <= 0).sum()), "of 30")
print("Rank correlation between the two rankings (Spearman):", round(float(ranking["MDI"].corr(ranking["permutation importance"], method="spearman")), 3))

# %%
# Correlated features share their importance. Group the features by what they measure and shuffle a whole group at once.
groups = {
    "size (radius, perimeter, area)": [c for c in feature_names if c.split("_")[0] in ("radius", "perimeter", "area")],
    "concavity and concave points": [c for c in feature_names if c.split("_")[0] in ("concavity", "concave points")],
    "texture": [c for c in feature_names if c.split("_")[0] == "texture"],
    "compactness": [c for c in feature_names if c.split("_")[0] == "compactness"],
    "smoothness, symmetry, fractal dimension": [c for c in feature_names if c.split("_")[0] in ("smoothness", "symmetry", "fractual dimension")],
}
rng = np.random.default_rng(RANDOM_STATE)
baseline = rnd_clf.score(Xs_test, y_test)
rows = []
for label, columns in groups.items():
    positions = [list(feature_names).index(c) for c in columns]
    drops = []
    for _ in range(N_PERMUTATIONS):
        shuffled = Xs_test.copy()
        shuffled[:, positions] = shuffled[rng.permutation(len(shuffled))][:, positions]       # the same shuffle for the whole group
        drops.append(baseline - rnd_clf.score(shuffled, y_test))
    rows.append({"group": label, "features": len(columns), "sum of MDI": forest_importances[columns].sum(),
                 "sum of single permutation importances": ranking.loc[columns, "permutation importance"].sum(),
                 "fall in accuracy when the group is shuffled together": np.mean(drops)})
display(pd.DataFrame(rows).set_index("group").round(4))

# %% [markdown]
# **Task. Feature importance calculated by random forests, and other methods to rank the features.**
#
# **Mean decrease in impurity, the code of the sheet.** Every split lowers the impurity. MDI credits that drop to the feature used, weighted by the number of rows at the node and averaged over the 500 trees. The importances sum to 1. `perimeter_worst` (0.137), `area_worst` (0.134), `concave points_worst` (0.128), `concave points_mean` (0.106) and `radius_worst` (0.083) lead, and the ten strongest features hold 82% of the total. These are the features that separated the classes best one at a time in Lab 2.
#
# **The error bars.** The bar of every one of the 30 features reaches below zero. The standard deviation across trees is about twice the mean, because the distribution over trees is far from symmetric. `perimeter_worst` is not used at all by 231 of the 500 trees and gets a large importance in the others. The bars show how unevenly a feature is used across trees. They should not be read as confidence intervals.
#
# **Permutation importance.** Shuffling any single feature in the test rows barely changes the accuracy. The largest fall is 0.002, a third of one test case, and 28 of the 30 features show no fall at all. The two rankings do not agree (rank correlation -0.17).
#
# **The reason for the disagreement.** The forest holds many copies of the same information. When `perimeter_worst` is shuffled, `radius_worst` and `area_worst` still tell the trees how large the nuclei are. The last table shuffles whole groups. Shuffling the nine size features together costs 22 points of accuracy, and shuffling the six concavity and concave points features costs 7 points. Texture, compactness and the remaining nine features cost nothing that this test set can measure.
#
# The two methods answer different questions. MDI says which features the forest used. It is computed on the training rows and splits the credit between duplicates. Permutation importance says what the fitted model loses without a feature on held-out rows, and it is close to zero for any feature that has a stand-in. Neither one shows that a feature is unimportant for the diagnosis. With correlated features the honest unit of importance is the group.

# %% [markdown]
# ## 3. Predictive model using a multi-layer perceptron (sheet part 2.3)

# %%
from sklearn.neural_network import MLPClassifier

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    mlp_clf = MLPClassifier(random_state=1, max_iter=300).fit(Xs_train, y_train)
for warning in caught:
    print(f"{warning.category.__name__}: {warning.message}")
print(mlp_clf.predict_proba(Xs_test)[:5].round(4))

classifier_score = mlp_clf.score(Xs_test, y_test)
print('The classifier accuracy score of MLP is {:03.2f}'.format(classifier_score))
print('With four decimals: {:.4f}'.format(classifier_score), scores_on_test(mlp_clf))

# %% [markdown]
# ### A. The parameters of `MLPClassifier`
#
# The call of the sheet sets two parameters and leaves the rest at their defaults. The next cell reads the defaults and the fitted network back from the object.

# %%
weights = sum(w.size for w in mlp_clf.coefs_) + sum(b.size for b in mlp_clf.intercepts_)
facts = {
    "hidden_layer_sizes": mlp_clf.hidden_layer_sizes, "activation of the hidden units": mlp_clf.activation, "activation of the output unit": mlp_clf.out_activation_,
    "solver": mlp_clf.solver, "alpha (L2 penalty)": mlp_clf.alpha, "learning_rate_init": mlp_clf.learning_rate_init,
    "batch_size": f"{mlp_clf.batch_size} = min(200, training rows) = {min(200, len(y_train))}", "max_iter (limit on epochs)": mlp_clf.max_iter,
    "epochs run (n_iter_)": mlp_clf.n_iter_, "tol and n_iter_no_change": f"{mlp_clf.tol}, {mlp_clf.n_iter_no_change}", "early_stopping": mlp_clf.early_stopping,
    "layers including input and output (n_layers_)": mlp_clf.n_layers_, "weights and biases": f"{weights} = 30 x 100 + 100 + 100 x 1 + 1",
    "final training loss": round(float(mlp_clf.loss_), 5), "training accuracy": round(mlp_clf.score(Xs_train, y_train), 4),
}
display(pd.Series(facts, name="value").to_frame())

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(range(1, len(mlp_clf.loss_curve_) + 1), mlp_clf.loss_curve_)
ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss (log scale)")
plt.show()

# %% [markdown]
# **Task. Check the meaning of the parameters of MLP.**
#
# | Parameter | Value in the call of the sheet | Meaning |
# |---|---|---|
# | `hidden_layer_sizes` | (100,), the default | One hidden layer of 100 units. More entries in the tuple give more layers |
# | `activation` | relu, the default | Function applied in every hidden unit, max(0, z) |
# | output activation | logistic | Set automatically for two classes, so that the output is a probability |
# | `solver` | adam, the default | Optimiser. Stochastic gradient descent with adaptive step sizes |
# | `alpha` | 0.0001, the default | Strength of the L2 penalty on the weights |
# | `learning_rate_init` | 0.001, the default | Initial step size |
# | `batch_size` | auto, here 200 | Rows used for one gradient step |
# | `max_iter` | 300, set by the sheet | Largest number of passes through the training rows (epochs) |
# | `tol`, `n_iter_no_change` | 0.0001 and 10 | Training stops when the loss has not improved by `tol` for 10 epochs in a row |
# | `early_stopping` | False, the default | If True, part of the training rows is held back and training stops when the score on that part stops improving |
# | `random_state` | 1, set by the sheet | Seed for the initial weights and for the order of the rows |
#
# The fitted network has 30 inputs, 100 hidden units and 1 output, which makes 3,201 weights and biases for 398 training rows. It stopped after 206 epochs, below the limit of 300, because the training loss had stopped improving, so no convergence warning appears. It reaches 0.9975 on the training rows and 0.959 on the test rows (6 malignant missed, 1 benign flagged), the same test result as logistic regression in Lab 3.

# %% [markdown]
# ### B. Other settings of the network

# %%
def mlp_row(label, **settings):
    options = {"random_state": 1, "max_iter": 300}
    options.update(settings)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = MLPClassifier(**options).fit(Xs_train, y_train)
        cv = cross_val_score(MLPClassifier(**options), Xs_train, y_train, cv=inner_cv).mean()
    return {"setting": label, "epochs run": model.n_iter_, "stopped at the limit": any("Maximum iterations" in str(w.message) for w in caught),
            "training accuracy": model.score(Xs_train, y_train), "cross-validated accuracy (training rows)": cv, "test accuracy": model.score(Xs_test, y_test)}

rows = [mlp_row("sheet: one hidden layer of 100")]
rows += [mlp_row(f"hidden_layer_sizes={size}", hidden_layer_sizes=size) for size in ((2,), (10,), (100, 50), (200, 200))]
rows += [mlp_row(f"alpha={alpha}", alpha=alpha) for alpha in (0.01, 1.0, 10.0)]
rows += [mlp_row("max_iter=50", max_iter=50), mlp_row("max_iter=2000", max_iter=2000), mlp_row("solver='lbfgs'", solver="lbfgs", max_iter=2000),
         mlp_row("activation='tanh'", activation="tanh")]
mlp_table = pd.DataFrame(rows).set_index("setting")
display(mlp_table.round(4))

# %% [markdown]
# None of the twelve settings changes the picture. Cross-validated accuracy lies between 0.980 and 0.987 for all but one of them, and test accuracy between 0.947 and 0.965, a spread of 3 test cases.
#
# - **Size.** Two hidden units are too few (0.962 in cross-validation). Ten units do as well as 100, and two layers of 200 units do no better than one layer of 100.
# - **Penalty.** Values of `alpha` from 0.0001 to 1 give the same cross-validated accuracy (0.985). At 10 the network is held back a little (0.980).
# - **Epochs.** Fifty epochs already give the same cross-validated accuracy, although the optimiser reports that it has not converged. A limit of 2,000 changes nothing, because training stops by itself after 206.
# - **Solver.** `lbfgs`, a full-batch method suited to small data sets, reaches a training accuracy of 1.000 in 13 iterations and the highest test accuracy of the table (0.965), one case above the setting of the sheet.

# %% [markdown]
# ## 4. Additional questions
#
# ### A. Original feature values in place of normalised ones

# %%
rows = []
models = {
    "Decision tree, depth 2": lambda: DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
    "Decision tree, no depth limit": lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random forest": lambda: RandomForestClassifier(n_estimators=500, max_leaf_nodes=10, n_jobs=-1, random_state=RANDOM_STATE),
    "MLP": lambda: MLPClassifier(random_state=1, max_iter=300),
}
fitted = {}
for name, make in models.items():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw_model, scaled_model = make().fit(X_train.to_numpy(), y_train), make().fit(Xs_train, y_train)
    fitted[name] = (raw_model, scaled_model)
    raw_prediction, scaled_prediction = raw_model.predict(X_test.to_numpy()), scaled_model.predict(Xs_test)
    rows.append({"model": name, "accuracy, original units": np.mean(raw_prediction == y_test), "accuracy, normalised": np.mean(scaled_prediction == y_test),
                 "test predictions that differ": int((raw_prediction != scaled_prediction).sum()),
                 "warnings on original units": "; ".join(sorted({w.category.__name__ for w in caught})) or "none"})
display(pd.DataFrame(rows).set_index("model").round(4))

# The depth-2 tree in detail. Same features, same rows on each side, thresholds expressed in different units.
raw_tree, scaled_tree = fitted["Decision tree, depth 2"]
print("Features used at the three split nodes, original units:", [X.columns[i] for i in raw_tree.tree_.feature if i >= 0])
print("Features used at the three split nodes, normalised:    ", [X.columns[i] for i in scaled_tree.tree_.feature if i >= 0])
print("Rows per node identical:", np.array_equal(raw_tree.tree_.n_node_samples, scaled_tree.tree_.n_node_samples))
print("Root threshold:", round(float(raw_tree.tree_.threshold[0]), 3), "in original units and", round(float(scaled_tree.tree_.threshold[0]), 3), "in standard deviations from the mean")

# The MLP on original units over several seeds.
raw_runs = []
for seed in range(10):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MLPClassifier(random_state=seed, max_iter=300).fit(X_train.to_numpy(), y_train)
        scaled = MLPClassifier(random_state=seed, max_iter=300).fit(Xs_train, y_train)
    raw_runs.append({"seed": seed, "original units": model.score(X_test.to_numpy(), y_test), "normalised": scaled.score(Xs_test, y_test), "epochs, original units": model.n_iter_})
raw_runs = pd.DataFrame(raw_runs).set_index("seed")
display(raw_runs.round(4).T)
print("MLP test accuracy over 10 seeds. Original units:", round(raw_runs['original units'].min(), 4), "to", round(raw_runs['original units'].max(), 4),
      "| normalised:", round(raw_runs['normalised'].min(), 4), "to", round(raw_runs['normalised'].max(), 4))

# %% [markdown]
# **Question. Will we obtain similar performance by using the original feature values? Change the code to validate your answer.**
#
# **Decision tree. Identical.** The tree fitted on the original units makes the same prediction as the tree fitted on normalised values for every one of the 171 test rows, at depth 2 and without a depth limit. It uses the same three features at its split nodes and sends the same number of rows to every node. Only the thresholds are written in different units, 116.05 against 0.262 standard deviations for the root. A split depends only on the order of the values of one feature, and standardising does not change that order. The random forest is identical for the same reason.
#
# **MLP. Worse and less stable.** With the seed of the sheet the MLP drops from 0.959 to 0.942 on the original units, changes 13 of its 171 predictions and warns that it did not converge within 300 epochs. Over ten seeds its test accuracy ranges from 0.924 to 0.959 on the original units, against 0.947 to 0.959 on normalised features, and six of the ten runs use up all 300 epochs. The sums that enter the hidden units are dominated by the area columns, whose values run into the thousands, so the gradient steps are badly scaled from the first epoch.
#
# The answer therefore depends on the model. Trees do not need normalised inputs. A network trained by gradient descent does.

# %% [markdown]
# ### B. Avoiding overfitting with a decision tree
#
# An unrestricted tree keeps splitting until every leaf is pure. The tools against this either stop the growth early (`max_depth`, `min_samples_leaf`, `max_leaf_nodes`, `min_samples_split`) or grow the full tree and cut it back (cost-complexity pruning with `ccp_alpha`). Each is tried below, with the setting chosen by cross-validation inside the training rows.

# %%
def tree_row(label, **settings):
    model = DecisionTreeClassifier(random_state=RANDOM_STATE, **settings).fit(Xs_train, y_train)
    return {"tree": label, "leaves": model.get_n_leaves(), "depth": model.get_depth(), "training accuracy": model.score(Xs_train, y_train),
            "cross-validated accuracy (training rows)": cross_val_score(DecisionTreeClassifier(random_state=RANDOM_STATE, **settings), Xs_train, y_train, cv=inner_cv).mean(),
            "test accuracy": model.score(Xs_test, y_test)}

rows = [tree_row("no limits"), tree_row("max_depth=3", max_depth=3), tree_row("min_samples_leaf=5", min_samples_leaf=5),
        tree_row("min_samples_leaf=20", min_samples_leaf=20), tree_row("max_leaf_nodes=8", max_leaf_nodes=8), tree_row("min_samples_split=40", min_samples_split=40)]

# Cost-complexity pruning. The path lists every alpha at which the full tree loses a branch.
path = DecisionTreeClassifier(random_state=RANDOM_STATE).cost_complexity_pruning_path(Xs_train, y_train)
alphas = path.ccp_alphas[:-1]                                  # the last alpha prunes the tree down to its root
pruning = pd.DataFrame([{"ccp_alpha": alpha, **{k: v for k, v in tree_row("", ccp_alpha=alpha).items() if k != "tree"}} for alpha in alphas])
best_alpha = pruning.loc[pruning["cross-validated accuracy (training rows)"].idxmax(), "ccp_alpha"]
rows.append(tree_row(f"ccp_alpha={best_alpha:.4f} (chosen by cross-validation)", ccp_alpha=best_alpha))
tree_table = pd.DataFrame(rows).set_index("tree")
tree_table["training minus cross-validated"] = tree_table["training accuracy"] - tree_table["cross-validated accuracy (training rows)"]
display(tree_table.round(4))

fig, ax = plt.subplots(figsize=(8, 3.4))
for column, style in zip(["training accuracy", "cross-validated accuracy (training rows)", "test accuracy"], ("--", "-", ":")):
    ax.plot(pruning["ccp_alpha"], pruning[column], style, marker="o", markersize=3, drawstyle="steps-post", label=column)
ax.set_xlabel("ccp_alpha (larger values prune more)"); ax.set_ylabel("Accuracy"); ax.legend(frameon=False)
plt.show()
print("Values of alpha on the pruning path:", len(alphas), "| leaves from", int(pruning["leaves"].max()), "down to", int(pruning["leaves"].min()))

# %% [markdown]
# ### C. Avoiding overfitting with a neural network
#
# For a network the tools are a penalty on the weights (`alpha`), stopping the training when a validation score stops improving (`early_stopping`), and a smaller network. A deliberately large network without any of them is the reference.

# %%
def network_row(label, **settings):
    options = {"random_state": 1, "max_iter": 2000}
    options.update(settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MLPClassifier(**options).fit(Xs_train, y_train)
        cv = cross_val_score(MLPClassifier(**options), Xs_train, y_train, cv=inner_cv).mean()
    weight_size = float(np.sqrt(sum((w ** 2).sum() for w in model.coefs_)))
    return {"network": label, "epochs run": model.n_iter_, "size of the weights (L2 norm)": weight_size, "training accuracy": model.score(Xs_train, y_train),
            "cross-validated accuracy (training rows)": cv, "test accuracy": model.score(Xs_test, y_test)}, model

big = {"hidden_layer_sizes": (200, 200), "alpha": 1e-8, "tol": 1e-7, "n_iter_no_change": 50}
results = [network_row("large network (200, 200), almost no penalty, trained to the end", **big),
           network_row("the same with alpha = 1", **{**big, "alpha": 1.0}),
           network_row("the same with early stopping", **{**big, "early_stopping": True, "validation_fraction": 0.2, "n_iter_no_change": 10, "tol": 1e-4}),
           network_row("small network (5,)", hidden_layer_sizes=(5,)),
           network_row("settings of the sheet (100,), alpha = 0.0001, 300 epochs", max_iter=300)]
network_table = pd.DataFrame([row for row, _ in results]).set_index("network")
network_table["training minus cross-validated"] = network_table["training accuracy"] - network_table["cross-validated accuracy (training rows)"]
display(network_table.round(4))

# The validation score that early stopping watches, epoch by epoch.
early = results[2][1]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(range(1, len(early.validation_scores_) + 1), early.validation_scores_, marker="o", markersize=3)
ax.axvline(int(np.argmax(early.validation_scores_)) + 1, color="#666666", ls="--", lw=1)
ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy on the validation part")
ax.set_title("Early stopping holds back 20% of the training rows and watches this curve", loc="left", fontsize=10)
plt.show()
print("Best validation accuracy", round(float(max(early.validation_scores_)), 4), "at epoch", int(np.argmax(early.validation_scores_)) + 1, "| training stopped after", early.n_iter_, "epochs")

# %% [markdown]
# **Question. How to avoid overfitting using Decision Tree and ANN?**
#
# **Decision tree.**
#
# | Tool | How it works |
# |---|---|
# | `max_depth` | limits the number of questions on a path |
# | `min_samples_leaf`, `min_samples_split` | refuses splits that would create or divide small groups of rows |
# | `max_leaf_nodes` | limits the number of leaves, taking the most useful splits first |
# | `ccp_alpha` | grows the full tree, then removes branches whose gain in purity is too small for the leaves they add |
# | a forest | averages many trees, each grown on a different bootstrap sample |
#
# On these data the unrestricted tree fits the training rows perfectly and scores 0.937 in cross-validation, a gap of 6.3 points. Every restriction narrows the gap, to between 3.3 and 5.0 points. Cross-validated accuracy itself changes little. Pruning with the alpha chosen by cross-validation gives the best value (0.945 with 9 leaves) and `min_samples_leaf=5` gives 0.942. The strongest restrictions (`min_samples_leaf=20` and `min_samples_split=40`) go too far and fall to 0.925. The unrestricted tree has only 14 leaves, so there was not much overfitting to remove. The larger gain comes from the forest of section 2, with an out-of-bag accuracy of 0.962.
#
# **Neural network.**
#
# | Tool | How it works |
# |---|---|
# | weight penalty (`alpha`) | adds the squared size of the weights to the loss, which keeps the fitted function smooth |
# | early stopping | holds back part of the training rows and stops when the score on them stops improving |
# | smaller network | fewer units and layers leave less capacity to memorise |
# | more training data | the most reliable remedy where it is available |
# | dropout | switches off random units during training. `MLPClassifier` does not offer it, Keras does (Lab 6) |
#
# The large network with almost no penalty reaches 1.000 on the training rows and 0.985 in cross-validation, the same as the settings of the sheet. Even about 46,600 weights on 398 rows do not overfit in a way that hurts on these data, so the remedies have nothing to repair. The table still shows what each one does. `alpha = 1` shrinks the weights from a norm of 18.2 to 3.5 at almost the same cross-validated accuracy (0.982). The small network does about as well (0.980). Early stopping makes things worse here (0.955). It stopped after 21 epochs, because the accuracy on its 80 validation rows had reached 79 of 80 at epoch 10 and could hardly improve after that. Accuracy on a small validation part is too coarse a signal to watch, and the model also trains on 20% fewer rows. Lab 6 watches the validation loss for this purpose.
#
# The general lesson is to measure before treating. Whether a model overfits is read from the gap between its training score and its cross-validated score, and the strength of the remedy is chosen by cross-validation inside the training rows.

# %% [markdown]
# ## 5. Answers to the questions of the sheet
#
# | Question or task in the sheet | Short answer | Section |
# |---|---|---|
# | What does `max_depth` mean | The largest number of questions between the root and a leaf. Depth 2 gives at most 4 leaves | 1A |
# | Why two columns in `predict_proba` | One per class, benign then malignant. For a tree they are the class shares in the leaf, so depth 2 gives only four different rows | 1B |
# | Accuracy against the models of Lab 3 | 0.918 for the depth-2 tree, below logistic regression (0.959), k-nearest neighbours and SVM (0.953) and naive Bayes (0.930) | 1C |
# | gini, samples, value and Gini impurity | Impurity 1 - Σ pₖ², rows reaching the node, class mix. Root value 0.467 checked by hand | 1D |
# | Changing `max_depth` | Training accuracy rises to 1.000 at depth 7. Cross-validated accuracy peaks at depth 4 (0.942) | 1E |
# | Random forest parameters | 0.936 on the test rows, little affected by its settings (two test cases of spread). Out-of-bag accuracy 0.962 | 2A, 2B |
# | Feature importance, more than one method | MDI ranks the size and concave points features first. Single-feature permutation importance is near zero because of duplicates. Shuffling the size group together costs 22 points | 2C, 2D |
# | MLP and its parameters | 3,201 weights, stops after 206 epochs, 0.959 on the test rows | 3A |
# | Original values in place of normalised ones | Tree and forest give identical predictions. The MLP gets worse and unstable (0.924 to 0.959 over ten seeds) | 4A |
# | How to avoid overfitting | Tree: depth and leaf limits, cost-complexity pruning, or a forest. Network: weight penalty, early stopping, smaller network, more data. On these data the remedies narrow the training gap and hardly change cross-validated accuracy | 4B, 4C |
#
# **Test accuracy with the settings of the sheet.** Decision tree 0.918, random forest 0.936, MLP 0.959. Together with Lab 3 (logistic regression 0.959, naive Bayes 0.930, 3-nearest neighbours 0.953, SVM 0.953) this gives seven classifiers on one test split. Lab 5 compares them properly.
