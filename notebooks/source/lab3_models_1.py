# %% [markdown]
# # Lab 3. Machine learning models (1)
#
# COMP4139 Machine Learning. Breast cancer diagnosis data (WDBC).
#
# This notebook continues from Lab 2. It builds the four classifiers of the sheet (logistic regression, Gaussian naive Bayes, k-nearest neighbours and a support vector machine), runs the open tasks and answers each question next to the output that supports the answer. Sections 1 to 6 follow parts 2.1 to 2.6 of the sheet, section 7 covers the additional questions and section 8 lists all answers.
#
# Every accuracy in sections 1 to 7 comes from one test set of 171 cases, as the sheet prescribes. Section 2 shows how much such a figure can move by chance. Lab 5 replaces the single split with cross-validation.

# %% [markdown]
# ## 0. Setup
#
# The first cell repeats the steps of Lab 2 that this lab needs. The file is loaded, the ID column is dropped and the features are standardised into `Xs`.

# %%
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_RAW = PROJECT_ROOT / "data" / "raw"

RANDOM_STATE = 42            # seed for everything that is not fixed by the sheet
LAB_SPLIT_SEED = 1           # random_state of the split in the sheet
CV_FOLDS = 5                 # folds used inside the training rows to choose settings

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
sklearn.set_config(display="text")      # a fitted estimator is shown as one line of text
plt.rcParams.update({"figure.dpi": 80, "axes.spines.top": False, "axes.spines.right": False})

all_df = pd.read_csv(DATA_RAW / "WDBC.csv", index_col=False)
all_df.drop('ID', axis=1, inplace=True)
X = all_df.drop('Diagnosis', axis=1)
scaler = StandardScaler()
Xs = scaler.fit_transform(X)
print("scikit-learn", sklearn.__version__, "| X", X.shape, "| Xs", Xs.shape)

# %% [markdown]
# ## 1. Training and testing datasets (sheet part 2.1)
#
# ### A. Class labels as integers

# %%
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
all_df['Diagnosis'] = le.fit_transform(all_df['Diagnosis'])
print("Classes in the order of their codes:", list(le.classes_), "so B = 0 and M = 1")
all_df.head()

# %%
# assign numerical label to y
y = all_df['Diagnosis']

# %% [markdown]
# ### B. Split into 70% training and 30% testing

# %%
Xs_train, Xs_test, y_train, y_test = train_test_split(Xs, y, test_size=0.3, random_state=1, stratify=y)

split = pd.DataFrame({"rows": [len(y_train), len(y_test)], "benign": [(y_train == 0).sum(), (y_test == 0).sum()],
                      "malignant": [(y_train == 1).sum(), (y_test == 1).sum()]}, index=["training", "testing"])
split["share malignant"] = (split["malignant"] / split["rows"]).round(4)
display(split)
print(f"A rule that always answers benign would score {(y_test == 0).mean():.4f} on the test rows.")

# %% [markdown]
# The split is stratified, so both parts have the same share of malignant cases (37.2% and 37.4%). There are 398 training rows and 171 test rows, 64 of them malignant. A rule that always answers "benign" would score 0.626 on the test rows. Every accuracy below has to be read against that level.
#
# The sheet points out that the normalised `Xs` is used and that `X` may be tried. Section 7B tries it. One more point belongs here. `Xs` was standardised with the means and standard deviations of all 569 rows, test rows included. The next cell builds the cleaner version, in which the scaler is fitted on the training rows only, and section 7D compares the two.

# %%
# The sheet standardises all 569 rows before the split, so the test rows helped to set the means and standard deviations.
# The cleaner order is to split first and fit the scaler on the training rows only.
X_train, X_test, _, _ = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)
train_only_scaler = StandardScaler().fit(X_train)
Xs_train_clean, Xs_test_clean = train_only_scaler.transform(X_train), train_only_scaler.transform(X_test)
print("Largest difference between the two versions of the standardised test rows:", round(float(np.abs(Xs_test - Xs_test_clean).max()), 3), "standard deviations")
print("Mean absolute difference:", round(float(np.abs(Xs_test - Xs_test_clean).mean()), 4))

# %% [markdown]
# ## 2. Logistic regression (sheet part 2.2)

# %%
from sklearn.linear_model import LogisticRegression
log_reg = LogisticRegression()
log_reg.fit(Xs_train, y_train)

# %%
classifier_score = log_reg.score(Xs_test, y_test)
print('The classifier accuracy score is {:03.2f}'.format(classifier_score))
print('With four decimals: {:.4f} ({} of {} test cases correct)'.format(classifier_score, int(round(classifier_score * len(y_test))), len(y_test)))

# %% [markdown]
# ### A. Working principle
#
# Logistic regression computes a weighted sum of the features, z = w·x + b, and turns it into a probability of the positive class with the logistic function, p = 1 / (1 + e^(-z)). The weights are chosen to minimise the log loss on the training rows plus a penalty on the size of the weights. In scikit-learn the penalty is the sum of squared weights and `C` is the inverse of its strength, 1.0 by default. The next cell checks the formula against `predict_proba`.

# %%
z = Xs_test @ log_reg.coef_.ravel() + log_reg.intercept_[0]
by_hand = 1 / (1 + np.exp(-z))
print("Probabilities by the formula equal predict_proba:", np.allclose(by_hand, log_reg.predict_proba(Xs_test)[:, 1]))
print("Predicted class is 1 exactly when the probability is at least 0.5:", np.array_equal((by_hand >= 0.5).astype(int), log_reg.predict(Xs_test)))

weights = pd.Series(log_reg.coef_.ravel(), index=X.columns).sort_values(key=np.abs, ascending=False)
print("\nLargest weights (the features are standardised, so the weights are comparable):")
print(weights.head(6).round(3).to_string())
print("Weights with a negative sign:", int((weights < 0).sum()), "of", len(weights))

# %% [markdown]
# ### B. Accuracy as the only metric

# %%
from sklearn.metrics import confusion_matrix

def error_counts(y_true, y_pred):
    """True negatives, false positives, false negatives and true positives, with malignant as the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)

tn, fp, fn, tp = error_counts(y_test, log_reg.predict(Xs_test))
print(f"Logistic regression on the test rows: {tp} malignant found, {fn} malignant missed, {tn} benign cleared, {fp} benign flagged")
print(f"Accuracy {(tp + tn) / len(y_test):.4f} | share of malignant cases found (sensitivity) {tp / (tp + fn):.4f} | share of benign cases cleared (specificity) {tn / (tn + fp):.4f}")

# The same accuracy can hide different mixes of errors. Move the decision threshold and list the mixes at each accuracy.
probability = log_reg.predict_proba(Xs_test)[:, 1]
rows = []
for threshold in np.round(np.arange(0.05, 1.0, 0.05), 2):
    tn_, fp_, fn_, tp_ = error_counts(y_test, (probability >= threshold).astype(int))
    rows.append({"threshold": threshold, "accuracy": round((tp_ + tn_) / len(y_test), 4), "malignant missed": fn_, "benign flagged": fp_})
thresholds = pd.DataFrame(rows)
display(thresholds.T)

# How precisely does a test set of this size measure accuracy?
n_test = len(y_test)
standard_error = np.sqrt(classifier_score * (1 - classifier_score) / n_test)
print(f"Standard error of an accuracy of {classifier_score:.3f} measured on {n_test} cases: {standard_error:.4f}, "
      f"so a 95% interval of roughly {classifier_score - 1.96 * standard_error:.3f} to {min(1.0, classifier_score + 1.96 * standard_error):.3f}")
print(f"One test case is worth {1 / n_test:.4f} of accuracy.")

# %% [markdown]
# **Question. Any issues to use classification accuracy as the only evaluation metric?**
#
# Yes. Four of them show in the output above.
#
# 1. **Accuracy hides which kind of error is made.** Logistic regression is right on 164 of the 171 test cases (0.959). Its 7 errors are 6 malignant tumours missed and 1 benign case flagged. It finds 90.6% of the malignant cases and clears 99.1% of the benign ones. The single figure 0.959 shows none of this.
# 2. **The same accuracy can come from very different mixes of errors.** In the threshold table an accuracy of 0.9415 is reached with 2 malignant cases missed and 8 benign cases flagged (threshold 0.05), and again with 10 malignant cases missed and none flagged (threshold 0.85). For a diagnosis these are very different classifiers.
# 3. **Accuracy treats both errors as equally costly.** A missed malignant tumour delays treatment, and a false alarm leads to one more examination. The costs are not equal, so the threshold of 0.5 is not automatically the right operating point.
# 4. **Accuracy depends on the class mix.** Always answering "benign" scores 0.626 here without finding one malignant case. If the disease were rarer, the same useless rule would score higher still.
#
# One more issue applies to any metric measured on this test set. With 171 cases the standard error of an accuracy of 0.959 is 0.015, so a 95% interval runs from about 0.93 to 0.99, and one test case is worth 0.006. Differences of one or two cases between the classifiers in this notebook are inside that noise.
#
# Lab 5 adds the confusion matrix, recall, precision, F1 and the ROC curve.

# %% [markdown]
# ## 3. Gaussian naive Bayes (sheet part 2.3)

# %%
from sklearn.naive_bayes import GaussianNB

gnb_clf = GaussianNB()
gnb_clf.fit(Xs_train, y_train)

classifier_score = gnb_clf.score(Xs_test, y_test)
print('The classifier accuracy score is {:03.2f}'.format(classifier_score))
print('With four decimals: {:.4f}'.format(classifier_score))

# %% [markdown]
# ### Working principle
#
# Bayes' rule gives P(class | x) ∝ P(class) · P(x | class). The "naive" step is to assume that the features are independent within each class, so that P(x | class) is a product of one-dimensional densities. The Gaussian version uses a normal density for each feature, with a mean and a variance estimated per class from the training rows. Prediction picks the class with the larger product. The next cell rebuilds the probabilities from the stored means, variances and priors.

# %%
def log_gaussian(x, mean, variance):
    return -0.5 * np.log(2 * np.pi * variance) - (x - mean) ** 2 / (2 * variance)

log_joint = np.stack([np.log(gnb_clf.class_prior_[k]) + log_gaussian(Xs_test, gnb_clf.theta_[k], gnb_clf.var_[k]).sum(axis=1) for k in (0, 1)], axis=1)
posterior = np.exp(log_joint - log_joint.max(axis=1, keepdims=True))
posterior /= posterior.sum(axis=1, keepdims=True)
print("Posterior probabilities by hand equal predict_proba:", np.allclose(posterior, gnb_clf.predict_proba(Xs_test)))
print("Class priors estimated from the training rows:", gnb_clf.class_prior_.round(4))

# The independence assumption does not hold here (Lab 2 found 21 pairs of features with r above 0.9).
# Correlated features are counted as separate evidence, which pushes the probabilities towards 0 and 1.
for name, model in (("Gaussian naive Bayes", gnb_clf), ("Logistic regression", log_reg)):
    p = model.predict_proba(Xs_test)[:, 1]
    wrong = model.predict(Xs_test) != y_test
    print(f"{name:<22} probabilities below 0.01 or above 0.99: {np.mean((p < 0.01) | (p > 0.99)):.1%} of test cases | "
          f"errors {int(wrong.sum())}, of which made with that level of confidence {int((wrong & ((p < 0.01) | (p > 0.99))).sum())}")

# %% [markdown]
# Gaussian naive Bayes scores 0.930 on the test rows, 12 errors against 7 for logistic regression. The calculation by hand reproduces `predict_proba` exactly, so the model is as simple as described. It multiplies one normal density per feature and class with the class prior.
#
# Its weak point on these data is the independence assumption. Lab 2 found that radius, perimeter and area are close to copies of each other. Naive Bayes counts each copy as a separate piece of evidence, which pushes its probabilities to the extremes. 97.7% of its test probabilities are below 0.01 or above 0.99, and 9 of its 12 errors are made with that level of confidence. For logistic regression the figures are 76.6% and 1 of 7. The class that naive Bayes predicts is usually right, but the probability it reports cannot be taken at face value.

# %% [markdown]
# ## 4. K-nearest neighbours (sheet part 2.4)

# %%
from sklearn.neighbors import KNeighborsClassifier

knn_clf = KNeighborsClassifier(n_neighbors=3)
knn_clf.fit(Xs_train, y_train)

classifier_score = knn_clf.score(Xs_test, y_test)
print('The classifier accuracy score is {:03.2f}'.format(classifier_score))
print('With four decimals: {:.4f}'.format(classifier_score))

# %% [markdown]
# ### A. Different numbers of neighbours
#
# The sheet says to try other values of k and observe the result. Two accuracies are recorded for each k. The first is the accuracy on the test rows, which is what the sheet looks at. The second is a 5-fold cross-validated accuracy inside the training rows. Choosing k by the test accuracy would use the test rows for tuning, and the test accuracy of the chosen k would then be too optimistic. With the cross-validated figure k can be chosen while the test rows stay untouched.

# %%
from sklearn.model_selection import StratifiedKFold, cross_val_score

inner_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
rows = []
for k in range(1, 32, 2):
    model = KNeighborsClassifier(n_neighbors=k)
    rows.append({"k": k, "training accuracy": model.fit(Xs_train, y_train).score(Xs_train, y_train),
                 "cross-validated accuracy (training rows)": cross_val_score(model, Xs_train, y_train, cv=inner_cv).mean(),
                 "test accuracy": model.score(Xs_test, y_test)})
by_k = pd.DataFrame(rows).set_index("k")
display(by_k.round(4).T)

fig, ax = plt.subplots(figsize=(8, 3.6))
for column, style in zip(by_k.columns, ("--", "-", ":")):
    ax.plot(by_k.index, by_k[column], style, marker="o", markersize=4, label=column)
ax.set_xlabel("Number of neighbours k"); ax.set_ylabel("Accuracy"); ax.legend(frameon=False)
plt.show()

best_k = int(by_k["cross-validated accuracy (training rows)"].idxmax())
print(f"k chosen by cross-validation on the training rows: {best_k} (test accuracy {by_k.loc[best_k, 'test accuracy']:.4f})")
print(f"k with the highest test accuracy: {int(by_k['test accuracy'].idxmax())} ({by_k['test accuracy'].max():.4f}), k = 3 of the sheet: {by_k.loc[3, 'test accuracy']:.4f}")
print(f"Range of test accuracy over all k tried: {by_k['test accuracy'].min():.4f} to {by_k['test accuracy'].max():.4f}, "
      f"that is {round((by_k['test accuracy'].max() - by_k['test accuracy'].min()) * len(y_test))} test cases")

# %% [markdown]
# **Task. Try different numbers of neighbours and observe the result.**
#
# - With k = 1 the model memorises the training rows (training accuracy 1.000), and its test accuracy is 0.947. A small k gives a flexible, noisy boundary.
# - As k grows the boundary gets smoother. Training accuracy falls to about 0.96. Test accuracy peaks at k = 5 (0.959) and then drifts down to about 0.94, as more distant neighbours join the vote. With 250 benign training rows against 148 malignant, a large k also tilts the vote towards benign.
# - The whole range of test accuracy over the 16 values of k is 0.936 to 0.959, which is 4 test cases. Neighbouring values of k mostly differ by one case or none.
# - Cross-validation inside the training rows picks k = 3, the value of the sheet, with a test accuracy of 0.953. Picking k = 5 because it has the highest test accuracy would be tuning on the test set.

# %% [markdown]
# ### B. K-nearest neighbours without scikit-learn

# %%
def knn_predict(train_x, train_y, new_x, k=3):
    """Predict the class of each row of new_x by a vote among its k nearest training rows (Euclidean distance)."""
    train_x, new_x, train_y = np.asarray(train_x, dtype=float), np.asarray(new_x, dtype=float), np.asarray(train_y)
    # Squared distance between every new row and every training row, from (a - b)^2 = a^2 - 2ab + b^2.
    squared = (new_x ** 2).sum(axis=1)[:, None] - 2 * new_x @ train_x.T + (train_x ** 2).sum(axis=1)[None, :]
    nearest = np.argsort(squared, axis=1, kind="stable")[:, :k]         # positions of the k nearest training rows
    votes = train_y[nearest]                                            # their classes
    classes = np.unique(train_y)
    counts = np.stack([(votes == c).sum(axis=1) for c in classes], axis=1)
    return classes[np.argmax(counts, axis=1)]                           # most common class, the lower label on a tie


for k in (1, 3, 5, 11, 25):
    mine = knn_predict(Xs_train, y_train, Xs_test, k)
    theirs = KNeighborsClassifier(n_neighbors=k).fit(Xs_train, y_train).predict(Xs_test)
    print(f"k = {k:>2}: accuracy {np.mean(mine == y_test):.4f} | identical to scikit-learn on all {len(y_test)} test rows: {np.array_equal(mine, theirs)}")

# %% [markdown]
# **Question. Could you implement KNN without Scikit-learn library?**
#
# Yes. `knn_predict` above uses NumPy only. It computes all squared distances with one matrix product, sorts each row, takes the classes of the k nearest training rows and returns the most common class. Its predictions are identical to those of `KNeighborsClassifier` on all 171 test rows for every k tried.
#
# The function has no training step. Fitting a nearest-neighbour model only stores the data, and all the work happens at prediction time. Here that is 171 × 398 distances. On a large training set the cost of every prediction grows with the number of stored rows, which is the main practical drawback of the method.

# %% [markdown]
# ## 5. Support vector machine (sheet part 2.5)
#
# The call of the sheet asks for probabilities with `probability=True`. In scikit-learn 1.9 this option is deprecated. The call still works and raises a warning, which the next cell prints.

# %%
from sklearn.svm import SVC

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    svm_clf = SVC(C=1.0, kernel='rbf', degree=3, gamma='auto', probability=True)
    svm_clf.fit(Xs_train, y_train)
for warning in caught:
    print(f"{warning.category.__name__}: {warning.message}")

classifier_score = svm_clf.score(Xs_test, y_test)
print('\nThe classifier accuracy score is {:03.2f}'.format(classifier_score))
print('With four decimals: {:.4f}'.format(classifier_score))

# %%
# The replacement named in the warning. The class predictions come from the same SVC. Only the way probabilities are produced changes.
from sklearn.calibration import CalibratedClassifierCV

svm_new = CalibratedClassifierCV(SVC(C=1.0, kernel='rbf', gamma='auto'), ensemble=False).fit(Xs_train, y_train)
plain_svc = SVC(C=1.0, kernel='rbf', gamma='auto').fit(Xs_train, y_train)
print("Accuracy of the plain SVC:", round(plain_svc.score(Xs_test, y_test), 4))
print("Predictions of the sheet's call equal those of the plain SVC:", np.array_equal(svm_clf.predict(Xs_test), plain_svc.predict(Xs_test)))
# The old way draws its internal folds at random, so its probabilities change a little from run to run. A seed makes this comparison repeat.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    svm_old_seeded = SVC(C=1.0, kernel='rbf', gamma='auto', probability=True, random_state=1).fit(Xs_train, y_train)
print("Largest difference in probability between the old and the new way:", round(float(np.abs(svm_old_seeded.predict_proba(Xs_test)[:, 1] - svm_new.predict_proba(Xs_test)[:, 1]).max()), 3))

# %% [markdown]
# ### A. The parameters of the call

# %%
# degree belongs to the polynomial kernel and is ignored by the RBF kernel.
other_degree = SVC(C=1.0, kernel='rbf', degree=7, gamma='auto').fit(Xs_train, y_train)
print("Changing degree from 3 to 7 changes the RBF predictions:", not np.array_equal(other_degree.predict(Xs_test), plain_svc.predict(Xs_test)))

# gamma sets the reach of the RBF kernel exp(-gamma * squared distance). 'auto' is 1 / number of features.
# 'scale', the default, is 1 / (number of features * variance of X). On standardised data the two are almost the same.
print(f"gamma='auto' is 1/{Xs_train.shape[1]} = {1 / Xs_train.shape[1]:.4f} | gamma='scale' is {1 / (Xs_train.shape[1] * Xs_train.var()):.4f}")
print(f"On the original units gamma='scale' would be {1 / (X_train.shape[1] * X_train.to_numpy().var()):.2e}")
print("Support vectors of the fitted model:", int(plain_svc.n_support_.sum()), "of", len(y_train), "training rows", dict(zip(["benign", "malignant"], plain_svc.n_support_.tolist())))

# %% [markdown]
# ### B. The role of C

# %%
rows = []
for C in (0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000):
    model = SVC(C=C, kernel='rbf', gamma='auto').fit(Xs_train, y_train)
    rows.append({"C": C, "support vectors": int(model.n_support_.sum()), "training accuracy": model.score(Xs_train, y_train),
                 "cross-validated accuracy (training rows)": cross_val_score(SVC(C=C, kernel='rbf', gamma='auto'), Xs_train, y_train, cv=inner_cv).mean(),
                 "test accuracy": model.score(Xs_test, y_test)})
by_c = pd.DataFrame(rows).set_index("C")
display(by_c.round(4))

# %% [markdown]
# **Question. What does parameter C control?**
#
# C is the price of training errors in the quantity that the SVM minimises, ½‖w‖² + C · Σ ξᵢ. The first term asks for a wide margin. The second adds up the margin violations ξᵢ of the training rows. With a small C violations are cheap, so the model prefers a wide, simple margin and tolerates misclassified training rows. That is strong regularisation. With a large C violations are expensive, so the boundary bends to get the training rows right. That is weak regularisation.
#
# The table shows the whole range.
#
# - **C = 0.001 and 0.01.** Violations are almost free. Three quarters of the training rows are support vectors and the model predicts benign for every case (0.626, the share of the benign class).
# - **C = 0.1.** Still too soft, with 181 support vectors and 0.924 on the test rows.
# - **C = 1 and 10.** 96 and 68 support vectors, a training accuracy of 0.9975 and the best test accuracy of the table (0.953).
# - **C = 100 and above.** The training rows are classified perfectly. The model no longer changes with C, because a boundary without violations has been found. Test accuracy is 0.942, lower by 2 cases, while the cross-validated accuracy is the highest of the table (0.982). The two measures disagree, and a gap of 2 test cases is inside the noise of this test set.

# %% [markdown]
# ### C. Tuning C and gamma together
#
# The sheet says to tune the parameters and see the effect on the result. C and gamma interact, so they are searched together, by 5-fold cross-validation inside the training rows. The test rows are used once, at the end, for the chosen pair.

# %%
from sklearn.model_selection import GridSearchCV

grid = {"C": [0.1, 1, 10, 100, 1000], "gamma": [0.0001, 0.001, 0.01, 1 / 30, 0.1, 1]}
search = GridSearchCV(SVC(kernel="rbf"), grid, cv=inner_cv).fit(Xs_train, y_train)
table = pd.DataFrame(search.cv_results_).pivot(index="param_C", columns="param_gamma", values="mean_test_score")
table.columns = [f"{g:.4g}" for g in table.columns]

fig, ax = plt.subplots(figsize=(7, 3.6))
sns.heatmap(table, annot=True, fmt=".3f", cmap="Blues", cbar=False, ax=ax)
ax.set_xlabel("gamma"); ax.set_ylabel("C"); ax.set_title("Cross-validated accuracy inside the training rows", loc="left")
plt.show()

display(table.round(4))
print("Best pair:", {key: round(float(value), 4) for key, value in search.best_params_.items()}, "| cross-validated accuracy", round(search.best_score_, 4))
print("Test accuracy of the best pair:", round(search.score(Xs_test, y_test), 4), "| test accuracy with the settings of the sheet:", round(plain_svc.score(Xs_test, y_test), 4))
print("Cross-validated accuracy with the settings of the sheet (C = 1, gamma = 1/30):", round(table.loc[1, f"{1 / 30:.4g}"], 4))
print("Lowest cross-validated accuracy in the grid:", round(table.min().min(), 4), "at C =", table.min(axis=1).idxmin(), "and gamma =", table.min(axis=0).idxmin())

# %% [markdown]
# **Task. Tune the parameters to see the impact on the result.**
#
# - gamma sets how far the influence of one training row reaches. With gamma = 1 the reach is so short that every training row is an island. The accuracy is 0.63 for every value of C, the same as predicting benign for all. With gamma = 0.0001 the kernel is almost flat, and only a very large C (1,000) gets a good result (0.982).
# - The two settings trade off against each other. Good results lie on a diagonal of the table, from small gamma with large C to medium gamma with medium C.
# - The best pair is C = 100 with gamma = 0.001, with a cross-validated accuracy of 0.985 against 0.975 for the settings of the sheet. A small gamma with a large C gives an almost linear boundary, which fits what the scatter plots of Lab 2 suggested.
# - On the test rows the tuned model scores 0.965 against 0.953, a gain of 2 cases out of 171. The direction agrees with the cross-validation. The size is within the noise of one test split.

# %% [markdown]
# ## 6. Modelling based on a subset of good features (sheet part 2.6)
#
# The four classifiers are run again on fewer dimensions, obtained in the two ways of Lab 2.
#
# - **Feature selection.** The k features with the largest ANOVA F statistic, and five features found by forward selection.
# - **PCA.** The first k principal components.
#
# Both the selection and the PCA are fitted on the training rows only, inside a `Pipeline`, together with the scaler. The test rows are then transformed with what was learned from the training rows. Each cell of the table is the test accuracy, and the second table gives the 5-fold cross-validated accuracy inside the training rows, which is steadier than one test split.

# %%
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, SequentialFeatureSelector, f_classif
from sklearn.pipeline import Pipeline, make_pipeline

classifiers = {
    "Logistic regression": LogisticRegression(),
    "Gaussian naive Bayes": GaussianNB(),
    "3-nearest neighbours": KNeighborsClassifier(n_neighbors=3),
    "SVM (RBF, C = 1)": SVC(C=1.0, kernel='rbf', gamma='auto'),
}
reductions = {"all 30 features": None}
reductions.update({f"best {k} features by F test": SelectKBest(f_classif, k=k) for k in (2, 5, 10)})
reductions["5 features by forward selection"] = SequentialFeatureSelector(LogisticRegression(max_iter=1000), n_features_to_select=5, cv=5)
reductions.update({f"first {k} principal components": PCA(n_components=k) for k in (2, 3, 5, 10)})

test_accuracy, cv_accuracy = {}, {}
for reduction_name, reduction in reductions.items():
    for classifier_name, classifier in classifiers.items():
        steps = [StandardScaler()] + ([clone(reduction)] if reduction is not None else []) + [clone(classifier)]
        pipeline = make_pipeline(*steps)
        test_accuracy[(reduction_name, classifier_name)] = pipeline.fit(X_train, y_train).score(X_test, y_test)
        cv_accuracy[(reduction_name, classifier_name)] = cross_val_score(pipeline, X_train, y_train, cv=inner_cv).mean()
test_table = pd.Series(test_accuracy).unstack().loc[list(reductions), list(classifiers)]
cv_table = pd.Series(cv_accuracy).unstack().loc[list(reductions), list(classifiers)]
print("Accuracy on the 171 test rows")
display(test_table.round(4))
print("5-fold cross-validated accuracy inside the 398 training rows")
display(cv_table.round(4))

forward = make_pipeline(StandardScaler(), clone(reductions["5 features by forward selection"])).fit(X_train, y_train)
print("Features chosen by forward selection on the training rows:", list(X.columns[forward[-1].get_support()]))
best_five = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=5)).fit(X_train, y_train)
print("Best 5 features by F test on the training rows:", list(X.columns[best_five[-1].get_support()]))

# %% [markdown]
# **Question. Can we still achieve good classification accuracy?**
#
# Good accuracy, yes. The same accuracy as with all 30 features, mostly not.
#
# - **Two dimensions already give 88 to 94% on the test rows**, far above the baseline of 62.6%. Lab 2 showed the reason. One size feature or one concave points feature separates most cases.
# - **The filter is the weakest route.** The best 5 or 10 features by F test give 0.930 to 0.947 on the test rows and 0.935 to 0.952 in cross-validation. The five features chosen are `perimeter_mean`, `concave points_mean`, `radius_worst`, `perimeter_worst` and `concave points_worst`, which largely repeat each other, as Lab 2 predicted.
# - **Forward selection does better with the same number of features**, 0.947 to 0.959 on the test rows and 0.957 to 0.972 in cross-validation. It chose `symmetry_se`, `radius_worst`, `texture_worst`, `area_worst` and `concave points_worst`, which cover size, texture, symmetry and concavity.
# - **Ten principal components come close to all 30 features in cross-validation** for logistic regression (0.985 against 0.990), k-nearest neighbours (0.972 against 0.970) and the SVM (0.975 for both). Two or three components cost 1 to 5 points.
# - **Naive Bayes is the one classifier that gains from a reduction.** With the five forward-selected features it reaches 0.960 in cross-validation against 0.937 with all 30, because the duplicated features that hurt it are gone.
#
# The two tables do not always agree. The SVM on ten components has the same cross-validated accuracy as on all features and is 5 cases worse on the test rows. This is the noise of a single test split again.
#
# The "curse of dimensionality" that the sheet mentions is not at work here. With 398 training rows and 30 features, three of the four classifiers do about as well on all features as on any subset. The case for fewer features on these data is a different one. A model with five named measurements is easier to explain and to check.

# %% [markdown]
# ## 7. Additional questions
#
# ### A. Multi-class classification, one-versus-all and one-versus-one
#
# WDBC has two classes, so the question is answered on the handwritten digits data that ships with scikit-learn (1,797 images, 64 pixel features, 10 classes).

# %%
from sklearn.datasets import load_digits
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.svm import LinearSVC

digits_x, digits_y = load_digits(return_X_y=True)
dx_train, dx_test, dy_train, dy_test = train_test_split(digits_x, digits_y, test_size=0.3, random_state=LAB_SPLIT_SEED, stratify=digits_y)
digit_scaler = StandardScaler().fit(dx_train)
dx_train, dx_test = digit_scaler.transform(dx_train), digit_scaler.transform(dx_test)
n_classes = len(np.unique(digits_y))

rows = []
natively = {"Logistic regression": LogisticRegression(max_iter=2000), "Gaussian naive Bayes": GaussianNB(), "3-nearest neighbours": KNeighborsClassifier(n_neighbors=3)}
for name, model in natively.items():
    model.fit(dx_train, dy_train)
    rows.append({"classifier": name, "strategy": "handles all classes in one model", "binary models fitted": 1, "test accuracy": model.score(dx_test, dy_test)})

svc = SVC(kernel="rbf", gamma="scale", decision_function_shape="ovo").fit(dx_train, dy_train)
rows.append({"classifier": "SVC", "strategy": "one-versus-one, built in", "binary models fitted": svc.decision_function(dx_test[:1]).shape[1], "test accuracy": svc.score(dx_test, dy_test)})
ovr = OneVsRestClassifier(SVC(kernel="rbf", gamma="scale")).fit(dx_train, dy_train)
rows.append({"classifier": "OneVsRestClassifier(SVC)", "strategy": "one-versus-all", "binary models fitted": len(ovr.estimators_), "test accuracy": ovr.score(dx_test, dy_test)})
ovo = OneVsOneClassifier(SVC(kernel="rbf", gamma="scale")).fit(dx_train, dy_train)
rows.append({"classifier": "OneVsOneClassifier(SVC)", "strategy": "one-versus-one", "binary models fitted": len(ovo.estimators_), "test accuracy": ovo.score(dx_test, dy_test)})
linear = LinearSVC(max_iter=5000).fit(dx_train, dy_train)
rows.append({"classifier": "LinearSVC", "strategy": "one-versus-all, built in", "binary models fitted": linear.coef_.shape[0], "test accuracy": linear.score(dx_test, dy_test)})
display(pd.DataFrame(rows).round(4))
print(f"With {n_classes} classes, one-versus-all needs {n_classes} binary models and one-versus-one needs {n_classes} x {n_classes - 1} / 2 = {n_classes * (n_classes - 1) // 2}.")
print("Shape of the logistic regression weights:", natively["Logistic regression"].coef_.shape, "(one row of weights per class, fitted jointly)")
print("Rows used to fit one binary model: one-versus-all", len(dy_train), "| one-versus-one about", int(2 * len(dy_train) / n_classes))

# %% [markdown]
# **Question. Which methods can handle multiple classes, and which only work for a binary task? What are one-versus-all and one-versus-one?**
#
# | Method | More than two classes |
# |---|---|
# | k-nearest neighbours | Directly. The vote is taken over more classes |
# | Gaussian naive Bayes | Directly. One set of densities and one prior per class |
# | Decision tree and random forest (Lab 4) | Directly. A leaf holds class counts for any number of classes |
# | Logistic regression | Directly in scikit-learn, as multinomial regression with one weight vector per class, fitted jointly |
# | Multi-layer perceptron (Lab 4) | Directly, with one output unit per class |
# | Support vector machine | Binary by construction. Several binary machines have to be combined |
#
# There are two ways to combine binary classifiers into a multi-class one.
#
# - **One-versus-all**, also called one-versus-rest. One classifier per class, trained to separate that class from all others. This needs K classifiers, each trained on all rows, and the class whose classifier gives the highest score wins. Each binary problem is unbalanced, one class against K - 1.
# - **One-versus-one.** One classifier per pair of classes, trained on the rows of those two classes only. This needs K(K - 1)/2 classifiers, each on a small part of the data, and the class that wins most pairwise contests is predicted.
#
# For the ten digit classes the output shows 10 models for one-versus-all and 45 for one-versus-one. `SVC` always trains one-versus-one internally (its option `decision_function_shape` only changes the shape of the scores it returns), and `LinearSVC` uses one-versus-all. The pairwise models are many but small, about 251 rows each against 1,257. That suits SVMs, whose training time grows faster than the number of rows. On the digits the strategies give almost the same accuracy for the RBF machine (0.983 to 0.989).

# %% [markdown]
# ### B. The classifiers without normalisation

# %%
from sklearn.exceptions import ConvergenceWarning

rows = []
for name, classifier in classifiers.items():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw_model = clone(classifier).fit(X_train, y_train)
    scaled_model = clone(classifier).fit(Xs_train, y_train)
    tn, fp, fn, tp = error_counts(y_test, raw_model.predict(X_test))
    rows.append({"classifier": name, "accuracy, original units": raw_model.score(X_test, y_test), "accuracy, standardised": scaled_model.score(Xs_test, y_test),
                 "malignant missed, original units": fn, "benign flagged, original units": fp,
                 "warning": "; ".join(sorted({w.category.__name__ for w in caught})) or "none"})
unscaled = pd.DataFrame(rows).set_index("classifier")
unscaled["change in test cases"] = ((unscaled["accuracy, standardised"] - unscaled["accuracy, original units"]) * len(y_test)).round().astype(int)
display(unscaled.round(4))

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    capped = LogisticRegression().fit(X_train, y_train)
    patient = LogisticRegression(max_iter=20000).fit(X_train, y_train)
print(f"Logistic regression on the original units stopped after {int(capped.n_iter_[0])} iterations, the default limit. With a limit of 20,000 it needs {int(patient.n_iter_[0])} "
      f"and scores {patient.score(X_test, y_test):.4f}. On standardised features it needs {int(log_reg.n_iter_[0])}.")
raw_gnb, scaled_gnb = GaussianNB().fit(X_train, y_train), GaussianNB().fit(Xs_train, y_train)
swamped = ((raw_gnb.var_ - raw_gnb.epsilon_) < raw_gnb.epsilon_).all(axis=0)
print(f"Gaussian naive Bayes adds var_smoothing x the largest feature variance to every variance. On the original units that is {raw_gnb.epsilon_:.2e}, "
      f"more than the class variances of {int(swamped.sum())} of the 30 features. On standardised features it is {scaled_gnb.epsilon_:.2e}, more than those of "
      f"{int(((scaled_gnb.var_ - scaled_gnb.epsilon_) < scaled_gnb.epsilon_).all(axis=0).sum())}.")
raw_svm = SVC(C=1.0, kernel='rbf', gamma='auto').fit(X_train, y_train)
print(f"SVM on the original units: {int(raw_svm.n_support_.sum())} of {len(y_train)} training rows are support vectors, "
      f"and it predicts malignant for {int(raw_svm.predict(X_test).sum())} of the {len(y_test)} test rows.")
print(f"SVM on the original units with gamma='scale': {SVC(C=1.0, kernel='rbf', gamma='scale').fit(X_train, y_train).score(X_test, y_test):.4f}")

# %% [markdown]
# **Task. Observe the results of each method if we don't normalise the feature value range.**
#
# - **The SVM collapses**, from 0.953 to 0.626. With `gamma='auto'` (1/30) and squared distances in the hundreds of thousands, the RBF kernel between any two different rows is practically zero. All 398 training rows become support vectors and the model predicts benign for all 171 test rows. `gamma='scale'` divides by the variance of the data and recovers part of the loss (0.912), but the distances are still dominated by area.
# - **k-nearest neighbours loses 8 test cases** (0.906 against 0.953), because its distances are dominated by the two area columns (Lab 2 measured 99% of the squared distance).
# - **Logistic regression loses 2 test cases** (0.947 against 0.959) and warns that it did not converge. It stops at the default limit of 100 iterations. With a limit of 20,000 it needs 2,944 iterations, against 16 on standardised features, and then scores 0.936. The penalty also acts unevenly on unscaled features, so the converged model is a different model, and here it is no better.
# - **Gaussian naive Bayes is the exception and scores higher on the original units** (0.947 against 0.930, 3 test cases). In theory the method does not depend on the scale of a feature. In scikit-learn a small term, `var_smoothing` times the largest feature variance, is added to every variance. On the original units that term is 3.3e-04, which is more than the class variances of 7 of the 30 features, so those small-scale features are flattened and count for little. On standardised features the term is 1.2e-09 and changes nothing. The gain of three test cases is a side effect of that flattening. Section 7C tunes `var_smoothing` directly.
#
# The pattern matches the reasoning of Lab 2. Methods built on distances or on a penalty need comparable scales, and a method that treats each feature separately does not.

# %% [markdown]
# ### C. Settings other than the defaults
#
# Each classifier gets a small grid, searched by 5-fold cross-validation inside the training rows. The scaler sits inside the pipeline, so it is refitted in every fold. The test rows are scored once for the chosen settings.

# %%
tuning = {
    "Logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                            {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]}),
    "Gaussian naive Bayes": (make_pipeline(StandardScaler(), GaussianNB()),
                             {"gaussiannb__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 1]}),
    "k-nearest neighbours": (make_pipeline(StandardScaler(), KNeighborsClassifier()),
                             {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21], "kneighborsclassifier__weights": ["uniform", "distance"],
                              "kneighborsclassifier__p": [1, 2]}),
    "SVM": (make_pipeline(StandardScaler(), SVC()),
            [{"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10, 100, 1000], "svc__gamma": [0.0001, 0.001, 0.01, 1 / 30, 0.1]},
             {"svc__kernel": ["linear"], "svc__C": [0.01, 0.1, 1, 10]}]),
}
defaults = {"Logistic regression": LogisticRegression(), "Gaussian naive Bayes": GaussianNB(),
            "k-nearest neighbours": KNeighborsClassifier(n_neighbors=3), "SVM": SVC(C=1.0, kernel='rbf', gamma='auto')}
rows = []
for name, (pipeline, grid) in tuning.items():
    search = GridSearchCV(pipeline, grid, cv=inner_cv).fit(X_train, y_train)
    default = make_pipeline(StandardScaler(), defaults[name])
    rows.append({"classifier": name,
                 "settings chosen": ", ".join(f"{key.split('__')[1]}={value:.4g}" if isinstance(value, float) else f"{key.split('__')[1]}={value}" for key, value in search.best_params_.items()),
                 "CV accuracy, sheet settings": cross_val_score(default, X_train, y_train, cv=inner_cv).mean(),
                 "CV accuracy, chosen settings": search.best_score_,
                 "test accuracy, sheet settings": default.fit(X_train, y_train).score(X_test, y_test),
                 "test accuracy, chosen settings": search.score(X_test, y_test)})
tuned = pd.DataFrame(rows).set_index("classifier")
tuned["change in test cases"] = ((tuned["test accuracy, chosen settings"] - tuned["test accuracy, sheet settings"]) * len(y_test)).round().astype(int)
with pd.option_context("display.max_colwidth", 80):
    display(tuned.round(4))

# %% [markdown]
# **Task. Try settings other than the defaults and see if the performance can be improved.**
#
# - Cross-validated accuracy inside the training rows improves for three of the four classifiers. The SVM goes from 0.975 to 0.992 (linear kernel, C = 0.1), k-nearest neighbours from 0.970 to 0.980 (k = 1 with Manhattan distance) and naive Bayes from 0.937 to 0.940 (`var_smoothing` = 0.1). Logistic regression stays at 0.990 (C = 0.3).
# - On the test rows the changes are 0, 0, -1 and +1 cases. None of this can be told apart from chance on 171 cases.
# - The cross-validated score of a chosen setting is optimistic, because it is the best of many. For the SVM the best of 29 settings scores 0.992 in cross-validation and 0.959 on the test rows.
# - The choices point the same way. A linear kernel for the SVM, more smoothing for naive Bayes and C below 1 for logistic regression are all simpler or more strongly regularised models.
#
# The settings of the sheet were already close to the best of these grids. A firm answer to the question needs repeated cross-validation with the tuning inside each training fold (nested cross-validation). Lab 5 prepares the ground, and the project stage `experiments/05_tuning_nested_cv.py` does it.

# %% [markdown]
# ### D. The scaler fitted before the split, and fitted on the training rows only
#
# Section 1 noted that the sheet standardises all rows before splitting. The table shows what that does to the four test accuracies.

# %%
rows = []
for name, classifier in classifiers.items():
    before = clone(classifier).fit(Xs_train, y_train).score(Xs_test, y_test)
    after = clone(classifier).fit(Xs_train_clean, y_train).score(Xs_test_clean, y_test)
    rows.append({"classifier": name, "scaler fitted on all rows (sheet)": before, "scaler fitted on the training rows": after,
                 "difference in test cases": int(round((before - after) * len(y_test)))})
display(pd.DataFrame(rows).set_index("classifier").round(4))

# %% [markdown]
# Fitting the scaler on all rows changes the standardised test values a little, by 0.02 standard deviations on average and 0.65 at most. It changes one prediction out of the 684 that the four classifiers make on the test rows.
#
# On these data the leak through the scaler is too small to matter. Means and standard deviations of 569 rows and of 398 rows are nearly the same, and they do not involve the labels. The habit of fitting on the training rows is still worth keeping. The same shortcut with a step that uses the labels, such as feature selection, or with a small data set can inflate a score a great deal. A `Pipeline`, as used in sections 6 and 7C, takes care of it.

# %% [markdown]
# ## 8. Answers to the questions of the sheet
#
# | Question or task in the sheet | Short answer | Section |
# |---|---|---|
# | Labels as integers, 70/30 split | B = 0, M = 1. 398 training and 171 test rows, stratified | 1 |
# | Any issues with accuracy as the only metric | It hides the kind of error (6 malignant missed and 1 benign flagged behind 0.959), gives equal weight to unequal costs, depends on the class mix, and is noisy on 171 cases (standard error 0.015) | 2B |
# | Working principle of logistic regression and naive Bayes | Both reproduced by hand from the fitted parameters | 2A, 3 |
# | Different numbers of neighbours | Test accuracy varies by 4 cases over k = 1 to 31. Cross-validation on the training rows picks k = 3 | 4A |
# | KNN without scikit-learn | Written in NumPy, identical predictions on all test rows | 4B |
# | What does C control | The price of margin violations. Small C gives a soft, wide margin, large C fits the training rows | 5B |
# | Tune the SVM parameters | Best pair C = 100, gamma = 0.001. Cross-validated accuracy 0.985 against 0.975, and 2 more test cases correct | 5C |
# | Good accuracy with a subset of features | Two dimensions give 88 to 94%. Five forward-selected features or ten components come close to all 30. The F-test filter picks duplicates and is weakest | 6 |
# | Multi-class, one-versus-all and one-versus-one | Only the SVM is binary by construction. One-versus-all needs K models, one-versus-one K(K - 1)/2 | 7A |
# | Results without normalisation | SVM falls to 0.626, KNN loses 8 cases, logistic regression 2. Naive Bayes is unaffected in theory and gains 3 cases through its smoothing term | 7B |
# | Settings other than the defaults | Cross-validated gains of 0 to 1.8 points, changes of -1 to +1 cases on the test rows | 7C |
# | Scaler fitted before the split | One prediction out of 684 changes | 7D |
#
# **Test accuracy of the four classifiers with the settings of the sheet.** Logistic regression 0.959, Gaussian naive Bayes 0.930, 3-nearest neighbours 0.953, SVM 0.953. The three best differ by one test case, which is no difference at all on a test set of this size. Lab 5 compares them with cross-validation.
