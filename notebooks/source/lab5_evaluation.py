# %% [markdown]
# # Lab 5. Method evaluation
#
# COMP4139 Machine Learning. Breast cancer diagnosis data (WDBC).
#
# Labs 3 and 4 judged seven classifiers on one 70/30 split. This lab replaces the single split with k-fold cross-validation and replaces accuracy with a fuller set of metrics. The notebook runs every block of the sheet, does the open tasks and answers each question next to the output that supports the answer. Section 1 covers part 2.1 of the sheet, section 2 covers part 2.2, section 3 deals with the additional questions and section 4 lists all answers.

# %% [markdown]
# ## 0. Setup
#
# The first cell repeats the steps of Labs 2 and 3 that this lab needs. As in the sheet, `Xs` is standardised on all 569 rows. Section 1B looks at what that means under cross-validation.

# %%
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_RAW = PROJECT_ROOT / "data" / "raw"

RANDOM_STATE = 42            # seed for shuffled folds and for the tree and the forest
N_REPEATS = 10               # repeats of 5-fold cross-validation in section 1C

warnings.filterwarnings("ignore", category=FutureWarning)       # SVC(probability=True) is deprecated in scikit-learn 1.9, see Lab 3
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 80, "axes.spines.top": False, "axes.spines.right": False})

all_df = pd.read_csv(DATA_RAW / "WDBC.csv", index_col=False)
all_df.drop('ID', axis=1, inplace=True)
X = all_df.drop('Diagnosis', axis=1)
Xs = StandardScaler().fit_transform(X)
all_df['Diagnosis'] = LabelEncoder().fit_transform(all_df['Diagnosis'])
y = all_df['Diagnosis']
print("scikit-learn", sklearn.__version__, "| rows", len(y), "| malignant", int(y.sum()), f"({y.mean():.1%})")

# %% [markdown]
# ## 1. K-fold cross-validation (sheet part 2.1)
#
# ### A. Five folds with the SVM classifier

# %%
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

n_folds = 5
clf_cv = SVC(C=1.0, kernel='rbf', degree=3, gamma='auto')
scores = cross_val_score(clf_cv, Xs, y, cv=5)

print(scores)
avg = (100 * np.mean(scores), 100 * np.std(scores)/np.sqrt(scores.shape[0]))
print("Average score and standard deviation: (%.2f +- %.3f)%%" %avg)

# %%
# What the second number is, and what cv=5 does.
print(f"Mean of the five fold accuracies             {100 * scores.mean():.2f}%")
print(f"Standard deviation of the five (np.std)      {100 * np.std(scores):.3f}%   spread of the single folds")
print(f"Standard deviation with n - 1 in the divisor {100 * np.std(scores, ddof=1):.3f}%")
print(f"np.std / sqrt(5), printed by the sheet       {100 * np.std(scores) / np.sqrt(5):.3f}%   standard error of the mean")
print(f"Lowest and highest fold                      {100 * scores.min():.2f}% and {100 * scores.max():.2f}%")

from sklearn.model_selection import StratifiedKFold, check_cv
splitter = check_cv(5, y, classifier=True)
print("\nSplitter that cross_val_score builds from cv=5 for a classifier:", splitter)
print("Cases per fold:", [len(test) for _, test in splitter.split(Xs, y)], "| share malignant per fold:", [round(float(y.iloc[test].mean()), 3) for _, test in splitter.split(Xs, y)])

# %% [markdown]
# The five fold accuracies are 0.974, 0.956, 1.000, 0.965 and 0.973, with a mean of 97.36%.
#
# **The second number printed by the sheet is not the standard deviation.** The code divides `np.std(scores)` by √5, which gives the standard error of the mean, 0.656%. The standard deviation of the five fold accuracies is 1.47%, or 1.64% with n - 1 in the divisor. The two answer different questions. The standard deviation says how much a single fold of 114 cases varies, here from 95.6% to 100%. The standard error is meant to say how precisely the mean is known. Even that reading is optimistic, because the five folds share most of their training rows and are not independent.
#
# **What `cv=5` does.** For a classifier, an integer is turned into `StratifiedKFold(n_splits=5)` without shuffling. Every case is used for testing exactly once and for training four times. The folds have 113 or 114 cases and between 36.8% and 37.7% malignant cases, close to the overall 37.3%. Each model is trained on 455 cases, where the 70/30 split trained on 398.
#
# **The gain over one split.** All 569 cases contribute to the test result, where the 70/30 split tested on 171. The price is five fits for one estimate. The choice of k is a trade-off. A larger k leaves more rows for training in each fold and costs more fits, and each test fold becomes smaller and noisier. With 569 rows, 5 or 10 folds are the usual choices.

# %% [markdown]
# ### B. The scaler inside the folds
#
# `Xs` was standardised with all 569 rows, so in every fold the test part helped to set the means and standard deviations. A `Pipeline` refits the scaler on the training part of each fold.

# %%
from sklearn.pipeline import make_pipeline

from sklearn.model_selection import cross_val_predict

inside = cross_val_score(make_pipeline(StandardScaler(), SVC(C=1.0, kernel='rbf', gamma='auto')), X, y, cv=5)
print("Scaler fitted on all rows first (sheet):", scores.round(4), "mean", round(scores.mean(), 4))
print("Scaler fitted inside each fold:         ", inside.round(4), "mean", round(inside.mean(), 4))
predicted_sheet = cross_val_predict(SVC(C=1.0, kernel='rbf', gamma='auto'), Xs, y, cv=5)
predicted_inside = cross_val_predict(make_pipeline(StandardScaler(), SVC(C=1.0, kernel='rbf', gamma='auto')), X, y, cv=5)
print("Cases predicted differently by the two versions:", int((predicted_sheet != predicted_inside).sum()), "of", len(y))

# %% [markdown]
# Nothing changes. The fold accuracies are the same to four decimals, and all 569 predictions are identical in the two versions. This agrees with Lab 3, where the leak through the scaler moved one prediction out of 684.
#
# The pipeline version is still the one to use, and all later cells use it. It costs one line, and it stays correct when a step is added that does use the labels.

# %% [markdown]
# ### C. The other models
#
# The sheet asks for the other models of Labs 3 and 4 under k-fold cross-validation. All seven are run with the settings of the earlier sheets, each inside a pipeline with its scaler. The first table uses the same five folds as above. The second repeats 5-fold cross-validation ten times with different shuffles, which shows how much a 5-fold mean moves when only the assignment of cases to folds changes.

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

def make_models():
    """The seven classifiers of Labs 3 and 4 with the settings of the sheets, each with its own scaler."""
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Gaussian naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "3-nearest neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
        "SVM (RBF, C = 1)": make_pipeline(StandardScaler(), SVC(C=1.0, kernel='rbf', gamma='auto')),
        "Decision tree, depth 2": make_pipeline(StandardScaler(), DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE)),
        "Random forest": make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=500, max_leaf_nodes=10, n_jobs=-1, random_state=RANDOM_STATE)),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(random_state=1, max_iter=300)),
    }

from sklearn.exceptions import ConvergenceWarning

rows, repeated_scores, not_converged = [], {}, 0
repeated = RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
for name, model in make_models().items():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        five = cross_val_score(model, X, y, cv=5)
        many = cross_val_score(model, X, y, cv=repeated).reshape(N_REPEATS, 5)
    not_converged += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    repeated_scores[name] = many
    rows.append({"model": name, "mean of 5 folds": five.mean(), "sd of the 5 folds": five.std(ddof=1), "lowest fold": five.min(), "highest fold": five.max(),
                 f"mean of {N_REPEATS} x 5 folds": many.mean(), "sd of the 5-fold mean across repeats": many.mean(axis=1).std(ddof=1),
                 "lowest 5-fold mean": many.mean(axis=1).min(), "highest 5-fold mean": many.mean(axis=1).max()})
cv_table = pd.DataFrame(rows).set_index("model").sort_values(f"mean of {N_REPEATS} x 5 folds", ascending=False)
display(cv_table.round(4))
print(f"Fits in total: {7 * (5 + 5 * N_REPEATS)}. Fits that stopped at their iteration limit without converging (all of them the MLP): {not_converged}")

# %%
# Lab 3 and Lab 4 gave one test accuracy per model. How do those compare with the cross-validated figures?
single_split = {"Logistic regression": 0.9591, "Gaussian naive Bayes": 0.9298, "3-nearest neighbours": 0.9532, "SVM (RBF, C = 1)": 0.9532,
                "Decision tree, depth 2": 0.9181, "Random forest": 0.9357, "MLP": 0.9591}
compare = pd.DataFrame({"70/30 split of Labs 3 and 4": pd.Series(single_split), f"{N_REPEATS} x 5-fold": cv_table[f"mean of {N_REPEATS} x 5 folds"]})
compare["difference in points"] = 100 * (compare[f"{N_REPEATS} x 5-fold"] - compare["70/30 split of Labs 3 and 4"])
compare["rank, single split"] = compare["70/30 split of Labs 3 and 4"].rank(ascending=False, method="min").astype(int)
compare["rank, cross-validation"] = compare[f"{N_REPEATS} x 5-fold"].rank(ascending=False, method="min").astype(int)
display(compare.sort_values("rank, cross-validation").round(4))

# %% [markdown]
# **Task. Evaluate the other models built previously using k-fold cross-validation.**
#
# **Ranking.** With ten repeats of 5-fold cross-validation the order is logistic regression (0.979), SVM (0.976), MLP (0.975), 3-nearest neighbours (0.966), random forest (0.954), naive Bayes (0.932) and the depth-2 tree (0.919).
#
# **Precision of one 5-fold estimate.** Within one run the folds differ a lot, with a standard deviation of 0.7 to 2.4 points across the five folds. The mean of the five is much steadier. Over ten different shuffles it has a standard deviation of 0.2 to 0.4 points for six of the models and 0.9 points for the tree. Differences between models of half a point or less, such as those among logistic regression, the SVM and the MLP, are therefore not settled by one 5-fold run. The gap of more than 5 points between those three and the tree is.
#
# **Against the single split of Labs 3 and 4.** Every model scores higher in cross-validation than on the 70/30 split, by 0.1 to 2.2 points. Two things contribute. Each cross-validation model is trained on 455 rows, 57 more than in the split. And the split with `random_state=1` appears to be a slightly hard draw, which is the kind of variation that a single split cannot show. The order of the models is nearly the same. Logistic regression and the MLP tied for first place on the split. Cross-validation puts logistic regression first and the MLP third, behind the SVM.
#
# A statistical comparison of the models, with intervals that account for the overlap between folds, is part of the project (`experiments/04_model_comparison.py`).
#
# Two of the 385 fits, both of the MLP, stopped at the limit of 300 iterations.

# %% [markdown]
# ### D. A cross-validation iterator

# %%
import numpy as np
from sklearn.model_selection import KFold

kf = KFold(n_splits=5)
for train, test in kf.split(Xs, y):
   SVM_clf = SVC(C=1.0, kernel='rbf', degree=3, gamma='auto', probability=True)
   SVM_clf.fit(Xs[train], y[train])
   classifier_score = SVM_clf.score(Xs[test], y[test])
   print('The classifier accuracy is {:03.2f}'.format(classifier_score))

# %%
# KFold(n_splits=5) cuts the file into five consecutive blocks. The class mix of the blocks differs.
rows = []
for label, splitter in (("KFold(5), file order (sheet)", KFold(n_splits=5)), ("KFold(5, shuffle=True)", KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)),
                        ("StratifiedKFold(5, shuffle=True)", StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE))):
    shares = [y.iloc[test].mean() for _, test in splitter.split(Xs, y)]
    accuracies = cross_val_score(make_pipeline(StandardScaler(), SVC(C=1.0, kernel='rbf', gamma='auto')), X, y, cv=splitter)
    rows.append({"splitter": label, **{f"share malignant, fold {i + 1}": share for i, share in enumerate(shares)},
                 "mean accuracy": accuracies.mean(), "sd of fold accuracies": accuracies.std(ddof=1)})
display(pd.DataFrame(rows).set_index("splitter").round(3))
print("Share malignant in the first 114 rows of the file:", round(float(y.iloc[:114].mean()), 3), "| in the last 114 rows:", round(float(y.iloc[-114:].mean()), 3))

# %% [markdown]
# The sheet says that the iterator gives "more flexibility to play with the model in each fold and use different metrics". The next cell uses that. In every fold the scaler and the model are fitted on the training part only, and six metrics are recorded for the test part. Malignant is the positive class.

# %%
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for fold, (train, test) in enumerate(skf.split(X, y), start=1):
    model = make_pipeline(StandardScaler(), SVC(C=1.0, kernel='rbf', gamma='auto')).fit(X.iloc[train], y.iloc[train])
    predicted = model.predict(X.iloc[test])
    tn, fp, fn, tp = confusion_matrix(y.iloc[test], predicted, labels=[0, 1]).ravel()
    rows.append({"fold": fold, "test cases": len(test), "malignant": int(y.iloc[test].sum()), "missed": int(fn), "benign flagged": int(fp),
                 "accuracy": (tp + tn) / len(test), "recall (sensitivity)": recall_score(y.iloc[test], predicted),
                 "specificity": tn / (tn + fp), "precision": precision_score(y.iloc[test], predicted), "F1": f1_score(y.iloc[test], predicted),
                 "ROC AUC": roc_auc_score(y.iloc[test], model.decision_function(X.iloc[test]))})
per_fold = pd.DataFrame(rows).set_index("fold")
display(per_fold.round(4))
display(per_fold[["accuracy", "recall (sensitivity)", "specificity", "precision", "F1", "ROC AUC"]].agg(["mean", "std"]).round(4))

# %% [markdown]
# The loop of the sheet prints 0.95, 0.96, 0.97, 0.99 and 0.97. Two points about it.
#
# **`KFold(n_splits=5)` takes the rows in file order.** The file is not in random order. 59.6% of the first 114 rows are malignant and 22.8% of the last 114. The five folds therefore hold 60, 43, 35, 25 and 23% malignant cases, and each model is trained on a class mix that differs from the one it is tested on. Shuffling removes the trend (33 to 41%) and stratifying makes the folds nearly identical (36.8 to 37.7%). On these data the mean accuracy hardly reacts (0.972, 0.981 and 0.977 for the three splitters), because the classes are easy to separate. On a harder or more unbalanced problem, folds taken in file order can leave a test fold with almost no positive cases. `StratifiedKFold` with `shuffle=True` and a seed is the safe default for classification.
#
# **The flexibility pays off in the second cell.** With the iterator any preprocessing can be fitted inside the fold and any metric recorded. The SVM finds between 90.7% and 100% of the malignant cases depending on the fold (mean 95.8%, standard deviation 4.2 points), while its specificity stays between 97.2% and 100%. Accuracy alone (mean 97.7%) hides that the weaker side of the model is the more important one. That side is also measured less precisely, because each fold contains only 42 or 43 malignant cases.

# %% [markdown]
# ## 2. Evaluation metrics (sheet part 2.2)
#
# ### A. Confusion matrix and classification report on the 70/30 split

# %%
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.svm import SVC

Xs_train, Xs_test, y_train, y_test = train_test_split(Xs, y, test_size=0.3, random_state=1, stratify=y)
SVM_clf = SVC(C=1.0, kernel='rbf', degree=3, gamma='auto', probability=True)
y_pred = SVM_clf.fit(Xs_train, y_train).predict(Xs_test)
cm = confusion_matrix(y_test, y_pred)

# Plot confusion matrix,
fig, ax = plt.subplots(figsize=(3, 3))
ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.3)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(x=j, y=i,
             s=cm[i, j],
             va='center', ha='center')

classes=["Benign","Malignant"]
tick_marks = np.arange(len(classes))
plt.xticks(tick_marks, classes, rotation=45)
plt.yticks(tick_marks, classes)
plt.xlabel('Predicted Values', )
plt.ylabel('Actual Values');
plt.show()
print(classification_report(y_test, y_pred ))

# %%
# Every number of the report, recomputed from the four cells of the matrix. Malignant (class 1) is the positive class.
tn, fp, fn, tp = cm.ravel()
print(f"TN = {tn} benign cleared | FP = {fp} benign flagged | FN = {fn} malignant missed | TP = {tp} malignant found")
by_hand = pd.DataFrame({
    "formula": ["TP / (TP + FP)", "TP / (TP + FN)", "2 x precision x recall / (precision + recall)", "TN / (TN + FN)", "TN / (TN + FP)", "(TP + TN) / all"],
    "value": [tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn), tn / (tn + fn), tn / (tn + fp), (tp + tn) / cm.sum()],
}, index=["precision, malignant", "recall, malignant (sensitivity)", "F1, malignant", "precision, benign", "recall, benign (specificity)", "accuracy"])
display(by_hand.round(4))
recalls, precisions, support = np.array([tn / (tn + fp), tp / (tp + fn)]), np.array([tn / (tn + fn), tp / (tp + fp)]), np.array([tn + fp, tp + fn])
print(f"macro avg recall    = plain mean of the two recalls          = {recalls.mean():.4f}   (also called balanced accuracy)")
print(f"weighted avg recall = mean weighted by class size (support)  = {(recalls * support).sum() / support.sum():.4f}   (equal to accuracy)")
print(f"macro avg precision = {precisions.mean():.4f} | weighted avg precision = {(precisions * support).sum() / support.sum():.4f}")

# %% [markdown]
# **Task. Understand the meaning of each evaluation metric.**
#
# With malignant as the positive class, the matrix of the SVM on the 171 test rows reads as follows.
#
# | | Predicted benign | Predicted malignant |
# |---|---|---|
# | Actually benign (107) | TN = 105, correctly cleared | FP = 2, false alarms |
# | Actually malignant (64) | FN = 6, missed | TP = 58, found |
#
# | Metric | Formula | Value | Question it answers |
# |---|---|---|---|
# | Accuracy | (TP + TN) / all | 0.953 | How many cases are classified correctly |
# | Recall or sensitivity | TP / (TP + FN) | 0.906 | Of the malignant tumours, how many are found |
# | Specificity | TN / (TN + FP) | 0.981 | Of the benign cases, how many are cleared |
# | Precision | TP / (TP + FP) | 0.967 | Of the cases flagged as malignant, how many are malignant |
# | Precision of the benign class | TN / (TN + FN) | 0.946 | Of the cases cleared, how many are benign |
# | F1 | harmonic mean of precision and recall | 0.935 | One number that is high only when both are high |
#
# All six values agree with `classification_report`. The report has one row per class, because either class can be treated as the positive one. Its `macro avg` is the plain mean over the two classes, and the macro average of recall is the balanced accuracy (0.944). Its `weighted avg` weights the classes by their size, and for recall it equals the accuracy.
#
# For this task the recall of the malignant class is the number to watch first, since each of the 6 missed cases is a cancer left undetected. Precision comes second, because each false alarm leads to a further examination. The two pull against each other and the threshold sets the balance, which is what the ROC curve shows.
#
# A note on reading the matrix. `confusion_matrix(y_test, y_pred)` puts the actual classes in the rows and the predicted classes in the columns, in the order of the labels, so benign comes first. The top left cell is TN and the bottom right cell is TP. Some textbooks draw the matrix the other way round.

# %% [markdown]
# ### B. The confusion matrix with k-fold cross-validation
#
# The sheet states that the confusion matrix can be computed with k-fold cross-validation. Each case is in the test part of exactly one fold, so the predictions made there can be collected for all 569 cases and counted in one matrix. `cross_val_predict` does the collecting. The same result follows from adding up the five matrices of the folds.

# %%
from sklearn.model_selection import cross_val_predict

svm_pipeline = make_pipeline(StandardScaler(), SVC(C=1.0, kernel='rbf', gamma='auto'))
out_of_fold = cross_val_predict(svm_pipeline, X, y, cv=skf)
cm_cv = confusion_matrix(y, out_of_fold)

summed = np.zeros((2, 2), dtype=int)
for train, test in skf.split(X, y):
    summed += confusion_matrix(y.iloc[test], svm_pipeline.fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test]), labels=[0, 1])
print("Matrix from cross_val_predict equals the sum of the five fold matrices:", np.array_equal(cm_cv, summed))

fig, ax = plt.subplots(figsize=(3, 3))
ax.matshow(cm_cv, cmap=plt.cm.Blues, alpha=0.3)
for i in range(2):
    for j in range(2):
        ax.text(x=j, y=i, s=cm_cv[i, j], va='center', ha='center')
plt.xticks(tick_marks, classes, rotation=45); plt.yticks(tick_marks, classes)
plt.xlabel('Predicted Values'); plt.ylabel('Actual Values')
plt.show()
print(classification_report(y, out_of_fold, target_names=classes, digits=4))

# %%
# The same for all seven models. Each case is predicted once, by a model that did not see it.
rows = []
predictions = {}
for name, model in make_models().items():
    predictions[name] = cross_val_predict(model, X, y, cv=skf)
    tn, fp, fn, tp = confusion_matrix(y, predictions[name]).ravel()
    rows.append({"model": name, "malignant missed (FN)": int(fn), "benign flagged (FP)": int(fp), "errors": int(fn + fp), "accuracy": (tp + tn) / len(y),
                 "recall (sensitivity)": tp / (tp + fn), "specificity": tn / (tn + fp), "precision": tp / (tp + fp), "F1": 2 * tp / (2 * tp + fp + fn),
                 "balanced accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2})
cv_metrics = pd.DataFrame(rows).set_index("model").sort_values("errors")
display(cv_metrics.round(4))
print(f"Cases: {len(y)}, of which {int(y.sum())} malignant and {int((y == 0).sum())} benign.")
wrong = pd.DataFrame({name: predicted != y.to_numpy() for name, predicted in predictions.items()})
print("Cases misclassified by all seven models:", int(wrong.all(axis=1).sum()), "| by at least one model:", int(wrong.any(axis=1).sum()),
      "| by none:", int((~wrong.any(axis=1)).sum()))

# %% [markdown]
# **Task. Compute the confusion matrix using k-fold cross-validation.**
#
# The cross-validated matrix of the SVM counts every case once. 203 of the 212 malignant cases are found and 9 are missed (recall 0.958). 353 of the 357 benign cases are cleared, with 4 false alarms (specificity 0.989). The recall now rests on 212 malignant cases, more than three times the 64 of the 70/30 split.
#
# The table for all seven models shows a pattern that accuracy would hide. Every model misses more malignant cases than it raises false alarms, although malignant is the smaller class. The MLP misses 8 and flags 4, the SVM 9 and 4, logistic regression 12 and 3. The classifiers aim at accuracy with a threshold of 0.5, and that operating point favours the larger class.
#
# 495 of the 569 cases are classified correctly by all seven models and 5 cases are misclassified by all seven. The models disagree on the remaining 69 cases, about one in eight.

# %% [markdown]
# ### C. The ROC curve of the SVM

# %%
from sklearn.metrics import roc_curve, auc

plt.figure(figsize=(10,8))
probas_ = SVM_clf.predict_proba(Xs_test)
fpr, tpr, thresholds = roc_curve(y_test, probas_[:, 1])
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, lw=1, label='ROC fold (area = %0.2f)' % (roc_auc))
plt.plot([0, 1], [0, 1], '--', color=(0.6, 0.6, 0.6), label='Random')
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xlabel('False Positive Rate | 1 - specificity (1 - Benign recall)')
plt.ylabel('True Positive Rate | Sensitivity (Malignant recall)')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()

# %%
# A ROC curve needs a score that ranks the cases. It does not need a probability.
decision = SVM_clf.decision_function(Xs_test)
print(f"AUC from predict_proba {roc_auc:.4f} | AUC from decision_function {roc_auc_score(y_test, decision):.4f}")
print("Thresholds on the curve:", len(thresholds), "| test cases:", len(y_test))
default_point = confusion_matrix(y_test, y_pred).ravel()
print(f"The predictions of section A are one point of this curve: false positive rate {default_point[1] / (default_point[0] + default_point[1]):.4f}, "
      f"true positive rate {default_point[3] / (default_point[2] + default_point[3]):.4f}")

# %% [markdown]
# ### D. ROC curves of different models on the same figure

# %%
def ranking_score(model, rows):
    """A score that is higher for cases the model considers more likely to be malignant."""
    return model.predict_proba(rows)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(rows)

X_train, X_test, _, _ = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)
fitted = {name: model.fit(X_train, y_train) for name, model in make_models().items()}
test_scores = {name: ranking_score(model, X_test) for name, model in fitted.items()}
oof_scores = {name: cross_val_predict(model, X, y, cv=skf, method="predict_proba" if hasattr(model, "predict_proba") else "decision_function")
              for name, model in make_models().items()}
oof_scores = {name: (values[:, 1] if values.ndim == 2 else values) for name, values in oof_scores.items()}

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, title, truth, scored in ((axes[0], "70/30 split, 171 test cases", y_test, test_scores), (axes[1], "5-fold cross-validation, all 569 cases", y, oof_scores)):
    for name, values in scored.items():
        fpr, tpr, _ = roc_curve(truth, values)
        ax.plot(fpr, tpr, lw=1.5, label=f"{name} ({auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], '--', color=(0.6, 0.6, 0.6))
    ax.set_xlim(-0.01, 0.4); ax.set_ylim(0.6, 1.01)
    ax.set_xlabel('False positive rate (1 - specificity)'); ax.set_ylabel('True positive rate (sensitivity)')
    ax.set_title(title + ". Upper left corner of the ROC plane", loc="left", fontsize=10)
    ax.legend(loc="lower right", frameon=False, fontsize=9, title="AUC in brackets")
plt.tight_layout()
plt.show()

# %%
def specificity_at_sensitivity(truth, values, target):
    """Largest specificity that can be had while the sensitivity is at least the target."""
    fpr, tpr, _ = roc_curve(truth, values)
    return float(1 - fpr[tpr >= target].min())

rows = []
for name in make_models():
    rows.append({"model": name, "AUC, 70/30 split": roc_auc_score(y_test, test_scores[name]), "AUC, 5-fold": roc_auc_score(y, oof_scores[name]),
                 "specificity at 95% sensitivity, 5-fold": specificity_at_sensitivity(y, oof_scores[name], 0.95),
                 "specificity at 98% sensitivity, 5-fold": specificity_at_sensitivity(y, oof_scores[name], 0.98),
                 "distinct score values, 5-fold": int(len(np.unique(np.round(oof_scores[name], 6))))})
roc_table = pd.DataFrame(rows).set_index("model").sort_values("AUC, 5-fold", ascending=False)
display(roc_table.round(4))
print("With a sensitivity of 98% at most", int(np.floor(0.02 * y.sum())), "of the", int(y.sum()), "malignant cases may be missed, and with 95% at most", int(np.floor(0.05 * y.sum())), "of them.")

# %% [markdown]
# **Question. Can you plot the ROC curves of different models on the same figure and compare their performance?**
#
# Yes, as above. The left panel uses the 171 test rows of the 70/30 split and the right panel uses out-of-fold scores for all 569 cases. Both panels show the upper left corner of the ROC plane only, because that is where the curves differ.
#
# - **A ROC curve needs a ranking and no probability.** For the SVM the AUC is 0.9853 from `predict_proba` and from `decision_function` alike, so the deprecated `probability=True` is not needed for the curve.
# - **Three models are at the top and cannot be told apart by AUC.** In cross-validation the MLP has 0.9950, logistic regression 0.9947 and the SVM 0.9946. The random forest follows (0.989), then naive Bayes (0.983) and 3-nearest neighbours (0.982). The depth-2 tree is last (0.935).
# - **AUC and accuracy rank the models differently.** 3-nearest neighbours has the fourth best accuracy and the second lowest AUC. Its score is the share of malignant cases among three neighbours, which takes only four values, so it ranks the cases very coarsely. The tree has the same weakness, with four leaves. The random forest is the opposite case. Its accuracy at the 0.5 threshold is modest and its ranking is good.
# - **The single split is too small to rank the leading models.** On the 171 test rows five of the seven AUC values lie between 0.9845 and 0.9877.
# - **An operating point says more than the area.** Suppose at least 98% of the malignant cases have to be found, so that at most 4 of the 212 may be missed. The SVM then still clears 93.6% of the benign cases, logistic regression 92.4%, the MLP 91.0% and the forest 90.5%. Naive Bayes clears 85.2% and the tree 33.9%. 3-nearest neighbours cannot reach 98% without flagging every case. At 95% sensitivity the three leading models clear 98.6 to 99.2%.
#
# The AUC averages over the whole curve. That takes in regions with so many false alarms that nobody would use them for a diagnosis. For a decision I would fix the required sensitivity first and compare the models on the specificity they deliver at that point.

# %% [markdown]
# ## 3. Additional questions
#
# The two additional points of the sheet refer to Assignment 1, a separate piece of group coursework. It compared four specified methods with k-fold cross-validation and applied the same four methods to a regression task. It is not part of this lab and is not reproduced here.
#
# Most of this notebook carries over to a regression task. The folds become plain `KFold` with shuffling, since there are no classes to stratify. The metrics change to mean absolute error, root mean squared error and R². A constant prediction, the mean or the median of the training targets, takes the place of the "always benign" baseline. The rule that every preprocessing step is fitted inside the training folds stays as it is.

# %% [markdown]
# ## 4. Answers to the questions of the sheet
#
# | Question or task in the sheet | Short answer | Section |
# |---|---|---|
# | 5-fold cross-validation of the SVM, mean and standard deviation | Mean 97.36%. The second number of the sheet (0.656%) is the standard error. The standard deviation of the folds is 1.47% | 1A |
# | Other models under k-fold cross-validation | Logistic regression 0.979, SVM 0.976, MLP 0.975, 3-nearest neighbours 0.966, random forest 0.954, naive Bayes 0.932, depth-2 tree 0.919 (ten repeats of 5-fold) | 1C |
# | Cross-validation iterator | `KFold(5)` without shuffling gives folds with 60% down to 23% malignant cases, because the file is ordered. Stratified shuffled folds fix this | 1D |
# | More flexibility, different metrics in each fold | Six metrics per fold. Recall varies from 0.907 to 1.000 across folds | 1D |
# | Confusion matrix and the meaning of each metric | TN 105, FP 2, FN 6, TP 58 on the 70/30 split. Every figure of the report recomputed by hand | 2A |
# | Confusion matrix with k-fold cross-validation | 9 malignant missed and 4 benign flagged out of 569 for the SVM. All seven models miss more malignant cases than they flag benign ones | 2B |
# | ROC curves of different models on the same figure | MLP, logistic regression and SVM share the top (AUC 0.995). At 98% sensitivity they clear 91 to 94% of the benign cases | 2C, 2D |
# | Additional questions | They refer to Assignment 1, which is separate coursework | 3 |
#
# **Weaknesses of the sheet's workflow that this notebook corrects.**
#
# 1. The scaler is fitted on all rows before cross-validation. It is moved inside the folds with a pipeline. The measured effect here is zero.
# 2. The quantity called standard deviation is a standard error.
# 3. `KFold` without shuffling follows the order of the file. Stratified, shuffled folds are used.
# 4. One run of 5-fold cross-validation is reported. Ten repeats show that its mean moves by 0.2 to 0.9 points between shuffles.
# 5. Only accuracy is reported for the folds. Recall, specificity, precision, F1 and AUC are added, with malignant as the positive class.
