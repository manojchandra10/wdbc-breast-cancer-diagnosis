# Breast cancer diagnosis from cell nucleus measurements

A comparison of seven classifiers and a neural network on the Wisconsin diagnostic data (WDBC), with every preprocessing step checked for leaks and every difference reported with an interval. The project grew out of Labs 2 to 6 of the MSc module COMP4139 Machine Learning at the University of Nottingham. The five lab notebooks are completed in full. The questions about validation that they raise are then answered in a seven-stage pipeline with a locked test set.

The data set has 569 cases, 212 of them malignant, and 30 features. It is a small teaching data set on which most classifiers score above 0.95, so the accuracy figures below are ordinary. The contribution is the evaluation. Nothing here is a medical device.

## Result

The final model is a standardised logistic regression. It was chosen by a rule fixed in advance and scored once on 114 cases that had been locked away at the start.

| Locked test set, 114 cases, 42 malignant | Threshold 0.148, set for 98% sensitivity in development | Threshold 0.5 |
|---|---|---|
| Malignant cases missed | 1 of 42 | 3 of 42 |
| Benign cases flagged | 4 of 72 | 1 of 72 |
| Sensitivity (95% interval) | 0.976 (0.877 to 0.996) | 0.929 (0.810 to 0.975) |
| Specificity (95% interval) | 0.944 (0.866 to 0.978) | 0.986 (0.925 to 0.998) |

Area under the ROC curve 0.996 (0.986 to 1.000). Brier score 0.0213, against 0.0214 predicted by nested cross-validation on the development rows.

The intervals are wide because the test set has 42 malignant cases. A sensitivity of 0.976 is one missed case, and the data cannot rule out a true value of 0.88.

![Test set](results/figures/fig07a_test_set.png)

## Findings

**1. No classifier beats logistic regression by a margin that can be measured.** In nested cross-validation the scikit-learn MLP has a slightly lower Brier score (difference -0.0020, 95% interval -0.0074 to +0.0035). The support vector machine, a Keras network and k-nearest neighbours are higher, with intervals that include zero. Naive Bayes, the decision tree and the random forest are worse by their 95% intervals, and after adjustment for six comparisons only the tree remains so. The top of the table is a tie between five models, and the simplest of them was kept. With 455 cases the comparison cannot show whether the five are truly equal.

**2. One 70/30 split cannot rank these classifiers.** Over 200 random splits the accuracy of a classifier has a standard deviation of 1.5 points and a 95% range that is 5.8 points wide. The two best classifiers differ by 0.2 points. Which one comes first depends on the split. The MLP is first in 41% of the splits, logistic regression in 25%, k-nearest neighbours in 16% and the SVM in 14%. Ten repeats of 5-fold cross-validation bring the standard deviation down to 0.1 points.

![Single split](results/figures/fig03a_single_split_spread.png)

**3. The leaks in the lab workflow are real in principle and cannot be measured on these data.** The lab sheets fit the scaler and the PCA on all rows before splitting. Doing the same on the development rows, for four classifiers and three kinds of preprocessing, moves the accuracy by 0.1 points at most, and every interval includes zero. A control experiment shows that the audit can find a leak when there is one. On noise features with shuffled labels, a feature filter fitted before the split gives an AUC of 0.78 where the honest procedure gives 0.50.

**4. Tuning did not help.** Grid search inside the training folds changed no classifier's Brier score by more than its interval. For logistic regression the search picked C = 1, the default, in 16 of 20 folds.

**5. Standardising decides the result for some classifiers.** The SVM goes from 0.664 to 0.969, k-nearest neighbours gains 4.4 points, the MLP 3.6 and logistic regression 2.7. The tree and the forest have the same accuracy in every fold with and without it.

**6. Three principal components, the choice of the Lab 6 sheet, throw information away.** With three components logistic regression loses 2.2 points (interval -4.1 to -0.2), k-nearest neighbours 3.8 and the SVM 3.9. Ten components do as well as all 30 features. The ten `worst` features alone also match all 30.

**7. The network of the Lab 6 sheet trails logistic regression, and a better network only draws level.** With three components and 10 epochs its Brier score is 0.066 against 0.021. A network on all 30 features with early stopping reaches 0.024. Choosing the stopping epoch on the test fold, which the loop of the sheet invites, inflates accuracy by 1.2 points on average.

**8. Single weights of the model should not be read.** Radius, perimeter and area are close to copies of each other, and only 19 of the 30 weights keep their sign in 95% of bootstrap resamples. Importance is therefore reported for groups of features. Shuffling the size features together raises the Brier score by 0.195, and shuffling concavity and concave points together raises it by 0.106.

The full write-up with all tables is in `report/report.md`.

## The lab notebooks

Each notebook runs every block of its lab sheet, does the tasks that the sheet leaves open and answers every question next to the output that supports the answer. Each ends with a table of all questions and short answers.

| Notebook | Lab | Questions and tasks answered | Contents |
|---|---|---|---|
| `notebooks/lab2_feature_analysis.ipynb` | 2. Feature analysis | 17 | Ranges, class balance, outliers, correlation, encoders, normalisation, PCA by SVD and with scikit-learn, six feature selection methods |
| `notebooks/lab3_models_1.ipynb` | 3. Models (1) | 12 | Logistic regression, naive Bayes, k-nearest neighbours (also written in NumPy), SVM, feature subsets, multi-class strategies, tuning |
| `notebooks/lab4_models_2.ipynb` | 4. Models (2) | 10 | Decision tree, random forest, MLP, two kinds of feature importance, overfitting |
| `notebooks/lab5_evaluation.ipynb` | 5. Method evaluation | 8 | K-fold cross-validation, confusion matrix, precision, recall, F1, ROC curves of seven models |
| `notebooks/lab6_keras_mlp.ipynb` | 6. TensorFlow and Keras | 12 | Keras MLP, cross-validation loop, saved models, TensorBoard logs, tuning, `ModelCheckpoint`, `EarlyStopping` |

The notebooks follow the lab sheets, so they work on all 569 rows with the 70/30 split and the raw column names of the sheets. The pipeline below is the stricter treatment of the same questions. Its numbers come from the 455 development rows and therefore differ slightly from those in the notebooks.

## The pipeline

| Stage | Script | Purpose |
|---|---|---|
| 1 | `experiments/01_load_and_check.py` | Load, check and tidy the file. Lock away 20% of the rows as the test set |
| 2 | `experiments/02_eda.py` | Exploratory analysis of the development rows |
| 3 | `experiments/03_validation_design.py` | Spread of a single split, folds in file order, leak audit with a control |
| 4 | `experiments/04_model_comparison.py` | Seven classifiers with the lab settings, standardising, fewer dimensions |
| 5 | `experiments/05_tuning_nested_cv.py` | Tuning with nested cross-validation |
| 6 | `experiments/06_keras_mlp.py` | Keras networks on the same folds |
| 7 | `experiments/07_final_model_and_test.py` | Choice of the model, threshold, the locked test set, importance, errors, saved model |

Every classifier sits in a scikit-learn `Pipeline` with its preprocessing, so the scaler, the PCA and any feature filter are refitted inside each training fold. Comparisons use the same folds for all models (10 repeats of stratified 5-fold, and 20 outer folds for nested cross-validation), the corrected resampled t-test of Nadeau and Bengio for the overlap between folds, and Holm adjustment within each family of tests. Malignant is the positive class. The main score is the Brier score, because the final decision puts a threshold on the predicted probability.

## Running it

```
pip install -r requirements.txt
python data/make_wdbc_csv.py        # builds data/raw/WDBC.csv from the copy inside scikit-learn
python run_all.py                   # seven stages, about 17 minutes on two cores
python run_all.py --notebooks       # also executes the five notebooks, about 11 more minutes
python -m pytest validation -q      # 44 tests, one of which is skipped until the pipeline has run
```

A new case table is scored with the saved model by `python src/wdbc/predict.py cases.csv`.

## Layout

```
data/                README.md, make_wdbc_csv.py (the data file itself is not in the repository)
experiments/         the seven stages
notebooks/           five executed lab notebooks, their sources and the script that builds them
src/wdbc/            config, data, evaluation, models, neural (Keras wrapper), plotting, reporting, predict
validation/          44 pytest tests
results/raw/         every result table as CSV
results/figures/     14 figures
results/models/      final_model.joblib, final_model.json, model_card.md
results/summary_tables.txt   the headline tables of all stages in one file
report/report.md     the full write-up
```

## Limits

- 569 cases from one data set, donated in 1995. The test set has 42 malignant cases, and the 95% interval for the sensitivity spans 12 points.
- The five leading models cannot be separated. A larger data set might separate them.
- 37% of the cases are malignant. On a different mix of cases the probabilities would need recalibration.
- The stage that scores the test set was run again after the first scoring, for changes to figure layout and wording only. Every run gave the same test results, and no modelling choice was changed after the first scoring. The rule, the grid and the target sensitivity are constants in the code.

## Origin

The lab sheets and the teaching copy of the data come from COMP4139 Machine Learning (University of Nottingham, 2025/26). The sheets give starter code and ask questions. The answers in the notebooks, the pipeline, the tests and all results in this repository were produced for this project and do not come from the module's material. The data set is public (see `data/README.md`).
