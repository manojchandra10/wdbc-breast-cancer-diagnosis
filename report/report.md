# Breast cancer diagnosis from cell nucleus measurements

Report on the WDBC project. All numbers are produced by `python run_all.py`, and each can be traced to a CSV file in `results/raw/`. The stage that produced a table is named in each section.

## 1. Summary

The task is to decide from 30 measurements of cell nuclei whether a breast mass is malignant. The data set has 569 cases, 212 of them malignant. Labs 2 to 6 of COMP4139 work through it. Labs 3 and 4 judge each classifier by its accuracy on one 70/30 split, and Labs 5 and 6 add 5-fold cross-validation with folds in file order. This project keeps the seven classifiers and the neural network of those labs and changes the way they are judged.

- 114 cases were locked away before any analysis. All choices were made on the other 455.
- Every preprocessing step is fitted inside the training folds.
- Models are compared on the same 50 folds, with intervals that account for the overlap between folds.
- The final model and its decision threshold were fixed by rules written into the code before the test set was scored.

The outcome is plain. A standardised logistic regression with default settings is as good as anything else that was tried. Four other candidates cannot be told apart from it, and three are worse. Tuning brought no measurable gain for any classifier. On the locked test set the model misses 1 of 42 malignant cases and flags 4 of 72 benign cases at the threshold chosen for sensitivity. Its Brier score there is 0.0213, where nested cross-validation had predicted 0.0214.

The accuracy figures are ordinary for this data set, on which most classifiers score above 0.95. The contribution of the project is the evaluation. It measures how far a single split can mislead, tests the lab workflow for leaks with a control that shows the test works, and reports every comparison with an interval.

The weak points are stated where they arise. The main one is size. With 42 malignant cases in the test set, a sensitivity of 0.976 has a 95% interval from 0.877 to 0.996, and the leading models cannot be ranked.

## 2. Data and checks

*Stage 1, `experiments/01_load_and_check.py`.*

Each row is one fine needle aspirate. Ten measurements are taken on every cell nucleus in a digitised image (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension). The file stores the mean, the standard error and the "worst" value of each measurement, the last being the mean of the three largest values. That gives 30 features.

| Check | Result |
|---|---|
| Rows and feature columns | 569 and 30, as documented |
| Missing values | none |
| Repeated IDs or repeated rows | none |
| Negative values | none |
| Cells where `worst` is below `mean` | none |
| Rows with zero concavity | 13, all benign, kept |
| Rows where `worst` equals `mean` in all ten measurements | 2, kept |

The two rows of the last line would arise if three or fewer nuclei were measured in the image, because the mean of the three largest values then equals the overall mean. The file does not say how many nuclei were measured, so the rows are kept and noted.

Six column names are tidied. `fractual dimension` becomes `fractal_dimension` and `concave points` becomes `concave_points`, for each of the three summaries.

Radius, perimeter and area measure nearly the same thing. Over all rows the median ratio of the perimeter to 2π·radius is 1.03, and that of the area to π·radius² is 0.98.

**The locked test set.** 20% of the rows, stratified by diagnosis, were set aside with a fixed seed.

| | Benign | Malignant | Total | Share malignant |
|---|---:|---:|---:|---:|
| Development | 285 | 170 | 455 | 37.4% |
| Test | 72 | 42 | 114 | 36.8% |

Stages 2 to 6 use the development rows only.

## 3. Exploratory analysis

*Stage 2, `experiments/02_eda.py`, development rows.*

**Scale.** The standard deviations of the features range from 0.0026 (`fractal_dimension_se`) to 582 (`area_worst`), a ratio of about 221,000. Any method that compares raw values across features will see the area columns and little else. Section 5.3 puts a number on this.

**Single features already separate the classes well.** The area under the ROC curve of one feature alone is the probability that a malignant case has a larger value than a benign case. `perimeter_worst` reaches 0.974, and eleven features exceed 0.9. The `worst` summaries separate best (mean AUC 0.863), then the means (0.829), then the standard errors (0.698).

![Single feature separation](../results/figures/fig02a_single_feature_separation.png)

**The "outliers" are the signal.** By the box-plot rule, 135 of the 455 rows (30%) have at least one value beyond a fence. 66% of those rows are malignant, against 25% of the others, and 383 of the 493 high values belong to malignant cases. Deleting them would delete the cases the model is meant to find. No row was removed.

**The 30 features hold much less than 30 pieces of information.** 21 of the 435 pairs have an absolute correlation above 0.9. Radius, perimeter and area, each as mean and as worst, form one cluster of six features. The correlation matrix has a condition number of about 108,000.

![Correlation](../results/figures/fig02c_correlation.png)

**Principal components.** The first component holds 44.6% of the variance and the second 18.6%. Three components hold 72.7% and ten hold 95.2%. The first component alone has an AUC of 0.966, and the second and third have 0.63 and 0.65. PCA does not look at the diagnosis, so the components it drops may still matter for classification. Section 5.4 measures this.

![PCA](../results/figures/fig02d_pca.png)

## 4. Validation design

*Stage 3, `experiments/03_validation_design.py`.*

Three habits of the lab sheets were tested before any model was compared.

### 4.1 One split against repeated cross-validation

Labs 3 and 4 judge each classifier on one 70/30 split. The seven classifiers were scored on 200 different stratified 70/30 splits of the development rows (318 rows to fit, 137 held out).

| Classifier | Mean accuracy | SD over splits | 95% of splits lie in | First in share of splits |
|---|---:|---:|---|---:|
| Multi-layer perceptron | 0.974 | 0.014 | 0.942 to 0.993 | 41% |
| Logistic regression | 0.972 | 0.013 | 0.942 to 0.993 | 25% |
| Support vector machine | 0.967 | 0.014 | 0.941 to 0.986 | 14% |
| k-nearest neighbours | 0.965 | 0.015 | 0.927 to 0.993 | 16% |
| Random forest | 0.953 | 0.016 | 0.920 to 0.978 | 3% |
| Gaussian naive Bayes | 0.939 | 0.020 | 0.891 to 0.971 | 1% |
| Decision tree | 0.920 | 0.023 | 0.861 to 0.956 | 0% |

A single split has a standard deviation of about 1.5 points, which is what the binomial formula gives for 137 held-out cases. The two best classifiers differ by 0.2 points on average. A single split therefore decides the order of the leading classifiers more or less by chance. The mean of one 5-fold cross-validation has a standard deviation of 0.36 points across reshuffles, and the mean of ten repeats about 0.11. All later comparisons use ten repeats of stratified 5-fold cross-validation, 50 folds in all.

![Single split spread](../results/figures/fig03a_single_split_spread.png)

### 4.2 Folds in file order

The Lab 5 sheet uses `KFold(n_splits=5)` without shuffling. The rows of the file are not in random order, so the five test folds of the development rows hold 57%, 44%, 34%, 30% and 22% malignant cases. Stratified folds hold 37.4% each. Stratified, shuffled folds are used throughout.

### 4.3 Leak audit

The lab sheets standardise all rows, and in Lab 6 also run PCA on all rows, before splitting. The test rows then help to define the inputs of the model. The size of this effect was measured for four classifiers and three kinds of preprocessing. Each combination was run twice on the same 50 folds, once with the step fitted on all development rows first and once with the step fitted inside each training fold.

| Step fitted before the split | Largest change in accuracy among the four classifiers | Largest change in Brier score | Intervals that exclude zero |
|---|---:|---:|---:|
| Scaling | 0.04 points | 0.0003 | 0 of 8 |
| Scaling and 3 principal components | 0.11 points | 0.0015 | 0 of 8 |
| Scaling and the 5 best features by F test | 0.11 points | 0.0008 | 0 of 8 |

The largest change is a tenth of a point, and none of the 24 intervals excludes zero. On these data the leak cannot be measured.

The fitted steps hardly depend on which fold is left out, and that explains the result. Across the 50 training folds the mean of a feature moves by at most 0.07 standard deviations from its value on all development rows. The first three principal directions keep a cosine above 0.97 with those of all rows. The filter keeps the same five features in 42 of the 50 folds and four of the five in the other 8. The standard deviation of a feature is less stable. In a typical fold the least stable feature changes its standard deviation by 8%, and the largest change is 28% (`concavity_se`, in one fold). Even that leaves no trace in the scores.

A null result of this kind is worth little if the audit could not detect a leak at all. A control experiment answers this. 2,000 noise features were generated and the labels shuffled, so that there is nothing to learn, and the 20 "best" features were selected by F test. Over 20 independent data sets, selection before the split gives a mean AUC of 0.776. Selection inside the folds gives 0.499 (95% interval 0.479 to 0.519). The difference is 0.277 (0.259 to 0.294). The audit finds the leak when there is one.

![Leak audit](../results/figures/fig03b_leak_audit.png)

The conclusion for the labs is that their accuracy figures are not inflated by this shortcut. The pipeline form is still used everywhere, because it costs nothing and stays correct when the data or the steps change.

## 5. Comparison of the lab classifiers

*Stage 4, `experiments/04_model_comparison.py`. Settings as in the lab sheets, standardised features, 50 folds.*

### 5.1 Scores

Malignant is the positive class. The Brier score is the mean squared difference between the predicted probability and the outcome, and lower is better.

| Classifier | Accuracy | Sensitivity | Specificity | ROC AUC | Brier | Malignant missed per repeat (of 170) |
|---|---:|---:|---:|---:|---:|---:|
| Always benign | 0.626 | 0.000 | 1.000 | 0.500 | 0.234 | 170.0 |
| Logistic regression on the single best feature | 0.901 | 0.842 | 0.936 | 0.958 | 0.073 | 26.9 |
| Multi-layer perceptron | 0.976 | 0.959 | 0.986 | 0.995 | 0.019 | 6.9 |
| Logistic regression | 0.972 | 0.949 | 0.986 | 0.994 | 0.021 | 8.6 |
| Support vector machine | 0.969 | 0.956 | 0.976 | 0.994 | 0.024 | 7.5 |
| k-nearest neighbours | 0.970 | 0.932 | 0.992 | 0.979 | 0.030 | 11.5 |
| Random forest | 0.955 | 0.929 | 0.971 | 0.988 | 0.036 | 12.1 |
| Gaussian naive Bayes | 0.935 | 0.904 | 0.954 | 0.984 | 0.061 | 16.3 |
| Decision tree | 0.920 | 0.888 | 0.940 | 0.927 | 0.069 | 19.0 |

One feature with a logistic curve already reaches 0.90. The other 29 features are worth about 7 points of accuracy.

Every classifier has a higher specificity than sensitivity. At the 0.5 threshold they all clear benign cases more reliably than they find malignant ones, which is the wrong way round for this task. Section 8 deals with it through the threshold.

![Model comparison](../results/figures/fig04a_model_comparison.png)

### 5.2 Paired tests against logistic regression

Differences in Brier score from logistic regression on the same folds, with the corrected resampled t-test and Holm adjustment over the six comparisons.

| Classifier | Difference in Brier | 95% interval | Holm-adjusted p |
|---|---:|---|---:|
| Multi-layer perceptron | -0.0020 | -0.0075 to +0.0035 | 0.92 |
| Support vector machine | +0.0029 | -0.0048 to +0.0106 | 0.92 |
| k-nearest neighbours | +0.0085 | -0.0019 to +0.0190 | 0.32 |
| Random forest | +0.0149 | +0.0043 to +0.0255 | 0.027 |
| Gaussian naive Bayes | +0.0394 | +0.0144 to +0.0643 | 0.013 |
| Decision tree | +0.0479 | +0.0293 to +0.0664 | <0.001 |

The forest, naive Bayes and the tree are worse than logistic regression. The MLP, the SVM and k-nearest neighbours cannot be told apart from it. For accuracy only the tree is worse after adjustment (-5.2 points, adjusted p = 0.0006).

### 5.3 Standardising

Each classifier was run on the original units and on standardised features, with the scaler fitted inside the folds.

| Classifier | Accuracy, original units | Accuracy, standardised | Gain in points (95% interval) |
|---|---:|---:|---|
| Support vector machine | 0.664 | 0.969 | +30.4 (+25.0 to +35.8) |
| k-nearest neighbours | 0.925 | 0.970 | +4.4 (+1.5 to +7.4) |
| Multi-layer perceptron | 0.940 | 0.976 | +3.6 (+1.2 to +6.1) |
| Logistic regression | 0.945 | 0.972 | +2.7 (+0.5 to +4.8) |
| Gaussian naive Bayes | 0.940 | 0.935 | -0.4 (-1.9 to +1.0) |
| Decision tree | 0.920 | 0.920 | none |
| Random forest | 0.955 | 0.955 | none |

The SVM with `gamma='auto'` scores 0.664 on the original units, close to the 0.626 of always answering benign. `gamma='auto'` is 1/30, and the kernel of two cases is exp(-gamma × squared distance). On the original units the median squared distance between two cases is about 212,000, and 99.4% of it comes from the three area columns. The kernel is below 0.000001 for 99.5% of the pairs, so almost every case is unlike every other and the machine has little to work with. On standardised features the median squared distance is 40 and the median kernel value 0.26.

Logistic regression uses up its default limit of 100 iterations in all 50 folds on the original units. Run to convergence it reaches 0.950, still below the 0.972 on standardised features, because the penalty acts unevenly on features of different scale. The tree and the forest have the same accuracy in every fold on both versions of the features.

![Standardising](../results/figures/fig04b_effect_of_standardising.png)

### 5.4 Fewer dimensions

Labs 3 and 6 reduce the 30 features, by keeping the best features or the leading principal components. Both were tried for the four classifiers of Lab 3, with the reduction fitted inside the folds.

| Classifier | 3 components | 10 components | 10 best features by F test | All 30 |
|---|---:|---:|---:|---:|
| Logistic regression | 0.950 | 0.976 | 0.947 | 0.972 |
| k-nearest neighbours | 0.931 | 0.968 | 0.933 | 0.970 |
| Support vector machine | 0.929 | 0.961 | 0.942 | 0.969 |
| Gaussian naive Bayes | 0.919 | 0.916 | 0.940 | 0.935 |

- **Three components, the choice of the Lab 6 sheet, lose information.** Against all 30 features logistic regression loses 2.2 points (interval -4.1 to -0.2), k-nearest neighbours 3.8 (-5.9 to -1.8) and the SVM 3.9 (-6.0 to -1.9).
- **Ten components are enough.** For logistic regression, k-nearest neighbours and the SVM the difference from all 30 features is inside the interval. Ten is also the number that keeps 95% of the variance in every fold.
- **The F-test filter loses where ten principal components do not.** With the ten best features k-nearest neighbours loses 3.7 points (-5.9 to -1.5) and the SVM 2.6 (-4.9 to -0.4). Logistic regression loses 2.5 points, with an interval that reaches zero (-5.2 to +0.2). The filter ranks features one at a time. Its ten features on the development rows are radius, perimeter, area, concavity and concave points, each as mean and as worst. Texture is left out, although shuffling the texture columns costs the final model as much as shuffling the area columns (section 9).
- **Naive Bayes is the exception.** It does about as well on ten filtered features as on all 30 (+0.5 points, interval -1.6 to +2.5). On principal components it scores lower (-1.6 points with three and -1.9 with ten), with intervals that reach zero.

![Fewer dimensions](../results/figures/fig04c_fewer_dimensions.png)

### 5.5 Kinds of summary

Logistic regression on one kind of summary at a time shows where the information sits.

| Features | Accuracy | Brier | Difference in Brier from all 30 (95% interval) |
|---|---:|---:|---|
| `worst` only (10) | 0.974 | 0.0215 | +0.0003 (-0.0055 to +0.0061) |
| `mean` and `worst` (20) | 0.972 | 0.0223 | +0.0011 (-0.0047 to +0.0068) |
| `mean` only (10) | 0.937 | 0.0444 | +0.0232 (+0.0134 to +0.0330) |
| `se` only (10) | 0.860 | 0.0994 | +0.0782 (+0.0590 to +0.0974) |

The ten `worst` features do as well as all 30. This is a finding about these data and was not used to change the final model, which keeps all 30 features as the selection rule of section 8 prescribes.

## 6. Tuning with nested cross-validation

*Stage 5, `experiments/05_tuning_nested_cv.py`. 20 outer folds (4 repeats of 5-fold), grid search with 5 inner folds, selection by Brier score.*

| Classifier | Brier, lab settings | Brier, tuned | Change (95% interval) | Settings chosen most often |
|---|---:|---:|---|---|
| Multi-layer perceptron | 0.0181 | 0.0194 | +0.0013 (-0.0045 to +0.0072) | alpha = 1, 100 units (7 of 20 folds) |
| Logistic regression | 0.0208 | 0.0214 | +0.0006 (-0.0011 to +0.0022) | C = 1 (16 of 20) |
| Support vector machine | 0.0247 | 0.0230 | -0.0017 (-0.0081 to +0.0046) | RBF, C = 10, gamma = 0.01 (11 of 20) |
| k-nearest neighbours | 0.0297 | 0.0320 | +0.0023 (-0.0036 to +0.0081) | k = 7, distance weights (6 of 20) |
| Random forest | 0.0367 | 0.0357 | -0.0010 (-0.0035 to +0.0014) | sqrt features, no leaf limit (14 of 20) |
| Gaussian naive Bayes | 0.0620 | 0.0426 | -0.0194 (-0.0465 to +0.0077) | power transform and 10 components (9 of 20) |
| Decision tree | 0.0680 | 0.0635 | -0.0045 (-0.0198 to +0.0108) | depth 2, 10 rows per leaf (3 of 20) |

**Tuning changed nothing that can be measured.** No interval excludes zero. For three classifiers the tuned version is slightly worse than the lab settings, which is what choosing among noisy alternatives looks like. The largest change is for naive Bayes, where a power transform and decorrelation by PCA address its two weak assumptions, and even that interval includes zero.

**The score that picks the settings flatters them.** The Brier score of the chosen settings in the inner folds is lower than the score of the same settings on the outer folds by 10% for the tree, 9% for the SVM and 5% for naive Bayes and k-nearest neighbours. For logistic regression, with a single hyperparameter and a flat optimum, the two agree. A tuned score reported from the same folds that did the tuning would carry this bias.

**The tree's settings are unstable.** Eleven different settings were chosen across the 20 folds, and the most frequent one only three times.

![Tuning](../results/figures/fig05a_effect_of_tuning.png)

Against tuned logistic regression the picture of section 5.2 repeats.

| Classifier | Difference in Brier | 95% interval | p | Holm-adjusted p |
|---|---:|---|---:|---:|
| Multi-layer perceptron | -0.0020 | -0.0074 to +0.0035 | 0.46 | 0.93 |
| Support vector machine | +0.0016 | -0.0068 to +0.0100 | 0.69 | 0.93 |
| k-nearest neighbours | +0.0106 | -0.0012 to +0.0225 | 0.076 | 0.23 |
| Random forest | +0.0143 | +0.0025 to +0.0262 | 0.020 | 0.081 |
| Gaussian naive Bayes | +0.0212 | +0.0053 to +0.0372 | 0.012 | 0.059 |
| Decision tree | +0.0421 | +0.0195 to +0.0648 | <0.001 | 0.006 |

The unadjusted intervals of the forest, naive Bayes and the tree exclude zero. After Holm adjustment over the six comparisons only the tree stays below 0.05. With 20 outer folds this comparison has less power than the one of section 5.2, which used 50.

## 7. Keras networks

*Stage 6, `experiments/06_keras_mlp.py`. Same 20 outer folds as stage 5.*

The Lab 6 sheet builds a network with 3 principal components as inputs, 10 hidden units and SGD, and trains it for 10 epochs per fold. Here the network sits in a pipeline behind the scaler and a new network is built in every fold. Where early stopping is used, the stopping epoch is chosen on a validation part of the training rows.

| Network | Accuracy | Brier | Difference in Brier from tuned logistic regression (95% interval) |
|---|---:|---:|---|
| Lab 6 network, 10 epochs | 0.940 | 0.0660 | +0.0446 (+0.0344 to +0.0548) |
| Lab 6 network, 50 epochs | 0.946 | 0.0385 | +0.0171 (+0.0054 to +0.0289) |
| Same inputs, Adam with early stopping | 0.950 | 0.0376 | +0.0162 (+0.0010 to +0.0315) |
| All 30 features, 16 units, Adam with early stopping | 0.968 | 0.0237 | +0.0024 (-0.0081 to +0.0129) |
| Tuned logistic regression | 0.971 | 0.0214 | reference |

The network of the sheet is held back twice. Ten epochs end the training while the loss is still falling, and three components leave out information that the classifiers need (section 5.4). With all 30 features and early stopping the network draws level with logistic regression and does not pass it. It has 513 weights where logistic regression has 31.

A sweep over five network sizes on the five folds of the first repeat gave Brier scores between 0.018 and 0.025, for 4 to 64 units, two hidden layers and an L2 penalty. That sweep is exploratory, since each setting was scored on five folds only, and it was not used to choose anything.

![Keras against logistic regression](../results/figures/fig06a_keras_against_logistic_regression.png)

**Choosing the epoch on the test fold.** The loop of the sheet passes the test fold as validation data. If a callback then picks the best epoch, the reported score is chosen on the test rows. On ten folds, a network scored at the best epoch of its own test fold reaches 0.9835. The same network scored at the epoch with the lowest loss on a validation part of the training rows reaches 0.9714. The first figure can never be lower than the second, so no test is needed. The inflation is 1.2 points on average, about one case in a fold of 91. It is present in 7 of the 10 folds and reaches four cases in one of them.

The same table holds a caution about early stopping. Scored at the last of the 60 epochs, the networks reach 0.9736, slightly above the epoch chosen on the validation part. On these folds the choice of epoch brought no gain in accuracy.

![Choosing the epoch](../results/figures/fig06b_choosing_the_epoch.png)

## 8. Final model and locked test set

*Stage 7, `experiments/07_final_model_and_test.py`.*

### 8.1 Choice of the model

The rule was fixed before the test rows were scored. Logistic regression is the default, as the simplest of the candidates. Another classifier replaces it only if its Brier score in nested cross-validation is lower and the 95% interval of the difference excludes zero.

No candidate meets the rule. Four candidates have intervals that include zero (the MLP, the SVM, k-nearest neighbours and the Keras network), and three have intervals that lie above zero (naive Bayes, the tree and the forest). The final model is the standardised logistic regression. A search over C on all development rows chose C = 1, the default.

This is a weak result in one respect and it should be read as such. The data do not show that logistic regression is the best of these models. They show that nothing better can be found with 455 cases, and in that situation the simplest model was kept.

### 8.2 Decision threshold

At the 0.5 threshold, nested cross-validation has logistic regression missing 8.25 of 170 malignant cases per repeat (sensitivity 0.951). A missed cancer costs more than a false alarm, so the threshold was lowered by a rule set in advance. It is the highest threshold at which at least 98% of the malignant cases have an out-of-fold probability at or above it.

| On 1,820 out-of-fold predictions of the development rows | Threshold | Sensitivity | Specificity | Malignant missed per repeat | Benign flagged per repeat |
|---|---:|---:|---:|---:|---:|
| Default | 0.500 | 0.951 | 0.983 | 8.25 | 4.75 |
| Chosen for 98% sensitivity | 0.148 | 0.981 | 0.932 | 3.25 | 19.25 |

The price of finding five more malignant cases per 455 is about fifteen more false alarms. The value of 98% is a choice made for this project and has no clinical authority.

### 8.3 Calibration

A threshold on a probability only makes sense if the probabilities mean what they say. In the out-of-fold predictions they mostly do.

| Band of predicted probability | Predictions | Mean predicted | Share malignant |
|---|---:|---:|---:|
| 0 to 0.05 | 962 | 0.006 | 0.005 |
| 0.05 to 0.25 | 152 | 0.113 | 0.099 |
| 0.25 to 0.75 | 79 | 0.488 | 0.468 |
| 0.75 to 0.95 | 60 | 0.895 | 0.967 |
| 0.95 to 1 | 567 | 0.997 | 0.996 |

84% of the predictions are below 0.05 or above 0.95, so the model is undecided about few cases. In four of the five bands the mean prediction is within about two points of the observed share. In the band from 0.75 to 0.95 the model is too cautious (0.895 predicted, 0.967 observed, on 60 predictions).

### 8.4 The test set

The 114 locked cases were scored once the model, C and the threshold were fixed.

| | Threshold 0.148 | Threshold 0.5 |
|---|---|---|
| Malignant found | 41 of 42 | 39 of 42 |
| Malignant missed | 1 | 3 |
| Benign cleared | 68 of 72 | 71 of 72 |
| Benign flagged | 4 | 1 |
| Sensitivity (95% Wilson interval) | 0.976 (0.877 to 0.996) | 0.929 (0.810 to 0.975) |
| Specificity (95% Wilson interval) | 0.944 (0.866 to 0.978) | 0.986 (0.925 to 0.998) |
| Accuracy (95% Wilson interval) | 0.956 (0.901 to 0.981) | 0.965 (0.913 to 0.986) |

Area under the ROC curve 0.996 (bootstrap interval 0.986 to 1.000). Brier score 0.0213 (0.0067 to 0.0422).

Nested cross-validation had predicted this closely.

| At threshold 0.5 | Nested cross-validation, mean | Range over the 20 folds | Test set |
|---|---:|---|---:|
| Accuracy | 0.971 | 0.934 to 0.989 | 0.965 |
| Sensitivity | 0.951 | 0.853 to 1.000 | 0.929 |
| Specificity | 0.983 | 0.965 to 1.000 | 0.986 |
| ROC AUC | 0.994 | 0.983 to 1.000 | 0.996 |
| Brier | 0.0214 | 0.0095 to 0.0371 | 0.0213 |

The lowered threshold did on the test set what it did in development. It caught two of the three malignant cases that the 0.5 threshold missed, at the price of three more false alarms. The one case it still misses has a predicted probability of 0.06, far below either threshold.

![Test set](../results/figures/fig07a_test_set.png)

### 8.5 The other candidates on the test set

For the record, every candidate was also tuned on the development rows and scored on the test set at the 0.5 threshold. This played no part in the choice.

| Candidate | Errors of 114 | Malignant missed | Benign flagged | Brier |
|---|---:|---:|---:|---:|
| Keras network on all 30 features | 2 | 2 | 0 | 0.0151 |
| Multi-layer perceptron | 2 | 2 | 0 | 0.0183 |
| Support vector machine | 2 | 2 | 0 | 0.0203 |
| Random forest | 3 | 3 | 0 | 0.0332 |
| Logistic regression (final model) | 4 | 3 | 1 | 0.0213 |
| Gaussian naive Bayes | 4 | 3 | 1 | 0.0275 |
| k-nearest neighbours | 7 | 6 | 1 | 0.0398 |
| Decision tree | 10 | 8 | 2 | 0.0803 |

Three candidates made 2 errors where the final model made 4. Two cases out of 114 are weak evidence. The comparison on the 455 development rows, with four times as many cases, found no measurable difference between these models (section 6), and picking the winner from this table would be choosing on the test set. The table is shown so that the reader can see the result that the rule did not select.

## 9. Features the model relies on

*Stage 7.*

**Importance is reported for groups.** With near-duplicate features, shuffling one column tells little, because its copies stand in for it. Columns were therefore shuffled in groups on held-out folds and the rise in Brier score recorded.

| Group shuffled together | Features | Rise in Brier score | Fall in accuracy |
|---|---:|---:|---:|
| The ten `worst` summaries | 10 | 0.219 | 25.8 points |
| Radius, perimeter and area | 9 | 0.195 | 22.9 points |
| Concavity and concave points | 6 | 0.106 | 13.4 points |
| The ten means | 10 | 0.057 | 7.4 points |
| The ten standard errors | 10 | 0.036 | 4.4 points |
| Texture | 3 | 0.029 | 3.8 points |
| Compactness, symmetry, smoothness, fractal dimension | 3 each | 0.003 to 0.008 | 0.3 to 0.9 points |

Size comes first, the irregularity of the outline second and texture third. The other four measurements add little.

**Single weights are unstable.** The model has 30 weights on standardised features, 9 of them negative. Over 200 bootstrap resamples of the development rows, 19 of the 30 weights keep their sign in at least 95% of resamples. The four largest weights (`texture_worst`, `radius_se`, `symmetry_worst`, `concave_points_mean`) keep theirs in every resample.

A negative weight is a correction given the other features. It does not mean that a larger value of that measurement lowers the risk. `compactness_se` shows this. Taken alone it is higher in malignant cases (AUC 0.72 in the table of stage 2), yet its weight in the model is -0.91 and negative in every resample.

![Importance](../results/figures/fig07b_importance.png)

## 10. Errors

*Stage 7, development rows, threshold 0.5, four repeats of nested cross-validation.*

436 of the 455 cases are never misclassified, 11 are misclassified in some repeats and 8 in every repeat. Of those 8, six are malignant cases missed and two are benign cases flagged. Seven of the 8 are also misclassified in every repeat by at least one other tuned classifier, and three by all six. These cases are hard for every method, and a different model would rescue few of them.

The six persistent misses look benign on the features the model relies on. Their mean standardised `radius_worst` is -0.15 and their mean `concave_points_worst` is -0.07. The other malignant cases average +1.05 and +1.06, and the benign cases about -0.6. The nuclei of these six cases are much smaller and more regular in outline than those of the other malignant cases. The two benign cases that are flagged in every repeat have a high `texture_worst` (+1.67 on average, against -0.37 for the other benign cases). Two cases are too few to read more into this.

## 11. Learning curve

*Stage 7.*

| Training rows | 36 | 72 | 127 | 182 | 273 | 364 |
|---|---:|---:|---:|---:|---:|---:|
| Held-out Brier score | 0.108 | 0.033 | 0.030 | 0.026 | 0.023 | 0.021 |
| Held-out accuracy | 0.846 | 0.955 | 0.962 | 0.966 | 0.973 | 0.972 |

Accuracy levels off near 270 rows. The Brier score is still falling slowly at 364 rows, so more data would probably sharpen the probabilities a little. More data would do more for the evaluation than for the model, since the intervals of section 8.4 are the larger limitation.

## 12. Limits

- **Size.** The test set has 42 malignant cases. One missed case is 2.4 points of sensitivity, and the 95% interval for the sensitivity spans 12 points.
- **No ranking of the leading models.** Logistic regression, the two neural networks, the SVM and k-nearest neighbours cannot be separated on these data. The choice between them rests on simplicity.
- **One source.** All cases come from one data set, built by one group of authors with one procedure for measuring the nuclei and donated in 1995. Nothing here says how the model would do on data collected elsewhere.
- **Class mix.** 37% of the cases are malignant. On a different mix the probabilities, and with them the threshold, would have to be recalibrated.
- **The threshold target is a choice.** 98% was set for the project. A real application would derive it from the costs of the two errors.
- **Runs of the last stage.** The test set was first scored once the model, C and the threshold were fixed. The stage was run again later for changes to figure layout and wording only, and the whole pipeline was then run once more from scratch. Every run gave the same test results. No modelling choice was changed after the first scoring. The selection rule, the grid for C and the target sensitivity are constants in the code.
- **No clinical use.** This is a study of method on a public teaching data set, and the model is not a medical device.

## 13. The lab workflow, point by point

| Habit of the lab sheets | Treatment here | Measured effect on these data |
|---|---|---|
| Scaler fitted on all rows before splitting (Labs 3 to 6) | Fitted inside the folds | At most 0.04 points of accuracy, too small to measure |
| PCA fitted on all rows (Lab 6) | Fitted inside the folds | At most 0.11 points, too small to measure |
| One 70/30 split (Labs 3 and 4) | Ten repeats of 5-fold | A single split has an SD of 1.5 points, ten repeats 0.1 |
| `KFold` in file order (Labs 5 and 6) | Stratified, shuffled folds | Test folds with 57% down to 22% malignant |
| "Standard deviation" printed as SD/√5 (Lab 5) | Named as a standard error | The SD of the folds is √5 = 2.2 times larger |
| Accuracy only (Labs 3 and 4) | Brier, AUC, sensitivity, specificity | Every classifier is weaker on the malignant class |
| Three principal components as inputs (Lab 6) | All 30 features | 2.2 to 3.9 points of accuracy lost with three |
| One model object reused across folds (Lab 6) | New model in every fold | The reload resets plain SGD and does not reset Adam (notebook of Lab 6) |
| Test fold passed as validation data (Lab 6) | Validation part cut from the training rows | 1.2 points of inflation if the epoch is chosen there |
| 10 epochs (Lab 6) | Early stopping on validation loss | Brier 0.066 at 10 epochs, 0.039 at 50 |

## 14. Reproduction

```
pip install -r requirements.txt
python data/make_wdbc_csv.py
python run_all.py --notebooks
python -m pytest validation -q
```

Seeds are fixed, and the Keras wrapper sets its seed before every fit. Versions are pinned in `requirements.txt` and recorded in `results/summary/00_environment.txt`. Run times are given in the README.
