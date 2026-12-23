# Model card. Logistic regression for WDBC diagnosis

**Purpose.** A worked example of a complete, checked modelling pipeline on a public teaching data set. The model is not a medical device and must not be used for diagnosis.

**Data.** Breast Cancer Wisconsin (Diagnostic), 569 fine needle aspirates described by 30 measurements of cell nuclei. 455 rows were used for development and 114 were locked away for one final test.

**Model.** Standardisation followed by L2-penalised logistic regression with C = 1. Inputs are the 30 features in the order given in `final_model.json`.

**Decision rule.** A case is flagged as malignant when its predicted probability is at least 0.148. The threshold was set on out-of-fold predictions of the development rows so that at least 98% of malignant cases are flagged.

**Performance on the locked test set (114 cases, 42 malignant), scored once.**

| | At the chosen threshold | At 0.5 |
|---|---|---|
| Malignant cases missed | 1 of 42 | 3 of 42 |
| Benign cases flagged | 4 of 72 | 1 of 72 |
| Sensitivity (95% interval) | 0.976 (0.877 to 0.996) | 0.929 (0.810 to 0.975) |
| Specificity (95% interval) | 0.944 (0.866 to 0.978) | 0.986 (0.925 to 0.998) |

Area under the ROC curve 0.996 (0.986 to 1.000). Brier score 0.0213.

**Limits.**

- The test set has 42 malignant cases, so the sensitivity is known only to within the interval shown.
- All cases come from one data set, built by one group of authors with one procedure for measuring the nuclei and donated in 1995. Nothing is known about performance on data collected elsewhere.
- 37% of the cases in the data are malignant. With a different mix of cases the predicted probabilities would need recalibration.
- Several features are near-duplicates of each other. Single weights of the model are therefore unstable and should not be read as effects of single measurements.

**Reproduction.** `python run_all.py` rebuilds the model. Versions used are scikit-learn 1.9.1 and the packages pinned in `requirements.txt`. SHA-256 of the raw data file 2ed178e7580ecfe6be9b37ebafbaee930faf4a2acd0e7cac043163c0eba9e9b3.
