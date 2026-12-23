# Data

The project uses the Breast Cancer Wisconsin (Diagnostic) data set, known as WDBC. It has 569 rows, one per fine needle aspirate of a breast mass, with an ID, the diagnosis (M for malignant, B for benign) and 30 measurements of the cell nuclei seen in a digitised image of the sample.

The data file is not part of this repository. Every stage reads it from `data/raw/WDBC.csv`.

## Two ways to obtain the file

**1. Build it from the copy that ships with scikit-learn.** This needs no download.

```
python data/make_wdbc_csv.py
```

The script writes `data/raw/WDBC.csv` with the column names of the teaching copy used in the labs, so that the stages and the notebooks run on it unchanged. The 30 feature columns and the diagnosis are identical to the teaching copy, value for value and row for row. This was checked when the project was built, and `validation/test_data.py` compares the file in `data/raw/` with the scikit-learn copy on every test run. The scikit-learn copy has no sample IDs, so the ID column holds the row number, and the checksum of the file differs from the one in the table below. No stage uses the ID.

**2. Use the teaching copy.** Place the file `WDBC.csv` from the module page in `data/raw/`. The results in this repository were produced with that copy.

| | |
|---|---|
| File | `WDBC.csv` |
| Size | 125,144 bytes |
| Rows and columns | 569 and 32 |
| SHA-256 | `2ed178e7580ecfe6be9b37ebafbaee930faf4a2acd0e7cac043163c0eba9e9b3` |

## Source and licence

Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B

The data set was donated to the UCI Machine Learning Repository in 1995 and is distributed there under the Creative Commons Attribution 4.0 International licence (CC BY 4.0). The features are described in Street, W. N., Wolberg, W. H. and Mangasarian, O. L. (1993), "Nuclear feature extraction for breast tumor diagnosis".

## Columns

Ten measurements are taken on every nucleus in the image. The file stores three summaries of each measurement over the nuclei of one image, which gives 30 features.

| Measurement | Description in the documentation of the data set |
|---|---|
| radius | mean of distances from the centre to points on the perimeter |
| texture | standard deviation of grey-scale values |
| perimeter | named without a further definition |
| area | named without a further definition |
| smoothness | local variation in radius lengths |
| compactness | perimeter² / area - 1 |
| concavity | severity of concave portions of the contour |
| concave points | number of concave portions of the contour |
| symmetry | named without a further definition |
| fractal dimension | "coastline approximation" - 1 |

The descriptions are those of the documentation that ships with the scikit-learn copy (`load_breast_cancer().DESCR`).

| Suffix | Summary over the nuclei of one image |
|---|---|
| `_mean` | mean |
| `_se` | standard error |
| `_worst` | mean of the three largest values |

Two names in the raw file differ from this pattern. `fractual dimension` is a misspelling and `concave points` contains a space. Stage 1 renames them to `fractal_dimension` and `concave_points`. The notebooks keep the raw names, so that the code of the lab sheets runs unchanged.

## Files written by the stages

`data/processed/` is rebuilt by `python run_all.py` and is not part of the repository. It holds the tidy table with the split into development and test rows (`wdbc.parquet`) and the out-of-fold probabilities of the cross-validated models (`oof_*.npz`).
