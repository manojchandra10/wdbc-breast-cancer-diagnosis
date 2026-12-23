"""Paths and constants used by every stage."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS_RAW = ROOT / "results" / "raw"
RESULTS_FIG = ROOT / "results" / "figures"
RESULTS_MODELS = ROOT / "results" / "models"
RAW_FILE = DATA_RAW / "WDBC.csv"

RANDOM_STATE = 42
N_ROWS = 569
TEST_FRACTION = 0.20            # locked test set, used once in the last stage
CV_FOLDS = 5
CV_REPEATS = 10
INNER_FOLDS = 5                 # folds used inside a training fold to choose settings
NESTED_REPEATS = 4              # repeats of the outer folds in nested cross-validation
POSITIVE_CLASS = "M"            # malignant is coded 1 and treated as the positive class
TARGET_SENSITIVITY = 0.98       # share of malignant cases the final decision rule must catch in development

# The 30 features are ten measurements of the cell nuclei, each summarised three ways.
MEASUREMENTS = ("radius", "texture", "perimeter", "area", "smoothness", "compactness",
                "concavity", "concave_points", "symmetry", "fractal_dimension")
STATISTICS = ("mean", "se", "worst")
FEATURES = [f"{measurement}_{statistic}" for statistic in STATISTICS for measurement in MEASUREMENTS]

# Split used in the lab sheets, kept so that the lab figures can be reproduced.
LAB_SPLIT_SEED = 1
LAB_TEST_FRACTION = 0.30
