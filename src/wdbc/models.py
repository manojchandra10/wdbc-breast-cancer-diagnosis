"""The classifiers of Labs 3 and 4, a k-nearest-neighbour classifier written in NumPy, and the tuning grids.

Every classifier is wrapped in a Pipeline together with its preprocessing.
Cross-validation then refits the scaler, the projection and the feature
selection inside each training fold, so the test fold never shapes them.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config

LAB_MODEL_NAMES = ["Logistic regression", "Gaussian naive Bayes", "k-nearest neighbours", "Support vector machine",
                   "Decision tree", "Random forest", "Multi-layer perceptron"]


class ManualKNN(ClassifierMixin, BaseEstimator):
    """k-nearest neighbours with Euclidean distance, written with NumPy only.

    fit stores the training rows. predict finds, for every new row, the k
    stored rows at the smallest distance and returns the most common class
    among them. Equal distances are broken by the order of the training
    rows and equal votes by the lower class label, as scikit-learn does.
    """

    def __init__(self, n_neighbors=3):
        self.n_neighbors = n_neighbors

    def fit(self, x, y):
        self.x_ = np.asarray(x, dtype=float)
        self.classes_, self.y_index_ = np.unique(np.asarray(y), return_inverse=True)
        return self

    def _neighbour_classes(self, x):
        x = np.asarray(x, dtype=float)
        # Squared distance between every new row and every stored row, from (a - b)^2 = a^2 - 2ab + b^2.
        squared = (x ** 2).sum(axis=1)[:, None] - 2 * x @ self.x_.T + (self.x_ ** 2).sum(axis=1)[None, :]
        nearest = np.argsort(squared, axis=1, kind="stable")[:, :self.n_neighbors]
        return self.y_index_[nearest]

    def predict_proba(self, x):
        votes = self._neighbour_classes(x)
        return np.stack([(votes == index).mean(axis=1) for index in range(len(self.classes_))], axis=1)

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


def lab_estimators(seed=config.RANDOM_STATE):
    """The seven classifiers with the settings of the lab sheets.

    The lab sheet asks the support vector machine for probabilities with
    probability=True. That option is deprecated in scikit-learn 1.9, and the
    replacement named in the deprecation notice is used here. It fits the
    same kind of sigmoid on cross-validated decision values. The tree and
    the forest get a fixed seed so that a rerun gives the same numbers.
    """
    return {
        "Logistic regression": LogisticRegression(),
        "Gaussian naive Bayes": GaussianNB(),
        "k-nearest neighbours": KNeighborsClassifier(n_neighbors=3),
        "Support vector machine": CalibratedClassifierCV(SVC(C=1.0, kernel="rbf", gamma="auto"), ensemble=False),
        "Decision tree": DecisionTreeClassifier(max_depth=2, random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=500, max_leaf_nodes=10, n_jobs=-1, random_state=seed),
        "Multi-layer perceptron": MLPClassifier(random_state=1, max_iter=300),
    }


def scaled(estimator):
    """Standardise every feature to mean 0 and standard deviation 1 inside the training rows, then fit."""
    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


def unscaled(estimator):
    """The estimator on the features in their original units."""
    return Pipeline([("model", estimator)])


def on_components(estimator, n_components):
    """Standardise, project on principal components, then fit. A fraction keeps that share of the variance."""
    return Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=n_components, random_state=config.RANDOM_STATE)),
                     ("model", estimator)])


def on_best_features(estimator, k):
    """Standardise, keep the k features with the largest ANOVA F statistic in the training rows, then fit."""
    return Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=k)), ("model", estimator)])


def on_columns(estimator, columns):
    """Standardise and fit on a fixed list of columns."""
    keep = ColumnTransformer([("keep", "passthrough", list(columns))], verbose_feature_names_out=False)
    return Pipeline([("columns", keep), ("scale", StandardScaler()), ("model", estimator)])


def tuning_spaces(seed=config.RANDOM_STATE):
    """For each classifier, the pipeline to tune and the grid searched inside every training fold."""
    svm = CalibratedClassifierCV(SVC(), ensemble=False)
    return {
        "Logistic regression": (
            Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=5000))]),
            {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]}),
        "Gaussian naive Bayes": (
            Pipeline([("scale", StandardScaler()), ("shape", "passthrough"), ("pca", "passthrough"), ("model", GaussianNB())]),
            {"shape": ["passthrough", PowerTransformer()],
             "pca": ["passthrough", PCA(n_components=5, random_state=seed), PCA(n_components=10, random_state=seed)],
             "model__var_smoothing": [1e-9, 1e-2]}),
        "k-nearest neighbours": (
            Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier())]),
            {"model__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21], "model__weights": ["uniform", "distance"]}),
        "Support vector machine": (
            Pipeline([("scale", StandardScaler()), ("model", svm)]),
            [{"model__estimator__kernel": ["rbf"], "model__estimator__C": [0.1, 1, 10, 100],
              "model__estimator__gamma": [0.001, 0.01, 1 / 30, 0.1]},
             {"model__estimator__kernel": ["linear"], "model__estimator__C": [0.01, 0.1, 1, 10]}]),
        "Decision tree": (
            Pipeline([("model", DecisionTreeClassifier(random_state=seed))]),
            {"model__max_depth": [1, 2, 3, 4, 5, 6, None], "model__min_samples_leaf": [1, 3, 5, 10]}),
        "Random forest": (
            Pipeline([("model", RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=seed))]),
            {"model__max_features": ["sqrt", 0.33], "model__max_leaf_nodes": [10, None]}),
        "Multi-layer perceptron": (
            Pipeline([("scale", StandardScaler()), ("model", MLPClassifier(random_state=1, max_iter=1000))]),
            {"model__hidden_layer_sizes": [(10,), (100,)], "model__alpha": [1e-4, 1e-1, 1.0]}),
    }
