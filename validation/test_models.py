"""Classifiers, pipelines, the NumPy k-nearest-neighbour classifier and the Keras wrapper."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from wdbc import config, data, models


@pytest.fixture(scope="module")
def three_classes():
    x, y = make_classification(n_samples=300, n_features=5, n_informative=4, n_redundant=0, n_classes=3, random_state=0)
    return x[:200], y[:200], x[200:]


@pytest.mark.parametrize("k", [1, 3, 5, 10])
def test_numpy_knn_equals_scikit_learn(three_classes, k):
    x_train, y_train, x_new = three_classes
    mine = models.ManualKNN(k).fit(x_train, y_train)
    theirs = KNeighborsClassifier(n_neighbors=k).fit(x_train, y_train)
    assert np.array_equal(mine.predict(x_new), theirs.predict(x_new))
    assert np.allclose(mine.predict_proba(x_new), theirs.predict_proba(x_new))


def test_lab_estimators_have_the_settings_of_the_sheets():
    estimators = models.lab_estimators()
    assert list(estimators) == models.LAB_MODEL_NAMES and len(estimators) == 7
    assert estimators["k-nearest neighbours"].n_neighbors == 3
    assert estimators["Decision tree"].max_depth == 2
    forest = estimators["Random forest"]
    assert (forest.n_estimators, forest.max_leaf_nodes) == (500, 10)
    network = estimators["Multi-layer perceptron"]
    assert (network.random_state, network.max_iter) == (1, 300)
    machine = estimators["Support vector machine"].estimator
    assert (machine.C, machine.kernel, machine.gamma) == (1.0, "rbf", "auto")


def test_reduction_pipelines_keep_what_was_asked_for(bundled_raw):
    table = data.tidy(bundled_raw)
    x, y = table[config.FEATURES], table["malignant"].to_numpy()
    estimator = models.lab_estimators()["Logistic regression"]
    assert models.on_components(estimator, 3).fit(x, y).named_steps["pca"].n_components_ == 3
    assert models.on_components(estimator, 0.95).fit(x, y).named_steps["pca"].n_components_ == 10
    assert models.on_best_features(estimator, 5).fit(x, y).named_steps["select"].get_support().sum() == 5
    worst = [name for name in config.FEATURES if name.endswith("_worst")]
    fitted = models.on_columns(estimator, worst).fit(x, y)
    assert fitted.named_steps["model"].coef_.shape == (1, 10)


def test_principal_components_by_svd_equal_scikit_learn(bundled_raw):
    x = StandardScaler().fit_transform(data.tidy(bundled_raw)[config.FEATURES])
    _, s, vt = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    by_hand = (x - x.mean(axis=0)) @ vt.T[:, :3]
    library = PCA(n_components=3).fit(x)
    scores = library.transform(x)
    for k in range(3):
        assert np.allclose(by_hand[:, k], scores[:, k]) or np.allclose(by_hand[:, k], -scores[:, k])
    assert np.allclose((s ** 2 / (s ** 2).sum())[:3], library.explained_variance_ratio_)
    assert library.explained_variance_ratio_[:3].sum() == pytest.approx(0.72636, abs=1e-4)


def test_a_tree_does_not_depend_on_the_scale_of_the_features():
    x, y = make_classification(n_samples=300, n_features=6, random_state=1)
    raw = x * [1, 10, 100, 1000, 0.01, 5]
    scaled = StandardScaler().fit_transform(raw)
    a = DecisionTreeClassifier(max_depth=4, random_state=0).fit(raw[:200], y[:200]).predict(raw[200:])
    b = DecisionTreeClassifier(max_depth=4, random_state=0).fit(scaled[:200], y[:200]).predict(scaled[200:])
    assert np.array_equal(a, b)


def test_tuning_grids_cover_all_seven_classifiers():
    spaces = models.tuning_spaces()
    assert list(spaces) == models.LAB_MODEL_NAMES
    for pipeline, grid in spaces.values():
        for part in (grid if isinstance(grid, list) else [grid]):
            assert set(part) <= set(pipeline.get_params())


def test_keras_wrapper_is_repeatable_and_holds_back_a_validation_part():
    pytest.importorskip("tensorflow")
    from wdbc import neural

    x, y = make_classification(n_samples=240, n_features=8, random_state=0)
    x = pd.DataFrame(StandardScaler().fit_transform(x))
    first = neural.KerasMLP(hidden=(8,), epochs=40, patience=5, learning_rate=0.01).fit(x, y)
    second = neural.KerasMLP(hidden=(8,), epochs=40, patience=5, learning_rate=0.01).fit(x, y)
    assert np.allclose(first.predict_proba(x), second.predict_proba(x), atol=1e-6)
    assert first.epochs_run_ <= 40 and 1 <= first.best_epoch_ <= first.epochs_run_ and "val_loss" in first.history_
    probability = first.predict_proba(x)
    assert probability.shape == (240, 2) and np.allclose(probability.sum(axis=1), 1)
    assert (first.predict(x) == y).mean() > 0.8
    fixed = neural.KerasMLP(hidden=(8,), epochs=3, early_stopping=False).fit(x, y)
    assert fixed.epochs_run_ == 3 and "val_loss" not in fixed.history_
