"""Checks on the real outputs. They are skipped when the stages have not been run."""
import json

import numpy as np
import pandas as pd
import pytest

from wdbc import config, data, predict

RAW = config.RESULTS_RAW
NOTEBOOKS = config.ROOT / "notebooks"
needs_results = pytest.mark.skipif(not (RAW / "07_test_scores.csv").exists(), reason="run python run_all.py first")
needs_processed = pytest.mark.skipif(not (config.DATA_PROCESSED / "wdbc.parquet").exists(), reason="data/processed is rebuilt by python run_all.py and is not shipped")


@needs_results
def test_test_set_counts_add_up():
    confusion = pd.read_csv(RAW / "07_test_confusion.csv", index_col=0)
    assert (confusion.sum(axis=1) == 114).all()
    assert (confusion["tp"] + confusion["fn"] == 42).all() and (confusion["tn"] + confusion["fp"] == 72).all()
    scores = pd.read_csv(RAW / "07_test_scores.csv").set_index("score")
    assert scores.loc["sensitivity", "value_chosen_threshold"] == pytest.approx(confusion.iloc[0]["tp"] / 42)
    assert scores.loc["sensitivity", "ci_low_chosen_threshold"] < scores.loc["sensitivity", "value_chosen_threshold"] < scores.loc["sensitivity", "ci_high_chosen_threshold"]


@needs_results
def test_the_threshold_meets_its_target_on_the_development_rows():
    points = pd.read_csv(RAW / "07_thresholds_on_development_rows.csv")
    assert points.iloc[1]["sensitivity"] >= config.TARGET_SENSITIVITY
    assert points.iloc[1]["threshold"] < 0.5 and points.iloc[1]["specificity"] < points.iloc[0]["specificity"]


@needs_results
def test_the_final_choice_follows_the_stated_rule():
    selection = pd.read_csv(RAW / "07_model_selection.csv")
    assert len(selection) == 7 and not selection["beats_logistic_regression"].any()
    facts = json.loads((config.RESULTS_MODELS / "final_model.json").read_text())
    assert facts["model"].endswith("LogisticRegression") and facts["features"] == config.FEATURES


@needs_results
def test_every_classifier_is_scored_on_the_same_fifty_folds():
    scores = pd.read_csv(RAW / "04_cv_fold_scores.csv")
    assert (scores.groupby("model").size() == config.CV_FOLDS * config.CV_REPEATS).all()
    assert scores.groupby("model")["n_test"].apply(lambda s: s.iloc[:config.CV_FOLDS].sum()).eq(455).all()
    nested = pd.read_csv(RAW / "05_nested_cv_fold_scores.csv")
    assert (nested.groupby("model").size() == config.CV_FOLDS * config.NESTED_REPEATS).all()


@needs_results
def test_baselines_are_below_the_classifiers():
    summary = pd.read_csv(RAW / "04_cv_summary.csv", index_col=0)
    assert summary.loc["Always benign", "accuracy"] == pytest.approx(285 / 455, abs=1e-3)
    assert summary.loc["Always benign", "brier"] > summary.loc["Logistic regression on the single best feature", "brier"] > summary.loc["Logistic regression", "brier"]


@needs_results
def test_the_control_experiment_detects_a_leak_and_clears_the_honest_procedure():
    control = pd.read_csv(RAW / "03_leak_control.csv", index_col=0)
    assert control.loc["filter fitted on all rows before splitting", "roc_auc"] > 0.7
    assert 0.47 < control.loc["filter fitted inside each training fold", "roc_auc"] < 0.53


@needs_results
def test_the_model_card_quotes_the_numbers_of_the_tables():
    confusion = pd.read_csv(RAW / "07_test_confusion.csv", index_col=0)
    card = (config.RESULTS_MODELS / "model_card.md").read_text()
    assert f"| Malignant cases missed | {confusion.iloc[0]['fn']} of 42 | {confusion.iloc[1]['fn']} of 42 |" in card
    assert f"| Benign cases flagged | {confusion.iloc[0]['fp']} of 72 | {confusion.iloc[1]['fp']} of 72 |" in card


@needs_results
def test_the_readme_quotes_the_numbers_of_the_tables():
    confusion = pd.read_csv(RAW / "07_test_confusion.csv", index_col=0)
    readme = (config.ROOT / "README.md").read_text()
    assert f"| Malignant cases missed | {confusion.iloc[0]['fn']} of 42 | {confusion.iloc[1]['fn']} of 42 |" in readme
    assert f"| Benign cases flagged | {confusion.iloc[0]['fp']} of 72 | {confusion.iloc[1]['fp']} of 72 |" in readme
    scores = pd.read_csv(RAW / "07_test_scores.csv").set_index("score")
    assert f"Brier score {scores.loc['brier', 'value_at_0.5']:.4f}" in readme


@needs_results
def test_the_fitted_preprocessing_hardly_depends_on_the_fold_left_out():
    by_fold = pd.read_csv(RAW / "03_leak_stability_by_fold.csv")
    assert len(by_fold) == config.CV_FOLDS * config.CV_REPEATS
    assert by_fold["largest_shift_of_a_feature_mean_in_sd"].max() < 0.1
    assert by_fold[["cosine_of_component_1", "cosine_of_component_2", "cosine_of_component_3"]].min().min() > 0.95
    assert by_fold["features_shared_with_the_filter_on_all_rows"].min() >= 4


@needs_results
@needs_processed
def test_the_saved_model_reproduces_the_test_predictions():
    _, _, x_test, y_test = data.development_and_test()
    saved = pd.read_csv(RAW / "07_test_predictions.csv")
    scored = predict.score(x_test)
    assert np.allclose(scored["probability_malignant"], saved["probability_malignant"])
    assert (scored["flagged_as_malignant"] == saved["flagged_at_chosen_threshold"]).all() and (saved["malignant"] == y_test).all()


@pytest.mark.parametrize("name", ["lab2_feature_analysis", "lab3_models_1", "lab4_models_2", "lab5_evaluation", "lab6_keras_mlp"])
def test_notebooks_ran_without_errors_and_answer_every_question(name):
    path = NOTEBOOKS / f"{name}.ipynb"
    if not path.exists():
        pytest.skip("run python notebooks/execute_notebooks.py first")
    notebook = json.loads(path.read_text())
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code and all(cell.get("execution_count") for cell in code)
    assert not any(output.get("output_type") == "error" for cell in code for output in cell.get("outputs", []))
    text = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown")
    assert "ANSWER[" not in text and "Answers to the questions" in text
