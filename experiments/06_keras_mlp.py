"""Stage 6. The Keras network of Lab 6, evaluated like every other classifier.

    A. The network of the lab sheet (3 principal components, 10 hidden units, SGD)
       with the epoch counts of the sheet, and the same network trained with
       early stopping on a validation part of the training rows.
    B. A network on all 30 standardised features.
    C. A small sweep over network sizes (exploratory, one repeat).
    D. The cost of choosing the stopping epoch on the test fold, which the
       loop of the lab sheet invites.

The outer folds are the same as in stage 5, so the networks can be compared
with tuned logistic regression fold by fold.

Outputs
    results/raw/06_*.csv, results/figures/fig06*.png, data/processed/oof_keras.npz
"""
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wdbc import config, data, evaluation, neural, plotting  # noqa: E402
from wdbc.reporting import Summary, make_folders, save_table  # noqa: E402

LAB_COMPONENTS = 3               # principal components kept by the lab sheet
LAB_HIDDEN = (10,)               # hidden units of the lab network
SGD_RATE = 0.01                  # default learning rate of Keras SGD, which the sheet uses
ADAM_RATE = 0.01
BATCH = 16
MAIN = "Network on all 30 features (16 units, Adam, early stopping)"
REFERENCE = "Logistic regression (tuned, stage 5)"
PEEK_EPOCHS = 60                 # epochs trained in the test-fold experiment
PEEK_FOLDS = 10                  # outer folds used in that experiment


def lab_network(epochs):
    """The network of the lab sheet with a fixed number of epochs and no validation part."""
    return Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=LAB_COMPONENTS, random_state=config.RANDOM_STATE)),
                     ("model", neural.KerasMLP(hidden=LAB_HIDDEN, optimizer="sgd", learning_rate=SGD_RATE, epochs=epochs, batch_size=32,
                                               early_stopping=False))])


def stopped_network(hidden, components=None, l2=0.0):
    """A network trained with Adam until the validation loss stops improving."""
    steps = [("scale", StandardScaler())]
    if components is not None:
        steps.append(("pca", PCA(n_components=components, random_state=config.RANDOM_STATE)))
    steps.append(("model", neural.KerasMLP(hidden=hidden, optimizer="adam", learning_rate=ADAM_RATE, epochs=300, batch_size=BATCH, l2=l2,
                                           early_stopping=True, validation_fraction=0.2, patience=15)))
    return Pipeline(steps)


def peeking_experiment(x, y, splits):
    """Train with the test fold passed as validation data, as the lab loop does, and compare three ways to pick the epoch."""
    import keras

    rows, curves = [], []
    for repeat, fold, train, test in splits:
        scaler = StandardScaler().fit(x.iloc[train])
        x_train, x_test = scaler.transform(x.iloc[train]).astype("float32"), scaler.transform(x.iloc[test]).astype("float32")
        fit_rows, validation_rows = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y[train], random_state=config.RANDOM_STATE)
        keras.utils.set_random_seed(config.RANDOM_STATE)
        model = neural.build_network(x_train.shape[1], (16,))
        model.compile(loss="binary_crossentropy", optimizer=neural.make_optimizer("adam", ADAM_RATE), metrics=["accuracy"])

        class Record(keras.callbacks.Callback):
            def __init__(self):
                super().__init__()
                self.test_accuracy, self.validation_loss = [], []

            def on_epoch_end(self, epoch, logs=None):
                self.test_accuracy.append(float(self.model.evaluate(x_test, y[test].astype("float32"), verbose=0)[1]))
                self.validation_loss.append(float(self.model.evaluate(x_train[validation_rows], y[train][validation_rows].astype("float32"), verbose=0)[0]))

        record = Record()
        model.fit(x_train[fit_rows], y[train][fit_rows].astype("float32"), epochs=PEEK_EPOCHS, batch_size=BATCH, verbose=0, callbacks=[record])
        test_accuracy = np.array(record.test_accuracy)
        chosen = int(np.argmin(record.validation_loss))
        rows.append({"repeat": repeat, "fold": fold, "n_train": len(train), "n_test": len(test),
                     "best epoch chosen on the test fold": test_accuracy.max(),
                     "epoch chosen on a validation part of the training rows": test_accuracy[chosen],
                     "last epoch": test_accuracy[-1],
                     "epoch_chosen_on_validation": chosen + 1, "epoch_best_on_test": int(np.argmax(test_accuracy)) + 1})
        curves.append(test_accuracy)
    return pd.DataFrame(rows), np.array(curves)


def figure_networks(table, tests):
    names = [name for name in table.index if name != REFERENCE]
    fig, ax = plt.subplots(figsize=(9.6, 3.0))
    right = tests["ci_high"].max()
    for i, name in enumerate(names):
        row = tests.loc[name]
        colour = plotting.COLOUR_MALIGNANT if name == MAIN else plotting.INK
        ax.plot([row["ci_low"], row["ci_high"]], [i, i], color=colour, lw=1.6)
        ax.scatter([row["mean_difference"]], [i], s=44, color=colour, zorder=3)
        ax.text(right + 0.003, i, f"Brier {table.loc[name, 'brier']:.3f}, accuracy {table.loc[name, 'accuracy']:.3f}",
                va="center", fontsize=8.5, color=plotting.INK)
    ax.axvline(0, color=plotting.NEUTRAL, lw=1.0)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8.5, color=plotting.INK)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlim(min(tests["ci_low"].min(), 0) - 0.004, right + 0.036); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Brier score minus that of tuned logistic regression on the same folds (95% interval).\nRight of zero is worse")
    ax.set_title("The lab network trails logistic regression. A network on all 30 features draws level", fontsize=10.5)
    return plotting.save(fig, config.RESULTS_FIG, "fig06a_keras_against_logistic_regression")


def figure_peeking(curves, peek):
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    last = curves.shape[1]
    epochs = np.arange(1, last + 1)
    for curve in curves:
        ax.plot(epochs, curve, color=plotting.NEUTRAL, lw=0.8, alpha=0.8)
    ax.plot(epochs, curves.mean(axis=0), color=plotting.INK, lw=2.2)
    means = peek[["best epoch chosen on the test fold", "epoch chosen on a validation part of the training rows"]].mean()
    for value, label, colour in ((means.iloc[0], f"best epoch of each fold, picked on its own test rows, {means.iloc[0]:.3f}", plotting.COLOUR_MALIGNANT),
                                 (means.iloc[1], f"epoch picked on a validation part of the training rows, {means.iloc[1]:.3f}", plotting.COLOUR_BENIGN)):
        ax.hlines(value, 1, last, color=colour, lw=1.6, ls="--")
        ax.text(last + 1.5, value, label, va="center", fontsize=8.5, color=plotting.INK)
    ax.text(last + 1.5, curves.mean(axis=0)[-1] - 0.012, "black line: mean over the folds\ngrey lines: single folds", va="top", fontsize=8.5, color=plotting.INK_SOFT)
    ax.set_xlim(1, last * 2.05); ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
    ax.spines["bottom"].set_bounds(1, last)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Epoch", loc="left"); ax.set_ylabel("Accuracy on the test fold")
    ax.set_title("Choosing the epoch on the test fold flatters the score")
    return plotting.save(fig, config.RESULTS_FIG, "fig06b_choosing_the_epoch")


def main():
    warnings.filterwarnings("ignore")
    make_folders()
    plotting.use_style()
    summary = Summary("STAGE 6. KERAS NETWORKS")
    x, y, _, _ = data.development_and_test()
    n_outer = config.NESTED_REPEATS * config.CV_FOLDS
    splits = evaluation.cv_splits(y)[:n_outer]
    tuned = pd.read_csv(config.RESULTS_RAW / "05_nested_cv_fold_scores.csv")
    reference = tuned[tuned["model"] == "Logistic regression"].assign(model=REFERENCE)

    candidates = {
        "Lab 6 network, 10 epochs (3 components, 10 units, SGD)": lab_network(10),
        "Lab 6 network, 50 epochs": lab_network(50),
        "Lab 6 network on 3 components, Adam with early stopping": stopped_network(LAB_HIDDEN, components=LAB_COMPONENTS),
        MAIN: stopped_network((16,)),
    }
    frames, out_of_fold, details = [reference], {}, []
    for name, estimator in candidates.items():
        start = time.time()
        scores, out_of_fold[name] = evaluation.cross_validate(name, estimator, x, y, splits)
        frames.append(scores)
        print(f"{name:<60} Brier {scores['brier'].mean():.4f}  accuracy {scores['accuracy'].mean():.4f}  {time.time() - start:6.1f} s", flush=True)
    scores = pd.concat(frames, ignore_index=True)
    save_table(scores, "06_cv_fold_scores")
    np.savez(config.DATA_PROCESSED / "oof_keras.npz", y=y, **out_of_fold)
    table = evaluation.summarise(scores)
    save_table(table, "06_cv_summary", index=True)
    summary.add(f"A and B. Keras networks on {n_outer} outer folds ({config.NESTED_REPEATS} repeats of {config.CV_FOLDS}-fold), next to tuned logistic regression",
                table.round(4))
    tests = pd.concat([evaluation.paired_tests(scores, REFERENCE, metric) for metric in ("brier", "accuracy", "sensitivity")], ignore_index=True)
    save_table(tests, "06_paired_tests_against_logistic_regression")
    summary.add(f"Paired difference from '{REFERENCE}' (corrected resampled t-test, Holm adjustment within each score)",
                tests[["model", "metric", "mean_difference", "ci_low", "ci_high", "p_value", "p_holm", "share_of_folds_better"]].round(4))

    # How long the early-stopped network trains when fitted on all development rows.
    fitted = stopped_network((16,)).fit(x, y)
    network = fitted[-1]
    parameters = int(network.model_.count_params())
    training = pd.DataFrame([{"inputs": 30, "hidden_units": 16, "weights_and_biases": parameters, "epochs_run": network.epochs_run_,
                              "epoch_with_lowest_validation_loss": network.best_epoch_,
                              "rows_used_for_fitting": int(round(len(y) * 0.8)), "rows_held_back_for_validation": len(y) - int(round(len(y) * 0.8)),
                              "lab_network_weights_and_biases": LAB_COMPONENTS * 10 + 10 + 10 + 1}])
    save_table(training, "06_training_of_main_network")
    save_table(pd.DataFrame(network.history_).assign(epoch=lambda f: np.arange(1, len(f) + 1)), "06_training_history_of_main_network")
    summary.add("B. The network on all 30 features, fitted once on all development rows", training.T)

    # --- C. Network size (one repeat, exploratory) ---------------------------
    sweep = {"4 units": stopped_network((4,)), "16 units": stopped_network((16,)), "64 units": stopped_network((64,)),
             "32 and 16 units": stopped_network((32, 16)), "64 units with an L2 penalty of 0.01": stopped_network((64,), l2=0.01)}
    sweep_scores = []
    for name, estimator in sweep.items():
        fold_scores, _ = evaluation.cross_validate(name, estimator, x, y, splits[:config.CV_FOLDS])
        sweep_scores.append(fold_scores)
        print(f"{name:<60} Brier {fold_scores['brier'].mean():.4f}  accuracy {fold_scores['accuracy'].mean():.4f}", flush=True)
    sweep_scores = pd.concat(sweep_scores, ignore_index=True)
    save_table(sweep_scores, "06_network_size_fold_scores")
    sweep_table = sweep_scores.groupby("model", sort=False)[["accuracy", "sensitivity", "specificity", "roc_auc", "brier"]].mean()
    sweep_table["brier_sd_across_folds"] = sweep_scores.groupby("model", sort=False)["brier"].std()
    save_table(sweep_table, "06_network_size", index=True)
    summary.add(f"C. Network size, all 30 features, Adam with early stopping ({config.CV_FOLDS} folds of the first repeat only, so read as exploratory)",
                sweep_table.round(4))

    # --- D. Choosing the epoch on the test fold ------------------------------
    peek, curves = peeking_experiment(x, y, splits[:PEEK_FOLDS])
    save_table(peek, "06_choosing_the_epoch_fold_scores")
    save_table(pd.DataFrame(curves.T, columns=[f"fold_{i + 1}" for i in range(len(curves))]).assign(epoch=np.arange(1, curves.shape[1] + 1)),
               "06_test_accuracy_by_epoch")
    ways = ["best epoch chosen on the test fold", "epoch chosen on a validation part of the training rows", "last epoch"]
    peek_table = pd.DataFrame({"mean_test_fold_accuracy": peek[ways].mean()})
    # The best epoch on the test fold can never score below any other epoch, so the gap is an inflation by construction. No test is needed.
    gap = peek["best epoch chosen on the test fold"] - peek["epoch chosen on a validation part of the training rows"]
    peek_facts = pd.Series({"mean_inflation_of_accuracy": gap.mean(), "largest_inflation_in_one_fold": gap.max(),
                            "folds_with_an_inflated_score": int((gap > 0).sum()), "folds": len(peek),
                            "cases_per_test_fold": int(peek["n_test"].iloc[0]), "mean_inflation_in_cases_per_fold": gap.mean() * peek["n_test"].iloc[0]})
    save_table(peek_table, "06_choosing_the_epoch", index=True)
    save_table(peek_facts.rename("value").to_frame(), "06_choosing_the_epoch_facts", index=True)
    summary.add(f"D. Three ways to choose the epoch at which a network is scored ({PEEK_FOLDS} outer folds, {PEEK_EPOCHS} epochs, 16 units on 30 features)", peek_table.round(4))
    summary.add("D. Inflation of the score when the epoch is chosen on the test fold", peek_facts.round(4))

    brier_tests = tests[tests["metric"] == "brier"].set_index("model")
    figure_networks(table, brier_tests)
    figure_peeking(curves, peek)
    summary.write("06_keras_mlp")


if __name__ == "__main__":
    main()
