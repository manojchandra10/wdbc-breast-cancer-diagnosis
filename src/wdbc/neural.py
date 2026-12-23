"""A small Keras network behind the scikit-learn interface.

Wrapped this way, the network can sit in a Pipeline after the scaler and be
cross-validated on the same folds as the other classifiers. Three faults of
the usual tutorial loop are avoided by construction.

    1. A new network with new weights and a new optimiser is built in every
       call to fit, so nothing is carried from one fold to the next.
    2. The epoch at which training stops is chosen on a validation part cut
       from the training rows. The test fold plays no part in it.
    3. The scaler in front of the network is fitted on the training rows only,
       because it is a step of the same Pipeline.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")          # hide TensorFlow start-up messages
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")         # same floating-point results on every machine

import numpy as np  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from . import config  # noqa: E402


def build_network(n_inputs, hidden=(10,), l2=0.0):
    """Fully connected network with ReLU hidden layers and one sigmoid output for the probability of malignancy."""
    import keras

    regulariser = keras.regularizers.l2(l2) if l2 else None
    layers = [keras.Input(shape=(n_inputs,))]
    layers += [keras.layers.Dense(units, activation="relu", kernel_regularizer=regulariser) for units in hidden]
    layers.append(keras.layers.Dense(1, activation="sigmoid"))
    return keras.Sequential(layers)


def make_optimizer(name, learning_rate):
    import keras

    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=learning_rate)
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=learning_rate)
    raise ValueError(f"Unknown optimiser '{name}'")


class KerasMLP(ClassifierMixin, BaseEstimator):
    """Binary classifier with fit, predict and predict_proba.

    hidden               units in each hidden layer
    optimizer            "sgd" or "adam"
    epochs               upper limit on passes through the training rows
    early_stopping       stop when the validation loss has not improved for `patience` epochs
                         and return to the weights of the best epoch
    validation_fraction  share of the training rows held back to choose the stopping epoch
    checkpoint_path      if given, the best network so far is also saved to this file during training
    """

    def __init__(self, hidden=(16,), optimizer="adam", learning_rate=0.001, epochs=300, batch_size=32, l2=0.0,
                 early_stopping=True, validation_fraction=0.2, patience=20, checkpoint_path=None, seed=config.RANDOM_STATE):
        self.hidden = hidden
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.checkpoint_path = checkpoint_path
        self.seed = seed

    def fit(self, x, y):
        import keras

        keras.utils.set_random_seed(self.seed)
        x, y = np.asarray(x, dtype="float32"), np.asarray(y, dtype="float32")
        self.classes_ = np.array([0, 1])
        callbacks, validation = [], None
        if self.early_stopping:
            x, x_validation, y, y_validation = train_test_split(x, y, test_size=self.validation_fraction, stratify=y, random_state=self.seed)
            validation = (x_validation, y_validation)
            callbacks.append(keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience, restore_best_weights=True))
            if self.checkpoint_path is not None:
                callbacks.append(keras.callbacks.ModelCheckpoint(str(self.checkpoint_path), monitor="val_loss", save_best_only=True))
        self.model_ = build_network(x.shape[1], self.hidden, self.l2)
        self.model_.compile(loss="binary_crossentropy", optimizer=make_optimizer(self.optimizer, self.learning_rate), metrics=["accuracy"])
        history = self.model_.fit(x, y, epochs=self.epochs, batch_size=self.batch_size, validation_data=validation,
                                  callbacks=callbacks, verbose=0)
        self.history_ = {key: [float(value) for value in values] for key, values in history.history.items()}
        self.epochs_run_ = len(self.history_["loss"])
        self.best_epoch_ = int(np.argmin(self.history_["val_loss"])) + 1 if self.early_stopping else self.epochs_run_
        return self

    def predict_proba(self, x):
        probability = self.model_.predict(np.asarray(x, dtype="float32"), verbose=0).ravel()
        return np.column_stack([1 - probability, probability])

    def predict(self, x):
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)
