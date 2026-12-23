# %% [markdown]
# # Lab 6. TensorFlow for artificial neural networks
#
# COMP4139 Machine Learning. Breast cancer diagnosis data (WDBC).
#
# The sheet introduces the Keras API of TensorFlow with a small multi-layer perceptron that is built, trained and evaluated on the WDBC data. This notebook runs every block of the sheet, does the five additional tasks and answers each question next to the output that supports the answer. Sections 1 to 7 follow the tutorial of the sheet, section 8 covers the additional tasks and section 9 lists all answers.
#
# The sheet is written for Google Colab. The notebook runs unchanged there once the path of the data file is set to `/content/sample_data/WDBC.csv`. It was executed here on a CPU, which is enough for a network of this size. Where the code of the sheet behaves differently under Keras 3, the difference is stated.

# %% [markdown]
# ## 0. Setup

# %%
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")           # hide TensorFlow start-up messages
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")          # same floating-point results on every machine

from pathlib import Path
import shutil
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import seaborn as sns
import scipy
from scipy.stats import pearsonr
import sklearn
from sklearn import datasets, linear_model
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_RAW = PROJECT_ROOT / "data" / "raw"
WORK = PROJECT_ROOT / "results" / "lab6"          # weights, saved models and TensorBoard logs written by this notebook
shutil.rmtree(WORK, ignore_errors=True)
WORK.mkdir(parents=True)

SEED = 42                    # seed for weights, shuffling and splits that the sheet does not fix
N_FOLDS = 5
VALIDATION_SHARE = 0.2       # part of the training rows held back to choose the stopping epoch
PATIENCE = 15                # epochs without improvement before early stopping ends the training

warnings.filterwarnings("ignore", category=UserWarning)
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)     # Keras notes on file formats are discussed in the text
tf.get_logger().setLevel("ERROR")                  # no retracing notices when a new model is built in every fold
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 80, "axes.spines.top": False, "axes.spines.right": False})
keras.utils.set_random_seed(SEED)
print("TensorFlow", tf.__version__, "| Keras", keras.__version__, "| scikit-learn", sklearn.__version__)

# %% [markdown]
# ## 1. Load the data and prepare the features (sheet part 3)
#
# ### A. Load the CSV file and identify the features and the outcome

# %%
# load csv file and display some rows
all_df = pd.read_csv(DATA_RAW / "WDBC.csv", index_col=False)
all_df.head()

# %%
# ID column is not useful, drop it
all_df.drop('ID', axis=1, inplace=True)

# Assign features to X
X = all_df.drop('Diagnosis', axis=1)

# Identify the outcome
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
all_df['Diagnosis'] = le.fit_transform(all_df['Diagnosis'])

# assign numerical label to y
y = all_df['Diagnosis']
print("Features", X.shape, "| classes", list(le.classes_), "coded 0 and 1 | malignant", int(y.sum()), "of", len(y))

# %% [markdown]
# ### B. Normalise the features

# %%
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

# %%
# The same small network trained on the original units and on normalised features, 20 epochs each.
def quick_network(n_inputs):
    keras.utils.set_random_seed(SEED)
    network = keras.Sequential([keras.Input(shape=(n_inputs,)), keras.layers.Dense(10, activation="relu"), keras.layers.Dense(1, activation="sigmoid")])
    network.compile(loss="binary_crossentropy", optimizer="sgd", metrics=["accuracy"])
    return network

rows = []
for label, matrix in (("original units", X.to_numpy()), ("normalised", Xs)):
    network = quick_network(30)
    history = network.fit(matrix.astype("float32"), np.array(y), epochs=20, verbose=0)
    first_layer = network.layers[0](matrix.astype("float32")).numpy()
    rows.append({"inputs": label, "largest input value": float(np.abs(matrix).max()), "loss after epoch 1": history.history["loss"][0],
                 "loss after epoch 20": history.history["loss"][-1], "accuracy after epoch 20": history.history["accuracy"][-1],
                 "hidden units that output zero for every case": int((first_layer.max(axis=0) == 0).sum())})
display(pd.DataFrame(rows).set_index("inputs").round(4))

# %% [markdown]
# **Question. Why do we need feature normalisation in ANN?**
#
# A network multiplies its inputs by weights and adds them up. The weights start as small random numbers, and gradient descent changes them in steps whose size depends on the size of the inputs. If one input runs into the thousands and another stays near a thousandth, no single learning rate suits both.
#
# The experiment above shows the effect. On the original units the largest input is 4,254. The loss after the first epoch is 7.4, and after 20 epochs the network sits at a loss of 0.67 with an accuracy of 0.627, which is the share of benign cases. It predicts benign for every case. All 10 hidden units output zero for every case. The first large gradient steps pushed their weights so far that the ReLU is switched off for all inputs, and a unit that outputs zero receives no gradient and cannot recover. With normalised inputs the same network reaches a loss of 0.15 and an accuracy of 0.963 in the same 20 epochs, and no unit is switched off.
#
# Normalisation keeps the weighted sums in the range where the activation functions respond, lets one learning rate work for all inputs and makes the random starting weights sensible for every feature. As in Lab 3, the scaler should be fitted on the training rows only when the network is evaluated. Section 5 does that.

# %% [markdown]
# ### C. PCA, keeping the first 3 principal components

# %%
from sklearn.decomposition import PCA
feature_names = list(X.columns)
pca = PCA(n_components=10)
Xs_pca = pca.fit_transform(Xs)
Xs_pca=Xs_pca[:,0:3] #retain the first 3 PC
print("Shape:", Xs_pca.shape, "| share of variance in the three components:", pca.explained_variance_ratio_[:3].round(4), "| total", round(float(pca.explained_variance_ratio_[:3].sum()), 4))

# %% [markdown]
# Three components hold 72.6% of the variance of the 30 features. The network of the sheet therefore sees the data through three numbers per case. Section 8B measures what that costs.

# %% [markdown]
# ## 2. Build a multi-layer perceptron (sheet part 3)
#
# The first `Dense` line is the code of the sheet. Keras 3 still accepts `input_dim` and prints a note that an `Input` layer is now preferred. The note is shown below.

# %%
# The model is built using Sequential API in Keras.
# This model contains 3 input neurons, 10 neurons in hidden layer and 1
# output neuron for binary classification

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    model=keras.models.Sequential()
    model.add(keras.layers.Dense(10, input_dim=3,activation="relu"))
    model.add(keras.layers.Dense(1,activation='sigmoid'))
for warning in caught:
    print(f"{warning.category.__name__}: {warning.message}\n")
model.summary()

# %%
print("Weights from 3 inputs to 10 hidden units: 3 x 10 =", 3 * 10, "| biases of the hidden units:", 10, "| first layer:", 3 * 10 + 10)
print("Weights from 10 hidden units to the output: 10 | bias of the output: 1 | second layer:", 10 + 1)
print("Total:", model.count_params(), "| training rows per parameter in a 5-fold split:", round(len(y) * 0.8 / model.count_params(), 1))

# %% [markdown]
# The network of the sheet has 3 inputs, one hidden layer of 10 ReLU units and one sigmoid output unit. It has 51 parameters, 3 × 10 weights and 10 biases in the first layer and 10 weights and 1 bias in the second. A 5-fold split leaves about 455 training rows, which is 9 rows per parameter, so this network is small for the data.
#
# The sigmoid output is a number between 0 and 1 that is read as the probability of class 1, malignant. As the comments in the sheet say, a regression would use a linear output unit, and a task with more than two classes would use one output unit per class with a softmax.
#
# **Task. Try to build different MLP structures.** Other structures are built with the function `build_model` of section 5 and compared in section 8B, together with the hyperparameters.

# %% [markdown]
# ## 3. Compile the model (sheet part 3)

# %%
#After a model is created we need to compile the model to specify the loss
# function and optimiser
model.compile(loss="binary_crossentropy", optimizer="sgd", metrics=["accuracy"])

# save the initial weight for initilise new models in cross validation
INITIAL_WEIGHTS = str(WORK / 'model.weights.h5')
model.save_weights(INITIAL_WEIGHTS)
print("Optimiser:", type(model.optimizer).__name__, "| learning rate:", round(float(model.optimizer.learning_rate.numpy()), 4), "| momentum:", model.optimizer.momentum)

# %% [markdown]
# `compile` fixes three things.
#
# - **The loss**, binary cross-entropy, is the quantity that training minimises. For a true label y and a predicted probability p it is -[y log p + (1 - y) log(1 - p)], the same loss as in logistic regression.
# - **The optimiser**, `sgd`, is plain stochastic gradient descent. The output shows a learning rate of 0.01 and no momentum.
# - **The metric**, accuracy, is reported after every epoch and plays no part in the training.
#
# The initial weights are saved so that every fold of the cross-validation can start from the same point. Section 5 looks at what the saved file contains.

# %% [markdown]
# ## 4. A quick test with an 80% / 20% split (sheet part 3)

# %%
# Then we split the data to train and test 80%/20%
Xs_train, Xs_test, y_train, y_test = train_test_split(Xs_pca, y, test_size=0.2, random_state=1, stratify=y)

#make sure the weights are initialised
model.load_weights(INITIAL_WEIGHTS)

# Model learning
history= model.fit(np.array(Xs_train), np.array(y_train), epochs=50, validation_data=(np.array(Xs_test), np.array(y_test)), verbose=0)
print("Training rows", len(y_train), "| test rows", len(y_test), "| gradient steps per epoch", int(np.ceil(len(y_train) / 32)))

# %%
import pandas as pd
pd.DataFrame(history.history).plot(figsize=(8, 5))
plt.grid(True)
plt.gca().set_ylim(0, 1) # set the vertical range to [0-1]
plt.show()

# %%
curve = pd.DataFrame(history.history)
curve.index = curve.index + 1
display(curve.loc[[1, 5, 10, 20, 30, 40, 50]].round(4).T)
print("Epoch with the lowest loss on the 20% part:", int(curve["val_loss"].idxmin()), "| its accuracy there:", round(float(curve.loc[curve["val_loss"].idxmin(), "val_accuracy"]), 4))
print("Highest accuracy on the 20% part at any epoch:", round(float(curve["val_accuracy"].max()), 4), "| at the last epoch:", round(float(curve["val_accuracy"].iloc[-1]), 4))
print("Loss still falling at the end: last five training losses", curve["loss"].tail(5).round(4).tolist())

# %% [markdown]
# After 50 epochs the network reaches 0.954 on the training rows and 0.956 on the other 20%. Three observations.
#
# - **The network is still learning when the training ends.** The training loss falls in each of the last five epochs, and the lowest loss on the 20% part is reached at epoch 50, the last one. Fifty epochs of 15 batches are 750 gradient steps, which is not many at a learning rate of 0.01. Section 7 continues to 200 epochs.
# - **There is no sign of overfitting.** The loss on the 20% part (0.115) is no higher than the training loss (0.133).
# - **The curves labelled `val_` are computed on the test split.** The sheet passes the test rows as `validation_data`. That does no harm as long as nothing is chosen from these curves. It does harm once the best epoch is picked from them. The highest accuracy on the 20% part at any epoch is 0.965, and at the last epoch it is 0.956. Reporting the first of these would be reporting a result chosen on the test rows. Section 8D comes back to this.

# %% [markdown]
# ## 5. K-fold cross-validation (sheet part 3)
#
# The loop below is the code of the sheet with three small changes. The log folder and the saved models go to `results/lab6/`. `verbose=0` keeps 50 progress bars out of the notebook. The accuracy is collected in a list as well as printed.

# %%
from sklearn.model_selection import KFold
import os

# root file for logging the learning process and can be visualised later in
# tensorboard
root_logdir = os.path.join(WORK, "logs")

def get_run_logdir():
  import time
  run_id = time.strftime("run_%Y_%m_%d-%H_%M_%S")
  return os.path.join(root_logdir, run_id)
run_logdir = get_run_logdir()

kf = KFold(n_splits=5)
k=1;
sheet_fold_accuracy, sheet_fold_share = [], []
for train_index, test_index in kf.split(Xs_pca):

  print("fold",k)

  # initialise the weight for each fold
  model.load_weights(INITIAL_WEIGHTS)

  # Split the data
  X_train, X_test = Xs_pca[train_index], Xs_pca[test_index]
  y_train, y_test = y[train_index], y[test_index]

  # tensorboard for visualising the training process later
  tensorboard_cb = keras.callbacks.TensorBoard(run_logdir)

  # training and validation
  model.fit(np.array(X_train), np.array(y_train), epochs=10,
  validation_data=(np.array(X_test),
  np.array(y_test)),callbacks=[tensorboard_cb], verbose=0)

  #save the model of each fold
  model.save(os.path.join(WORK, 'fold_{}_model.hdf5'.format(k)))

  # evaluate the accuracy of each fold
  scores = model.evaluate(np.array(X_test), np.array(y_test), verbose=0)
  print("%s: %.2f%%" % (model.metrics_names[1], scores[1]*100))
  sheet_fold_accuracy.append(scores[1]); sheet_fold_share.append(float(np.mean(y_test)))
  k=k+1

# %%
print("Fold accuracies:", np.round(sheet_fold_accuracy, 4), "| mean", round(float(np.mean(sheet_fold_accuracy)), 4))
print("Share of malignant cases in each test fold:", np.round(sheet_fold_share, 3))
print("Accuracy of always answering benign in each fold:", np.round(1 - np.array(sheet_fold_share), 3))
print("Label printed by the loop:", model.metrics_names, "(Keras 3 groups the compiled metrics under one name. The value is the accuracy.)")
steps_last_fold = 10 * int(np.ceil(len(train_index) / 32))
print("Gradient steps counted by the optimiser after the loop:", int(model.optimizer.iterations.numpy()),
      f"| steps of the last fold alone, 10 epochs x {int(np.ceil(len(train_index) / 32))} batches: {steps_last_fold}")
print("Files written:", sorted(p.name for p in WORK.glob("fold_*")))

# %% [markdown]
# The five folds score 0.912, 0.947, 0.947, 0.947 and 0.912, with a mean of 0.933. Four things about this loop deserve a note.
#
# 1. **The folds follow the order of the file.** `KFold(n_splits=5)` does not shuffle. The share of malignant cases in the five test folds is 60%, 43%, 35%, 25% and 23%, as in Lab 5. Each network is trained on a class mix that differs from the one it is tested on. A rule that always answers benign would score between 0.40 and 0.77 depending on the fold, so the five accuracies are not on a common footing.
# 2. **The scaler and the PCA were fitted on all 569 rows** before the loop, so every test fold helped to define the three inputs.
# 3. **The test fold is passed as `validation_data`.** Nothing is chosen from it in this loop, so the accuracies it reports are honest. The arrangement becomes a problem as soon as a callback monitors that data (section 8).
# 4. **Ten epochs are too few.** Section 4 showed that the loss is still falling after 50.
#
# Two details of the code behave differently under Keras 3. The label printed in front of each accuracy is `compile_metrics`, where older versions printed `accuracy`, because `model.metrics_names` now groups the compiled metrics under one name. And `model.save` with the ending `.hdf5` still works, but Keras reports this format as legacy and recommends the ending `.keras`.
#
# **Reloading the initial weights.** The sheet reloads `model.weights.h5` at the start of each fold, so that every fold starts from the same weights. After the loop the step counter of the optimiser reads 150, which is the 10 epochs of 15 batches of the last fold alone. In this version of Keras the weights file also holds the state of the optimiser, and for plain SGD the reload resets all of it. The next cell shows that this does not hold for every optimiser.

# %%
# The same save-and-reload pattern with the Adam optimiser.
import h5py

keras.utils.set_random_seed(SEED)
adam_model = keras.Sequential([keras.Input(shape=(3,)), keras.layers.Dense(10, activation="relu"), keras.layers.Dense(1, activation="sigmoid")])
adam_model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
ADAM_WEIGHTS = str(WORK / "adam_initial.weights.h5")
adam_model.save_weights(ADAM_WEIGHTS)
with h5py.File(ADAM_WEIGHTS, "r") as stored:
    names = []
    stored.visit(names.append)
print("Entries of the weights file that belong to the optimiser:", [name for name in names if name.startswith("optimizer")])

adam_model.fit(np.array(X_train), np.array(y_train), epochs=3, verbose=0)          # the training rows of the last fold
memory_before = float(sum(np.abs(variable.numpy()).sum() for variable in adam_model.optimizer.variables[2:]))
print("After 3 epochs: steps counted", int(adam_model.optimizer.iterations.numpy()), "| optimiser variables", len(adam_model.optimizer.variables),
      "| size of the stored gradient averages", round(memory_before, 4))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    adam_model.load_weights(ADAM_WEIGHTS)
for warning in caught:
    print(f"{warning.category.__name__}: {warning.message}")
memory_after = float(sum(np.abs(variable.numpy()).sum() for variable in adam_model.optimizer.variables[2:]))
print("After load_weights: steps counted", int(adam_model.optimizer.iterations.numpy()), "| size of the stored gradient averages", round(memory_after, 4))
print("Layer weights are back at their initial values:", bool(np.allclose(adam_model.layers[0].get_weights()[1], 0)))

# %% [markdown]
# With Adam the reload restores the weights of the layers and leaves the optimiser as it was. The step counter stays where it was after training, the stored averages of the gradients are unchanged, and Keras says so in a warning. The file was saved before the optimiser had been used, when it held two variables. After training it holds ten, and Keras skips an optimiser whose variables do not match the file.
#
# A loop written in the way of the sheet would therefore carry the memory of Adam from one fold into the next. Building a new model and a new optimiser inside the loop avoids the question, and the corrected loop below does that.

# %% [markdown]
# ### A corrected loop
#
# The function below repeats the cross-validation with four changes. They are listed after the output.

# %%
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

def build_model(n_inputs=3, hidden=(10,), optimizer="sgd", learning_rate=0.01, dropout=0.0, l2=0.0):
    """A new network with new weights and a new optimiser."""
    regulariser = keras.regularizers.l2(l2) if l2 else None
    layers = [keras.Input(shape=(n_inputs,))]
    for units in hidden:
        layers.append(keras.layers.Dense(units, activation="relu", kernel_regularizer=regulariser))
        if dropout:
            layers.append(keras.layers.Dropout(dropout))
    layers.append(keras.layers.Dense(1, activation="sigmoid"))
    network = keras.Sequential(layers)
    chosen = keras.optimizers.SGD(learning_rate=learning_rate) if optimizer == "sgd" else keras.optimizers.Adam(learning_rate=learning_rate)
    network.compile(loss="binary_crossentropy", optimizer=chosen, metrics=["accuracy"])
    return network


def cross_validate(n_components=3, epochs=10, early_stopping=False, batch_size=32, log_name=None, **model_settings):
    """Stratified 5-fold cross-validation. Returns out-of-fold probabilities, fold accuracies and epochs run."""
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    probability, accuracies, epochs_run = np.zeros(len(y)), [], []
    for fold, (train_index, test_index) in enumerate(folds.split(X, y), start=1):
        # 1. scaler and PCA are fitted on the training rows of this fold only
        fold_scaler = StandardScaler().fit(X.iloc[train_index])
        a_train, a_test = fold_scaler.transform(X.iloc[train_index]), fold_scaler.transform(X.iloc[test_index])
        if n_components is not None:
            fold_pca = PCA(n_components=n_components, random_state=SEED).fit(a_train)
            a_train, a_test = fold_pca.transform(a_train), fold_pca.transform(a_test)
        b_train = y.iloc[train_index].to_numpy()
        # 2. a new model and a new optimiser for every fold
        keras.utils.set_random_seed(SEED + fold)
        network = build_model(n_inputs=a_train.shape[1], **model_settings)
        callbacks, validation = [], None
        if early_stopping:
            # 3. the stopping epoch is chosen on a validation part cut from the training rows
            a_train, a_validation, b_train, b_validation = train_test_split(a_train, b_train, test_size=VALIDATION_SHARE, stratify=b_train, random_state=SEED)
            validation = (a_validation, b_validation)
            callbacks.append(keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True))
        if log_name is not None:
            callbacks.append(keras.callbacks.TensorBoard(os.path.join(root_logdir, log_name, f"fold_{fold}")))
        fitted = network.fit(a_train, b_train, epochs=epochs, batch_size=batch_size, validation_data=validation, callbacks=callbacks, verbose=0)
        # 4. the test fold is used once, after training has ended
        probability[test_index] = network.predict(a_test, verbose=0).ravel()
        accuracies.append(accuracy_score(y.iloc[test_index], probability[test_index] >= 0.5))
        epochs_run.append(len(fitted.history["loss"]))
    return probability, np.array(accuracies), epochs_run


corrected_probability, corrected_accuracy, _ = cross_validate(n_components=3, epochs=10, log_name="corrected_10_epochs")
print("Corrected loop, same network and 10 epochs. Fold accuracies:", corrected_accuracy.round(4), "| mean", round(float(corrected_accuracy.mean()), 4))
print("Loop of the sheet.                          Fold accuracies:", np.round(sheet_fold_accuracy, 4), "| mean", round(float(np.mean(sheet_fold_accuracy)), 4))

# %% [markdown]
# The corrected loop changes four things, numbered 1 to 4 in the code.
#
# 1. The scaler and the PCA are fitted on the training rows of each fold.
# 2. A new network and a new optimiser are built for every fold.
# 3. When early stopping is used, the stopping epoch is chosen on a validation part cut from the training rows.
# 4. The test fold is used once, after the training has ended.
#
# It also uses stratified, shuffled folds.
#
# With the same network and the same 10 epochs the corrected loop gives a mean accuracy of 0.932, against 0.933 for the loop of the sheet. The corrections make no visible difference to the mean. The single fold accuracies differ, because the folds are different sets of cases. As in the earlier labs, the leaks in the workflow of the sheet are real in principle and too small to measure on these data. The corrected loop is still the one to rely on when the network or the data change, and the callbacks of section 8 need it.

# %% [markdown]
# ## 6. Prediction of new data with a saved model (sheet part 3)

# %%
#load one model to do prediction
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    model.load_weights(os.path.join(WORK, 'fold_5_model.hdf5'))

# You can use “predict” to predict output in the range of [0 1]
y_pred=model.predict(np.array(X_test), verbose=0)

# Or use model.evaluate to get the accuracy if the true labels are known
# Here we use the test data of the last fold as an example,
# in practice this should be an independent test set

loss, acc = model.evaluate(np.array(X_test), np.array(y_test), verbose=2)
print("Restored model, accuracy: {:5.2f}%".format(100 * acc))

# %%
print("Shape of the prediction:", y_pred.shape, "| smallest and largest value:", round(float(y_pred.min()), 4), round(float(y_pred.max()), 4))
print("First five outputs:", y_pred[:5].ravel().round(4), "| classes at a threshold of 0.5:", (y_pred[:5].ravel() >= 0.5).astype(int), "| true classes:", np.array(y_test)[:5])
by_hand = np.mean((y_pred.ravel() >= 0.5).astype(int) == np.array(y_test))
print(f"Accuracy from predict and a threshold of 0.5: {by_hand:.4f} | from model.evaluate: {acc:.4f}")

# The whole model, with its structure and optimiser, can also be restored from the file without building it first.
restored = keras.models.load_model(os.path.join(WORK, 'fold_5_model.hdf5'))
print("Model restored with load_model gives the same outputs:", np.allclose(restored.predict(np.array(X_test), verbose=0), y_pred))
restored.save(os.path.join(WORK, 'fold_5_model.keras'))
print("Size of the two files in bytes:", {p.name: p.stat().st_size for p in sorted(WORK.glob("fold_5_model.*"))})

# %% [markdown]
# `model.predict` returns one number per case, the output of the sigmoid unit, here between 0.011 and 1.000. It is the predicted probability of class 1, malignant. Turning it into a class needs a threshold, and 0.5 reproduces the accuracy that `model.evaluate` reports (0.9115 on the 113 cases of the last test fold).
#
# The sheet restores the weights into an existing model with `load_weights`. The file written by `model.save` holds the whole model, that is its structure, its weights and its optimiser. `keras.models.load_model` can therefore rebuild the model without the code that defined it, and the outputs are identical. The same model saved in the native `.keras` format is slightly smaller (18.5 kB against 20.1 kB).
#
# The comment in the sheet already names the weakness of this check as an evaluation. The 113 cases were the validation data while this model was trained, and an independent test set should be used. The corrected loop provides an independent prediction for every case.

# %% [markdown]
# ## 7. Visualise the training process with TensorBoard (sheet part 3)
#
# In Colab or Jupyter the two lines of the sheet open the TensorBoard viewer inside the notebook.
#
# ```
# %load_ext tensorboard
# %tensorboard --logdir logs
# ```
#
# The viewer is interactive and leaves nothing in a saved notebook, so the cells below read the same log files and draw the curves with matplotlib. The sheet also says to play with TensorBoard by changing the number of epochs. Three runs with 10, 50 and 200 epochs are logged for that purpose, each in its own folder, with the corrected loop of section 5.

# %%
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def read_log(folder, tag):
    """One logged quantity per epoch from a TensorBoard event folder."""
    accumulator = EventAccumulator(str(folder), size_guidance={"tensors": 0})
    accumulator.Reload()
    return np.array([float(tf.make_ndarray(event.tensor_proto)) for event in accumulator.Tensors(tag)])

sheet_run = Path(run_logdir)
print("Log folder of the loop of the sheet:", sheet_run.relative_to(WORK), "| sub-folders:", sorted(p.name for p in sheet_run.iterdir()))
sheet_training_loss = read_log(sheet_run / "train", "epoch_loss")
print("Values logged under train/epoch_loss:", len(sheet_training_loss), "= 5 folds x 10 epochs written into one folder")

# %%
epoch_runs = {}
for epochs in (50, 200):
    start = time.time()
    _, accuracies, _ = cross_validate(n_components=3, epochs=epochs, log_name=f"corrected_{epochs}_epochs")
    epoch_runs[epochs] = accuracies
    print(f"{epochs:>3} epochs: fold accuracies {accuracies.round(4)} | mean {accuracies.mean():.4f} | {time.time() - start:.0f} s")
epoch_runs[10] = corrected_accuracy

# %%
# The curves of the three runs, read back from their log folders. Rows are folds and columns are epochs.
logged = {epochs: {tag: np.array([read_log(Path(root_logdir) / f"corrected_{epochs}_epochs" / f"fold_{fold}" / "train", tag) for fold in range(1, N_FOLDS + 1)])
                   for tag in ("epoch_loss", "epoch_accuracy")} for epochs in (10, 50, 200)}
same_start = all(np.allclose(logged[epochs]["epoch_loss"], logged[200]["epoch_loss"][:, :epochs]) for epochs in (10, 50))
print("The runs with 10 and 50 epochs repeat the first epochs of the run with 200 epochs:", same_start)

long_loss, long_accuracy = logged[200]["epoch_loss"], logged[200]["epoch_accuracy"]
at_epoch = pd.DataFrame({epoch: {"training loss, mean of the folds": long_loss[:, epoch - 1].mean(), "lowest fold": long_loss[:, epoch - 1].min(),
                                 "highest fold": long_loss[:, epoch - 1].max(), "training accuracy, mean of the folds": long_accuracy[:, epoch - 1].mean()}
                         for epoch in (1, 10, 20, 50, 100, 200)}).T
at_epoch.index.name = "epoch"
display(at_epoch.round(4))
total_fall = long_loss[:, 0].mean() - long_loss[:, -1].mean()
print("Share of the fall in training loss between epoch 1 and epoch 200 that is reached by epoch 10, 20 and 50:",
      [round(float((long_loss[:, 0].mean() - long_loss[:, epoch - 1].mean()) / total_fall), 2) for epoch in (10, 20, 50)])
print("Training loss falls in every epoch from 100 to 200 in every fold:", bool((np.diff(long_loss[:, 99:], axis=1) < 0).all()))
print("Cross-validated accuracy:", {f"{epochs} epochs": round(float(values.mean()), 4) for epochs, values in sorted(epoch_runs.items())})

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, curves, label, note_height in zip(axes, (long_loss, long_accuracy), ("Training loss", "Training accuracy"), (1.2, 0.33)):
    for fold_curve in curves:
        ax.plot(np.arange(1, 201), fold_curve, color="#257de0", lw=1)
    for epochs, note, side in ((10, "10 epochs (sheet)", "right"), (50, "50 epochs", "left")):
        ax.axvline(epochs, color="#666666", ls="--", lw=1)
        ax.text(epochs / 1.08 if side == "right" else epochs * 1.08, note_height, note, fontsize=9, color="#666666", va="top", ha=side)
    ax.set_xscale("log"); ax.set_xlabel("Epoch (log scale)"); ax.set_ylabel(label)
axes[0].set_title("Run with 200 epochs, read from the TensorBoard logs, one line per fold", loc="left", fontsize=10)
plt.show()

# %% [markdown]
# **Task. Visualise the training process using TensorBoard, and play with it by changing the number of epochs.**
#
# The callback writes event files with the loss and the accuracy after each epoch, separately for the training rows (folder `train`) and for the validation data (folder `validation`). TensorBoard draws them as curves under the tags `epoch_loss` and `epoch_accuracy`. The cells above read the same numbers back.
#
# The log of the sheet's loop holds 50 values under `train/epoch_loss`. All five folds wrote into the same folder, so TensorBoard would draw them as one curve that jumps back up every ten epochs. In the corrected loop each fold writes into its own folder, which gives one curve per fold.
#
# The three runs use the same seeds, so the runs with 10 and 50 epochs repeat the first epochs of the run with 200 epochs exactly. The figure shows the long run, and the dashed lines mark where the two shorter runs end.
#
# Changing the number of epochs shows the following.
#
# - **Most of the learning happens early.** The training loss, averaged over the folds, falls from 0.86 after the first epoch to 0.26 after 10 epochs, 0.13 after 50 and 0.10 after 200. Of that fall, 80% is reached by epoch 10 and 96% by epoch 50.
# - **The loss is still falling at the end.** It falls in every epoch from 100 to 200 in every fold, by small amounts.
# - **The folds start apart and come together.** Each fold starts from different random weights. After the first epoch the training loss lies between 0.47 and 1.36 across the folds. By epoch 50 it lies between 0.12 and 0.14.
# - **Cross-validated accuracy** is 0.932 after 10 epochs, 0.947 after 50 and 0.944 after 200. The difference between 50 and 200 epochs is two cases out of 569, which is within the spread between folds.
#
# Ten epochs, the setting of the sheet's loop, end the training early. Beyond about 50 epochs it is the three inputs that limit this network, as section 8B shows.

# %% [markdown]
# ## 8. Additional tasks (sheet part 4)
#
# ### A. Other evaluation metrics
#
# The corrected loop returns one out-of-fold probability for every case. All the metrics of Lab 5 follow from those. The network is the one of the sheet, trained for 50 epochs.

# %%
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

probability_50, accuracy_50, _ = cross_validate(n_components=3, epochs=50)
predicted_50 = (probability_50 >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y, predicted_50).ravel()
print(f"TN = {tn} benign cleared | FP = {fp} benign flagged | FN = {fn} malignant missed | TP = {tp} malignant found\n")
print(classification_report(y, predicted_50, target_names=["Benign", "Malignant"], digits=4))
print(f"Accuracy {(tp + tn) / len(y):.4f} | recall (sensitivity) {tp / (tp + fn):.4f} | specificity {tn / (tn + fp):.4f} | precision {tp / (tp + fp):.4f} | "
      f"F1 {2 * tp / (2 * tp + fp + fn):.4f} | ROC AUC {roc_auc_score(y, probability_50):.4f}")

fpr, tpr, _ = roc_curve(y, probability_50)
fig, ax = plt.subplots(figsize=(5, 4.4))
ax.plot(fpr, tpr, lw=1.6, label=f"Lab network, 50 epochs (AUC {roc_auc_score(y, probability_50):.3f})")
ax.plot([0, 1], [0, 1], "--", color="#999999")
ax.scatter([fp / (fp + tn)], [tp / (tp + fn)], color="#191919", zorder=3, label="threshold 0.5")
ax.set_xlabel("False positive rate (1 - specificity)"); ax.set_ylabel("True positive rate (sensitivity)"); ax.legend(frameon=False, loc="lower right")
plt.show()

# %% [markdown]
# **Task. Use other evaluation metrics, such as precision, recall, F1 and ROC.**
#
# For the network of the sheet trained for 50 epochs, the out-of-fold predictions give 343 benign cases cleared, 14 benign cases flagged, 16 malignant cases missed and 196 malignant cases found.
#
# | Metric | Value |
# |---|---|
# | Accuracy | 0.947 |
# | Recall (sensitivity) | 0.925 |
# | Specificity | 0.961 |
# | Precision | 0.933 |
# | F1 | 0.929 |
# | ROC AUC | 0.988 |
#
# The network misses 16 of the 212 malignant cases and raises 14 false alarms. Logistic regression on all 30 features, on the same folds, misses 12 and raises 3 (section 8B). The AUC of 0.988 shows that the network ranks the cases well, so part of the gap in missed cases could be closed by lowering the threshold. The rest comes from the three inputs, as the next section shows.

# %% [markdown]
# ### B. Tune the hyperparameters of the MLP
#
# The sheet also says to try different MLP structures (section 2). Both tasks are done in one table. Each row changes one thing, and every row is scored with the corrected 5-fold loop. Rows with early stopping train until the loss on a validation part of the training rows has not improved for 15 epochs.

# %%
experiments = {
    "sheet: 3 components, 10 units, SGD, 10 epochs": dict(n_components=3, epochs=10),
    "50 epochs": dict(n_components=3, epochs=50),
    "200 epochs": dict(n_components=3, epochs=200),
    "Adam (rate 0.01) with early stopping": dict(n_components=3, epochs=300, early_stopping=True, optimizer="adam", batch_size=16),
    "10 components": dict(n_components=10, epochs=300, early_stopping=True, optimizer="adam", batch_size=16),
    "all 30 features, no PCA": dict(n_components=None, epochs=300, early_stopping=True, optimizer="adam", batch_size=16),
    "all 30 features, 2 units": dict(n_components=None, epochs=300, early_stopping=True, optimizer="adam", batch_size=16, hidden=(2,)),
    "all 30 features, 64 units": dict(n_components=None, epochs=300, early_stopping=True, optimizer="adam", batch_size=16, hidden=(64,)),
    "all 30 features, two layers (32, 16)": dict(n_components=None, epochs=300, early_stopping=True, optimizer="adam", batch_size=16, hidden=(32, 16)),
    "all 30 features, 64 units, dropout 0.3": dict(n_components=None, epochs=300, early_stopping=True, optimizer="adam", batch_size=16, hidden=(64,), dropout=0.3),
    "all 30 features, 64 units, L2 penalty 0.01": dict(n_components=None, epochs=300, early_stopping=True, optimizer="adam", batch_size=16, hidden=(64,), l2=0.01),
}
rows, tuned_probability = [], {}
for label, settings in experiments.items():
    if label in ("sheet: 3 components, 10 units, SGD, 10 epochs", "50 epochs"):
        probability, accuracies = (corrected_probability, corrected_accuracy) if "10 epochs" in label else (probability_50, accuracy_50)
        run_epochs = [settings["epochs"]] * N_FOLDS
    else:
        probability, accuracies, run_epochs = cross_validate(**settings)
    tuned_probability[label] = probability
    tn, fp, fn, tp = confusion_matrix(y, probability >= 0.5).ravel()
    inputs = settings["n_components"] or 30
    hidden = settings.get("hidden", (10,))
    sizes = (inputs,) + tuple(hidden) + (1,)
    rows.append({"setting": label, "parameters": int(sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))), "mean epochs run": float(np.mean(run_epochs)),
                 "accuracy": accuracies.mean(), "sd over folds": accuracies.std(ddof=1), "malignant missed": int(fn), "benign flagged": int(fp),
                 "ROC AUC": roc_auc_score(y, probability), "log loss": float(-np.mean(y * np.log(np.clip(probability, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - probability, 1e-7, 1))))})
tuning_table = pd.DataFrame(rows).set_index("setting")
display(tuning_table.round(4))

# %%
# For reference, logistic regression on all 30 features with the same folds and the scaler inside the folds.
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline

folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
reference = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()), X, y, cv=folds, method="predict_proba")[:, 1]
tn, fp, fn, tp = confusion_matrix(y, reference >= 0.5).ravel()
print(f"Logistic regression: accuracy {(tp + tn) / len(y):.4f} | malignant missed {fn} | benign flagged {fp} | ROC AUC {roc_auc_score(y, reference):.4f} | "
      f"log loss {float(-np.mean(y * np.log(np.clip(reference, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - reference, 1e-7, 1)))):.4f} | parameters 31")

# %% [markdown]
# **Task. Tune the hyperparameters in MLP to achieve a better performance.**
#
# - **Training longer helps up to a point.** From 10 to 50 epochs the accuracy rises from 0.932 to 0.947 and the log loss falls from 0.254 to 0.137. Two hundred epochs, or Adam with early stopping, bring the log loss down a little further (0.119 and 0.124) without improving the accuracy.
# - **The inputs matter most.** With the same 10 hidden units, going from 3 principal components to 10 raises the accuracy from 0.935 to 0.972 and more than halves the errors, from 37 to 16. All 30 features without PCA give 0.970. Three components keep 72.6% of the variance, and the part that is thrown away evidently holds information about the diagnosis.
# - **The size of the network hardly matters.** With all 30 features, 2 hidden units (65 parameters), 10 units (321) and 64 units (2,049) give accuracies of 0.977, 0.970 and 0.974 and log losses between 0.075 and 0.077. A second hidden layer, dropout and an L2 penalty do not improve on this.
# - **The best networks equal logistic regression and do not beat it.** Logistic regression with 31 parameters reaches 0.974 with a log loss of 0.076 on the same folds. The classes are close to linearly separable in the standardised features, so a hidden layer has little to add.
#
# The differences among the rows from "10 components" downwards are a handful of cases out of 569 and lie within the spread across folds (standard deviations of 1.3 to 2.2 points). The project stage `experiments/06_keras_mlp.py` repeats the comparison against tuned logistic regression on 20 folds, with paired intervals.

# %% [markdown]
# ### C. `ModelCheckpoint`, saving the best model with a validation set
#
# The rows are split three ways for this. 20% are set aside as test rows and never shown to the training. The rest is divided into rows used for fitting and a validation part. `ModelCheckpoint` watches the loss on the validation part and writes the model to a file each time that loss reaches a new minimum. Training runs for a fixed 150 epochs with a larger network, so that there is something to see.

# %%
development_index, test_index = train_test_split(np.arange(len(y)), test_size=0.2, random_state=1, stratify=y)
fit_index, validation_index = train_test_split(development_index, test_size=0.25, random_state=SEED, stratify=y.iloc[development_index])
split_scaler = StandardScaler().fit(X.iloc[fit_index])
a_fit, a_validation, a_test = (split_scaler.transform(X.iloc[rows]) for rows in (fit_index, validation_index, test_index))
b_fit, b_validation, b_test = (y.iloc[rows].to_numpy() for rows in (fit_index, validation_index, test_index))
print("Rows for fitting", len(fit_index), "| validation", len(validation_index), "| test", len(test_index))

class TestAccuracy(keras.callbacks.Callback):
    """Records the accuracy on the test rows after every epoch. Used only to draw the curve afterwards."""
    def on_train_begin(self, logs=None):
        self.values = []
    def on_epoch_end(self, epoch, logs=None):
        self.values.append(float(self.model.evaluate(a_test, b_test, verbose=0)[1]))

keras.utils.set_random_seed(SEED)
network = build_model(n_inputs=30, hidden=(64, 32), optimizer="adam", learning_rate=0.01)
checkpoint_path = str(WORK / "best_model.keras")
checkpoint_cb = keras.callbacks.ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True)
test_curve = TestAccuracy()
long_history = network.fit(a_fit, b_fit, epochs=150, batch_size=16, validation_data=(a_validation, b_validation), callbacks=[checkpoint_cb, test_curve], verbose=0)

long_curve = pd.DataFrame(long_history.history)
long_curve.index = long_curve.index + 1
best_epoch = int(long_curve["val_loss"].idxmin())
best_model = keras.models.load_model(checkpoint_path)
last_loss, last_accuracy = network.evaluate(a_test, b_test, verbose=0)
best_loss, best_accuracy = best_model.evaluate(a_test, b_test, verbose=0)
print(f"Lowest validation loss {long_curve['val_loss'].min():.4f} at epoch {best_epoch}. Validation loss at epoch 150: {long_curve['val_loss'].iloc[-1]:.4f}")
print(f"Training loss at epoch {best_epoch}: {long_curve.loc[best_epoch, 'loss']:.4f} | at epoch 150: {long_curve['loss'].iloc[-1]:.6f}")
print(f"Model after the last epoch, on the test rows: loss {last_loss:.4f}, accuracy {last_accuracy:.4f}")
print(f"Model restored from the checkpoint, on the test rows: loss {best_loss:.4f}, accuracy {best_accuracy:.4f}")
print("Loss in the epochs around the checkpoint:")
display(long_curve.loc[max(best_epoch - 4, 1):best_epoch + 4, ["loss", "val_loss"]].rename(columns={"loss": "training loss", "val_loss": "validation loss"}).T.round(4))
early = long_curve.loc[:20, "val_loss"]
print(f"Validation loss in the first 20 epochs: lowest {early.min():.4f}, highest {early.max():.4f} | in epochs 21 to 150: lowest {long_curve.loc[21:, 'val_loss'].min():.4f}, "
      f"highest {long_curve.loc[21:, 'val_loss'].max():.4f}")

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(long_curve.index, long_curve["loss"], label="training loss")
ax.plot(long_curve.index, long_curve["val_loss"], label="validation loss")
ax.axvline(best_epoch, color="#666666", ls="--", lw=1)
ax.text(best_epoch + 1, ax.get_ylim()[1] * 0.92, f"checkpoint kept from epoch {best_epoch}", fontsize=9)
ax.set_xlabel("Epoch"); ax.set_ylabel("Binary cross-entropy"); ax.legend(frameon=False, loc="center right")
plt.show()

# %% [markdown]
# **Task. Check how to use `ModelCheckpoint` to save the best model using a validation set.**
#
# `ModelCheckpoint(filepath, monitor="val_loss", save_best_only=True)` writes the model to the file each time the monitored quantity reaches a new best value. After training, the file holds the model of the best epoch, whatever happened later.
#
# Here the validation loss is lowest at epoch 12 (0.036) and stands at 0.180 at epoch 150, while the training loss keeps falling to practically zero. The network of 64 and 32 units memorises the 341 training rows and becomes more and more certain about them. From epoch 21 onwards the validation loss never falls below 0.147.
#
# The lowest value is a dip of a single epoch. The validation loss is 0.240 at epoch 11, 0.036 at epoch 12 and 0.120 at epoch 13. The training loss rises over the same epochs, from 0.010 at epoch 10 to 0.037 at epoch 12, which points to large steps of the optimiser at that point. The weights after epoch 12 happened to suit the validation rows. A smaller learning rate than 0.01 would be the first thing to try for a steadier curve. It was not tried here.
#
# On the test rows the model of the last epoch has a loss of 0.430 and the checkpointed model a loss of 0.149, about a third of it. The accuracies are close, 0.947 against 0.956, which is one test case. Overfitting damages the probabilities here much more than the predicted classes. The late model makes about the same errors and makes them with near certainty.
#
# The validation part has to be separate from the test rows. The checkpoint is chosen because it looks best on the validation part, so its validation loss (0.036) is an optimistic figure, and the single-epoch dip makes it more so. Its loss on the test rows (0.149) is four times as high and is the figure to report.

# %% [markdown]
# ### D. `EarlyStopping`, ending the training before the network overfits
#
# The same network and the same three-way split, now with `EarlyStopping`. It watches the same validation loss, ends the training when the loss has not improved for 15 epochs, and with `restore_best_weights=True` puts the weights of the best epoch back.

# %%
keras.utils.set_random_seed(SEED)
network = build_model(n_inputs=30, hidden=(64, 32), optimizer="adam", learning_rate=0.01)
early_stopping_cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
stopped_history = network.fit(a_fit, b_fit, epochs=150, batch_size=16, validation_data=(a_validation, b_validation), callbacks=[early_stopping_cb], verbose=0)
stopped_loss, stopped_accuracy = network.evaluate(a_test, b_test, verbose=0)
print(f"Epochs run: {len(stopped_history.history['loss'])} with a limit of 150 | weights restored from epoch {early_stopping_cb.best_epoch + 1} | "
      f"validation loss there {min(stopped_history.history['val_loss']):.4f}")
print(f"On the test rows: loss {stopped_loss:.4f}, accuracy {stopped_accuracy:.4f} (checkpoint model of section C: loss {best_loss:.4f}, accuracy {best_accuracy:.4f})")

# %%
# The shortcut that the loop of the sheet invites. If the test rows are passed as validation data, the best epoch can be picked on them.
test_accuracy_by_epoch = np.array(test_curve.values)
picked_on_test = int(test_accuracy_by_epoch.argmax()) + 1
print(f"Test accuracy at the epoch chosen on the validation part (epoch {best_epoch}): {test_accuracy_by_epoch[best_epoch - 1]:.4f}")
print(f"Highest test accuracy at any of the 150 epochs (epoch {picked_on_test}): {test_accuracy_by_epoch.max():.4f}")
print(f"Lowest: {test_accuracy_by_epoch.min():.4f} | at the last epoch: {test_accuracy_by_epoch[-1]:.4f} | one test case is worth {1 / len(b_test):.4f}")

# %% [markdown]
# **Task. Check how to use `EarlyStopping` to avoid model overfitting.**
#
# `EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)` ends the training when the validation loss has not improved for 15 epochs and puts back the weights of the best epoch. It stopped after 27 epochs, with a limit of 150, and restored epoch 12. The result on the test rows is identical to that of the checkpointed model (loss 0.149, accuracy 0.956), reached with less than a fifth of the computation.
#
# The two callbacks do the same job in different ways. `ModelCheckpoint` trains to the end and keeps the best model on disk. `EarlyStopping` stops soon after the best epoch. They are often used together. `patience` should be long enough to ride out the noise of the validation loss. The monitored quantity should be the loss, because accuracy moves in steps of one case, and Lab 4 showed what happens when a stopping rule watches it.
#
# **The shortcut that the loop of the sheet invites.** If the test rows are passed as `validation_data` and a callback monitors them, the reported score is chosen on the test rows. On this split the accuracy on the test rows varies between 0.939 and 0.974 over the 150 epochs. The epoch chosen on the validation part gives 0.956. The best of the 150 epochs gives 0.974, two test cases more, and that best epoch is the first one. No stopping rule would have picked it in advance, so reporting 0.974 would be reporting a number chosen on the test rows. The project stage `experiments/06_keras_mlp.py` measures this inflation over ten folds.

# %% [markdown]
# ### E. A GPU in Colab

# %%
print("GPUs visible to TensorFlow in this run:", tf.config.list_physical_devices("GPU"))
print("Devices:", [device.name for device in tf.config.list_physical_devices()])

# %% [markdown]
# **Task. Check how to switch on a GPU in Colab.**
#
# In Colab the option is called `Change runtime type`. The Colab FAQ gives the path `Runtime > Change Runtime Type`. The Gemma setup page of Google AI for Developers gives a second one, the arrow for additional connection options at the upper right of the Colab window. Under `Hardware accelerator` a GPU is selected, and that page names `T4 GPU`. The FAQ adds that the types of GPU on offer vary over time and that Colab makes no promise about the resources it provides.
#
# `tf.config.list_physical_devices('GPU')` shows whether TensorFlow sees a GPU. It returns an empty list on a CPU runtime, as in this run. The code does not change. The TensorFlow guide states that TensorFlow code and Keras models run on a single GPU with no code changes.
#
# For this lab a GPU is unlikely to help. The network has 51 parameters and the data 569 rows, so every training step is tiny and most of the time goes into overhead. A GPU pays off with large models and large batches. This could not be timed here, since the run had no GPU.
#
# Sources, read in December 2026. Colab FAQ, research.google.com/colaboratory/faq.html. Gemma setup page of Google AI for Developers, ai.google.dev/gemma/docs/setup. TensorFlow guide "Use a GPU", tensorflow.org/guide/gpu.

# %% [markdown]
# ## 9. Answers to the questions and tasks of the sheet
#
# | Question or task in the sheet | Short answer | Section |
# |---|---|---|
# | Why feature normalisation in ANN | On the original units all ten hidden units switch off and the network predicts benign for every case (0.627). Normalised, it reaches 0.963 in the same 20 epochs | 1B |
# | Build the MLP, try different structures | 3 inputs, 10 ReLU units, 1 sigmoid output, 51 parameters. Other structures in section 8B | 2, 8B |
# | Compile and save the initial weights | Binary cross-entropy, SGD at a rate of 0.01, accuracy as a reported metric | 3 |
# | Quick test on an 80/20 split | 0.956 after 50 epochs, with the loss still falling | 4 |
# | K-fold cross-validation | Mean 0.933 with the loop of the sheet and 0.932 with a corrected loop. The folds of the sheet follow the file order | 5 |
# | Prediction with a saved model | `predict` returns probabilities of class 1. `load_model` restores the whole model from the file | 6 |
# | TensorBoard, different numbers of epochs | Curves read back from the logs. Accuracy 0.932, 0.947 and 0.944 after 10, 50 and 200 epochs | 7 |
# | Other evaluation metrics | Recall 0.925, specificity 0.961, precision 0.933, F1 0.929, AUC 0.988 for the lab network at 50 epochs | 8A |
# | Tune the hyperparameters | The number of inputs matters most (0.935 with 3 components, 0.972 with 10). The best networks equal logistic regression (0.974) | 8B |
# | `ModelCheckpoint` with a validation set | Best epoch 12, a dip of one epoch. Test loss 0.149 for the checkpoint against 0.430 for the last epoch | 8C |
# | `EarlyStopping` | Stops after 27 epochs and restores epoch 12, with the same test result | 8D |
# | GPU in Colab | `Change runtime type`, then a GPU as hardware accelerator. Unlikely to help a network of this size | 8E |
#
# **Weaknesses of the sheet's workflow that this notebook corrects.**
#
# 1. Scaler and PCA fitted on all rows before the folds. They are moved inside the folds.
# 2. Folds in file order, with 60% down to 23% malignant cases. Stratified, shuffled folds are used.
# 3. One compiled model reused across folds through saved weights. This resets plain SGD and does not reset Adam. A new model is built for every fold.
# 4. The test fold passed as validation data. A validation part is cut from the training rows.
# 5. Ten epochs, where the loss is still falling after 50.
# 6. Accuracy as the only metric.
#
# On these data the corrections change the reported mean accuracy by 0.2 points. They matter for what can be trusted when the model, the callbacks or the data change.
