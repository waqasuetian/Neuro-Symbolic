"""CNN-LSTM feature extractor (manuscript Table 2) with explicit class-imbalance handling.

Changes from the legacy code (audit items 1, 12; reviewer 1 V1):
  * one architecture and one training recipe for both datasets
  * the imbalance strategy is a config choice: none | weighted_ce | focal | balanced_sampler
  * early stopping and checkpoint selection on VALIDATION PATIENTS (never the test set)
  * a single sigmoid output (equivalent to the two-class softmax) so AUROC can be monitored
  * training streams windows from the cache, so the corpus never has to fit in memory
"""
from __future__ import annotations

import math
import random
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        keras.utils.set_random_seed(seed)
    except AttributeError:
        pass


def cnn_lstm_trunk(inp):
    """Shared CNN-LSTM trunk (manuscript Table 2) up to the 128-d deep features."""
    x = inp
    for filters, kernel, pool in ((32, 7, 4), (64, 5, 4), (128, 3, 2)):
        x = layers.Conv1D(filters, kernel, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool)(x)
        x = layers.Dropout(0.5)(x)
    x = layers.LSTM(128)(x)
    return layers.Dense(128, activation="relu", name="deep_features")(x)


def build_cnn_lstm(input_shape=(1024, 19)) -> keras.Model:
    inp = keras.Input(shape=input_shape, name="eeg_window")
    feats = cnn_lstm_trunk(inp)
    x = layers.BatchNormalization()(feats)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid", name="seizure_prob")(x)
    return keras.Model(inp, out, name="cnn_lstm")


def focal_loss(alpha: float = 0.25, gamma: float = 2.0):
    """Binary focal loss (Lin et al., 2017); alpha weights the seizure class."""
    def loss(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, tf.shape(y_pred)), y_pred.dtype)
        p = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        pt = y_true * p + (1 - y_true) * (1 - p)
        a = y_true * alpha + (1 - y_true) * (1 - alpha)
        return tf.reduce_mean(-a * tf.pow(1 - pt, gamma) * tf.math.log(pt))
    loss.__name__ = "focal_loss"
    return loss


class _ArrayCache:
    """Memory-mapped per-recording arrays with a bounded number of open files."""

    def __init__(self, max_open: int = 256):
        self.max_open = max_open
        self._d: OrderedDict = OrderedDict()

    def get(self, cache_dir: str, rec: str) -> np.ndarray:
        key = (cache_dir, rec)
        if key in self._d:
            self._d.move_to_end(key)
            return self._d[key]
        arr = np.load(Path(cache_dir) / "arrays" / f"{rec}.npy", mmap_mode="r")
        self._d[key] = arr
        if len(self._d) > self.max_open:
            self._d.popitem(last=False)
        return arr


class WindowBatches(keras.utils.Sequence):
    """Batches of cached windows.

    mode='train' re-samples each epoch: 'balanced' keeps every seizure window plus
    `background_per_seizure` random background windows per seizure window; 'natural'
    draws a random subset with the true class ratio. mode='eval' (returns X, y) and
    mode='predict' (returns X) visit every row once, in order.
    """

    def __init__(self, rows: pd.DataFrame, batch_size: int, mode: str = "predict",
                 sampler: str = "natural", background_per_seizure: int = 3,
                 max_windows: int | None = None, seed: int = 0, **kw):
        super().__init__(**kw)
        self.cache_dir = rows["cache_dir"].to_numpy()
        self.rec = rows["recording"].to_numpy()
        self.win = rows["win_idx"].to_numpy()
        self.y = rows["y"].to_numpy().astype(np.float32)
        self.bs, self.mode, self.sampler = batch_size, mode, sampler
        self.ratio, self.max_windows = background_per_seizure, max_windows
        self.rng = np.random.default_rng(seed)
        self.arrays = _ArrayCache()
        self.order = self._sample()

    def _sample(self) -> np.ndarray:
        n = len(self.y)
        if self.mode in ("eval", "predict"):
            return np.arange(n)
        if self.sampler == "balanced":
            pos, neg = np.flatnonzero(self.y == 1), np.flatnonzero(self.y == 0)
            n_neg = min(len(neg), max(1, self.ratio * len(pos)))
            idx = np.concatenate([pos, self.rng.choice(neg, n_neg, replace=False)])
        else:
            idx = np.arange(n)
        if self.max_windows and len(idx) > self.max_windows:
            idx = self.rng.choice(idx, self.max_windows, replace=False)
        self.rng.shuffle(idx)
        return idx

    def __len__(self) -> int:
        return math.ceil(len(self.order) / self.bs)

    def __getitem__(self, i):
        idx = self.order[i * self.bs:(i + 1) * self.bs]
        X = np.stack([self.arrays.get(self.cache_dir[j], self.rec[j])[self.win[j]] for j in idx]).astype(np.float32)
        if self.mode == "predict":
            return (X,)
        return X, self.y[idx]

    def on_epoch_end(self):
        if self.mode == "train":
            self.order = self._sample()


def _subset_with_all_positives(rows: pd.DataFrame, max_n: int, rng) -> pd.DataFrame:
    if len(rows) <= max_n:
        return rows
    pos = rows[rows["y"] == 1]
    if len(pos) > max_n // 2:
        pos = pos.sample(max_n // 2, random_state=int(rng.integers(1 << 31)))
    neg = rows[rows["y"] == 0]
    neg = neg.sample(min(len(neg), max_n - len(pos)), random_state=int(rng.integers(1 << 31)))
    return pd.concat([pos, neg]).sort_index()


def train_network(train_rows: pd.DataFrame, val_rows: pd.DataFrame, ncfg: dict, outdir: Path,
                  input_shape=(1024, 19)) -> keras.Model:
    seed = int(ncfg["seed"])
    keras.backend.clear_session()
    set_seeds(seed)
    rng = np.random.default_rng(seed)
    strategy = ncfg["imbalance"]
    model = build_cnn_lstm(input_shape)
    loss = focal_loss(ncfg["focal_alpha"], ncfg["focal_gamma"]) if strategy == "focal" else "binary_crossentropy"
    class_weight = None
    if strategy == "weighted_ce":
        n, n1 = len(train_rows), int(train_rows["y"].sum())
        class_weight = {0: n / (2.0 * (n - n1)), 1: n / (2.0 * max(n1, 1))}
    sampler = "balanced" if strategy == "balanced_sampler" else "natural"
    train_seq = WindowBatches(train_rows, ncfg["batch_size"], mode="train", sampler=sampler,
                              background_per_seizure=ncfg["background_per_seizure"],
                              max_windows=ncfg["max_windows_per_epoch"], seed=seed)
    val_sub = _subset_with_all_positives(val_rows, ncfg["max_val_windows"], rng)
    val_seq = WindowBatches(val_sub, ncfg["batch_size"], mode="eval", seed=seed)
    model.compile(optimizer=keras.optimizers.Adam(ncfg["learning_rate"]), loss=loss,
                  metrics=[keras.metrics.AUC(name="auc")])
    outdir.mkdir(parents=True, exist_ok=True)
    cbs = [keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=ncfg["patience"],
                                         restore_best_weights=True),
           keras.callbacks.CSVLogger(str(outdir / "training_history.csv"))]
    model.fit(train_seq, validation_data=val_seq, epochs=ncfg["epochs"], class_weight=class_weight,
              callbacks=cbs, verbose=2)
    model.save(outdir / "network.keras")
    return model


def feature_model(model: keras.Model) -> keras.Model:
    """Same network with two outputs: the 128-d deep features and the seizure probability."""
    return keras.Model(model.input, [model.get_layer("deep_features").output, model.output])


def predict_rows(two_output_model: keras.Model, rows: pd.DataFrame, batch_size: int = 256):
    """Deep features and network seizure probability for every row (build the model once
    with feature_model() and reuse it)."""
    feats, prob = two_output_model.predict(WindowBatches(rows, batch_size, mode="predict"), verbose=0)
    return feats, prob.ravel()
