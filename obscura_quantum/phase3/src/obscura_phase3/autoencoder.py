"""Dependency-light NumPy autoencoder for continuous normalized features."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


@dataclass
class FitSummary:
    best_epoch: int
    best_validation_loss: float
    epochs_run: int
    training_seconds: float
    history: list[dict]


class DenseAutoencoder:
    """4-16-latent-16-4 MLP trained by Adam; optional supervised fraud head.

    Input and reconstruction values are in [0,1]. The encoder output is tanh.
    Training is explicit and batch based so an external chronological validation
    array can drive early stopping without adding a framework dependency.
    """

    def __init__(self, input_dim=4, hidden_dim=16, latent_dim=4, *, seed=20261212,
                 learning_rate=0.003, supervised=False, positive_weight=1.0,
                 supervised_loss_weight=0.1):
        if input_dim < 1 or hidden_dim < 2 or latent_dim < 1:
            raise ValueError("input_dim, hidden_dim and latent_dim must be positive")
        if learning_rate <= 0 or positive_weight <= 0 or supervised_loss_weight < 0:
            raise ValueError("learning_rate and positive_weight must be positive; supervised loss weight cannot be negative")
        self.input_dim, self.hidden_dim, self.latent_dim = input_dim, hidden_dim, latent_dim
        self.learning_rate, self.supervised = learning_rate, supervised
        self.positive_weight, self.supervised_loss_weight = positive_weight, supervised_loss_weight
        rng = np.random.default_rng(seed)
        def init(fan_in, fan_out):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float64)
        self.params = {
            "W1": init(input_dim, hidden_dim), "b1": np.zeros(hidden_dim),
            "W2": init(hidden_dim, latent_dim), "b2": np.zeros(latent_dim),
            "W3": init(latent_dim, hidden_dim), "b3": np.zeros(hidden_dim),
            "W4": init(hidden_dim, input_dim), "b4": np.zeros(input_dim),
        }
        if supervised:
            self.params.update({"Wc": init(latent_dim, 1), "bc": np.zeros(1)})
        self._adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._step = 0
        self.history: list[dict] = []

    def _forward(self, x):
        p = self.params
        h1_pre = x @ p["W1"] + p["b1"]
        h1 = np.maximum(h1_pre, 0.0)
        z_pre = h1 @ p["W2"] + p["b2"]
        z = np.tanh(z_pre)
        h2_pre = z @ p["W3"] + p["b3"]
        h2 = np.maximum(h2_pre, 0.0)
        out_pre = h2 @ p["W4"] + p["b4"]
        out = _sigmoid(out_pre)
        logits = (z @ p["Wc"] + p["bc"]).ravel() if self.supervised else None
        return (h1_pre, h1, z_pre, z, h2_pre, h2, out, logits)

    def encode(self, x):
        x = np.asarray(x, dtype=np.float64)
        self._validate_x(x)
        return np.tanh(np.maximum(x @ self.params["W1"] + self.params["b1"], 0.0)
                       @ self.params["W2"] + self.params["b2"])

    def reconstruct(self, x):
        x = np.asarray(x, dtype=np.float64)
        self._validate_x(x)
        return self._forward(x)[6]

    def anomaly_score(self, x):
        x = np.asarray(x, dtype=np.float64)
        return np.mean((x - self.reconstruct(x)) ** 2, axis=1)

    def fraud_score(self, x):
        if not self.supervised:
            raise RuntimeError("This autoencoder has no supervised fraud head")
        return _sigmoid(self._forward(np.asarray(x, dtype=np.float64))[7])

    def _validate_x(self, x):
        if x.ndim != 2 or x.shape[1] != self.input_dim or not np.isfinite(x).all():
            raise ValueError(f"Expected finite matrix with {self.input_dim} columns")
        if np.any(x < 0.0) or np.any(x > 1.0):
            raise ValueError("Autoencoder input must be scaled into [0,1]")

    def _loss(self, x, y=None, batch_rows=4096):
        reconstruction_sum = 0.0
        reconstruction_elements = 0
        classification_sum = 0.0
        classification_weight_sum = 0.0
        for lo in range(0, len(x), batch_rows):
            xb = x[lo:lo + batch_rows]
            out, logits = self._forward(xb)[6:8]
            reconstruction_sum += float(np.square(out - xb).sum())
            reconstruction_elements += xb.size
            if self.supervised and y is not None:
                yb = y[lo:lo + batch_rows].astype(np.float64)
                weights = np.where(yb > 0.5, self.positive_weight, 1.0)
                bce = np.logaddexp(0.0, logits) - yb * logits
                classification_sum += float(np.sum(weights * bce))
                classification_weight_sum += float(weights.sum())
        reconstruction = reconstruction_sum / max(reconstruction_elements, 1)
        classification = classification_sum / max(classification_weight_sum, 1.0)
        return reconstruction + self.supervised_loss_weight * classification

    def _gradients(self, x, y=None):
        n, d = x.shape
        p = self.params
        h1_pre, h1, z_pre, z, h2_pre, h2, out, logits = self._forward(x)
        grads = {}
        d_out_pre = (2.0 / (n * d)) * (out - x) * out * (1.0 - out)
        grads["W4"] = h2.T @ d_out_pre
        grads["b4"] = d_out_pre.sum(axis=0)
        d_h2 = d_out_pre @ p["W4"].T
        d_h2_pre = d_h2 * (h2_pre > 0)
        grads["W3"] = z.T @ d_h2_pre
        grads["b3"] = d_h2_pre.sum(axis=0)
        d_z = d_h2_pre @ p["W3"].T
        if self.supervised and y is not None:
            weights = np.where(y > 0.5, self.positive_weight, 1.0)
            weights = weights / max(float(weights.sum()), 1.0)
            d_logits = self.supervised_loss_weight * (_sigmoid(logits) - y) * weights
            grads["Wc"] = z.T @ d_logits[:, None]
            grads["bc"] = np.asarray([d_logits.sum()])
            d_z += d_logits[:, None] @ p["Wc"].T
        d_z_pre = d_z * (1.0 - z * z)
        grads["W2"] = h1.T @ d_z_pre
        grads["b2"] = d_z_pre.sum(axis=0)
        d_h1 = d_z_pre @ p["W2"].T
        d_h1_pre = d_h1 * (h1_pre > 0)
        grads["W1"] = x.T @ d_h1_pre
        grads["b1"] = d_h1_pre.sum(axis=0)
        return grads

    def _adam_update(self, grads):
        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for key, grad in grads.items():
            self._adam_m[key] = b1 * self._adam_m[key] + (1 - b1) * grad
            self._adam_v[key] = b2 * self._adam_v[key] + (1 - b2) * grad * grad
            mhat = self._adam_m[key] / (1 - b1 ** self._step)
            vhat = self._adam_v[key] / (1 - b2 ** self._step)
            self.params[key] -= self.learning_rate * mhat / (np.sqrt(vhat) + eps)

    def fit(self, x_train, x_validation, *, y_train=None, y_validation=None,
            max_epochs=40, batch_size=256, patience=6, min_delta=1e-6,
            checkpoint_path: Path | None = None, seed=20261212):
        x_train = np.asarray(x_train, dtype=np.float64)
        x_validation = np.asarray(x_validation, dtype=np.float64)
        self._validate_x(x_train); self._validate_x(x_validation)
        if self.supervised:
            if y_train is None or y_validation is None:
                raise ValueError("Fraud-aware training requires train and validation labels")
            y_train = np.asarray(y_train, dtype=np.float64).reshape(-1)
            y_validation = np.asarray(y_validation, dtype=np.float64).reshape(-1)
            if len(y_train) != len(x_train) or len(y_validation) != len(x_validation):
                raise ValueError("Label and feature row counts differ")
            if not np.isin(y_train, [0, 1]).all() or not np.isin(y_validation, [0, 1]).all():
                raise ValueError("Fraud labels must be encoded as 0/1")
        rng = np.random.default_rng(seed)
        best_loss, best_epoch, stale = float("inf"), 0, 0
        best_params = None
        start = time.perf_counter()
        self.history = []
        for epoch in range(1, max_epochs + 1):
            order = rng.permutation(len(x_train))
            for lo in range(0, len(order), batch_size):
                ix = order[lo:lo + batch_size]
                grads = self._gradients(x_train[ix], y_train[ix] if self.supervised else None)
                if not all(np.isfinite(g).all() for g in grads.values()):
                    raise FloatingPointError("Non-finite autoencoder gradient")
                self._adam_update(grads)
            val_loss = self._loss(x_validation, y_validation if self.supervised else None)
            if not np.isfinite(val_loss):
                raise FloatingPointError("Non-finite validation reconstruction/objective loss")
            self.history.append({"epoch": epoch, "validation_loss": float(val_loss)})
            if val_loss < best_loss - min_delta:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                best_params = {k: v.copy() for k, v in self.params.items()}
                if checkpoint_path is not None:
                    np.savez(checkpoint_path, **best_params, best_epoch=np.asarray(epoch),
                             validation_loss=np.asarray(val_loss))
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_params is None:
            raise RuntimeError("No finite best autoencoder checkpoint was produced")
        self.params = best_params
        elapsed = time.perf_counter() - start
        return FitSummary(best_epoch, float(best_loss), len(self.history), elapsed, self.history)
