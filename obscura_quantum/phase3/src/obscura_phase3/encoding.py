"""Four-angle mappings for latent representations and anomaly ablations."""
from __future__ import annotations
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler


class LatentScaler:
    def __init__(self, latent_dim: int, clip_quantiles=(0.01, 0.99)):
        self.latent_dim = int(latent_dim)
        self.q0, self.q1 = clip_quantiles
        if latent_dim < 1 or not 0 <= self.q0 < self.q1 <= 1:
            raise ValueError("Invalid latent scaler configuration")
        self.lower_ = self.upper_ = None

    def fit(self, z_train):
        z = np.asarray(z_train, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] != self.latent_dim or not np.isfinite(z).all():
            raise ValueError("Latent scaler requires finite training latent matrix")
        self.lower_ = np.quantile(z, self.q0, axis=0)
        self.upper_ = np.quantile(z, self.q1, axis=0)
        self.span_ = np.where(self.upper_ > self.lower_, self.upper_ - self.lower_, 1.0)
        return self

    def transform(self, z):
        if self.lower_ is None:
            raise RuntimeError("LatentScaler has not been fitted")
        z = np.asarray(z, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] != self.latent_dim or not np.isfinite(z).all():
            raise ValueError("Latent input has invalid shape or non-finite values")
        return np.clip((np.clip(z, self.lower_, self.upper_) - self.lower_) / self.span_, 0, 1) * np.pi


def four_angles(latent_angles: np.ndarray) -> np.ndarray:
    """Map 4/8/16 latent angles to four qubits; >4 uses contiguous group means."""
    z = np.asarray(latent_angles, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] not in (4, 8, 16) or not np.isfinite(z).all():
        raise ValueError("Expected finite 4-, 8-, or 16-dimensional latent matrix")
    if z.shape[1] == 4:
        return z.copy()
    return z.reshape(len(z), 4, -1).mean(axis=2)


def anomaly_angles(latent_angles, anomaly_scaled):
    """Encode all 4 latent angles plus anomaly score into 4 angles.

    The anomaly angle is averaged with each corresponding latent angle. Thus all
    five inputs affect all four qubit parameters, with an explicit lossy 5->4
    projection and no added qubits.
    """
    z = np.asarray(latent_angles, dtype=np.float64)
    a = np.asarray(anomaly_scaled, dtype=np.float64).reshape(-1, 1) * np.pi
    if z.ndim != 2 or z.shape[1] != 4 or len(z) != len(a):
        raise ValueError("Anomaly quantum projection requires N x 4 latents and N anomaly values")
    if not np.isfinite(z).all() or not np.isfinite(a).all():
        raise ValueError("Quantum angle inputs must be finite")
    return np.clip((z + a) / 2.0, 0.0, np.pi)


def fit_classical_scaler(x_train):
    """Standardize classifier representations using training rows only."""
    return StandardScaler().fit(np.asarray(x_train, dtype=np.float64))


def fit_anomaly_scaler(error_train):
    """Robustly map training-only reconstruction errors to [0,1]."""
    x = np.asarray(error_train, dtype=np.float64).reshape(-1, 1)
    scaler = MinMaxScaler((0.0, 1.0), clip=True).fit(x)
    return scaler
