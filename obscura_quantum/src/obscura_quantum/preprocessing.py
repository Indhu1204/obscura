"""Training-only imputation, quantile clipping, and angle mapping."""

from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler


class AnglePreprocessor:
    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99):
        if not 0 <= lower_quantile < upper_quantile <= 1:
            raise ValueError("Invalid clipping quantiles")
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = MinMaxScaler(feature_range=(0.0, np.pi,))
        self.clip_lower_: np.ndarray | None = None
        self.clip_upper_: np.ndarray | None = None

    def fit(self, training_features: np.ndarray) -> "AnglePreprocessor":
        x = np.asarray(training_features, dtype=np.float64)
        if x.ndim != 2 or not len(x):
            raise ValueError("training_features must be a nonempty 2D matrix")
        imputed = self.imputer.fit_transform(x)
        if not np.isfinite(imputed).all():
            raise ValueError("Non-finite values remain after imputation")
        self.clip_lower_ = np.quantile(imputed, self.lower_quantile, axis=0)
        self.clip_upper_ = np.quantile(imputed, self.upper_quantile, axis=0)
        clipped = np.clip(imputed, self.clip_lower_, self.clip_upper_)
        self.scaler.fit(clipped)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        if self.clip_lower_ is None or self.clip_upper_ is None:
            raise RuntimeError("Preprocessor must be fitted on training data first")
        x = self.imputer.transform(np.asarray(features, dtype=np.float64))
        x = np.clip(x, self.clip_lower_, self.clip_upper_)
        mapped = self.scaler.transform(x)
        if not np.isfinite(mapped).all():
            raise ValueError("Angle mapping produced non-finite values")
        return np.clip(mapped, 0.0, np.pi)

    def metadata(self, feature_names: tuple[str, ...]) -> dict:
        if self.clip_lower_ is None or self.clip_upper_ is None:
            raise RuntimeError("Preprocessor has not been fitted")
        return {
            "feature_names_order": list(feature_names),
            "fit_partition": "chronological training window only",
            "imputer": "SimpleImputer(strategy=median, keep_empty_features=True)",
            "clip_quantiles": [self.lower_quantile, self.upper_quantile],
            "clip_lower": self.clip_lower_.tolist(),
            "clip_upper": self.clip_upper_.tolist(),
            "angle_range": [0.0, float(np.pi)],
            "pca": False,
        }
