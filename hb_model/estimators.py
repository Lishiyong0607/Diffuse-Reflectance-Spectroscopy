"""Importable dimension-safe estimators used in serialized pipelines."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA


class SafePCA(BaseEstimator, TransformerMixin):
    """PCA that caps the requested components at the fitted matrix dimensions."""

    def __init__(self, n_components=2, random_state=None):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        n_samples, n_features = np.asarray(X).shape
        requested = n_features if self.n_components is None else int(self.n_components)
        self.effective_n_components_ = max(1, min(requested, n_samples, n_features))
        self.model_ = PCA(n_components=self.effective_n_components_, random_state=self.random_state)
        self.model_.fit(X, y)
        return self

    def transform(self, X):
        if not hasattr(self, "model_"):
            raise RuntimeError("SafePCA is not fitted.")
        return self.model_.transform(X)


class SafePLSRegression(BaseEstimator, RegressorMixin):
    """PLS regression that caps components at the fitted matrix dimensions."""

    def __init__(self, n_components=2, scale=False, max_iter=1000):
        self.n_components = n_components
        self.scale = scale
        self.max_iter = max_iter

    def fit(self, X, y):
        n_samples, n_features = np.asarray(X).shape
        requested = int(self.n_components)
        self.effective_n_components_ = max(1, min(requested, n_samples - 1, n_features))
        self.model_ = PLSRegression(
            n_components=self.effective_n_components_,
            scale=self.scale,
            max_iter=self.max_iter,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        if not hasattr(self, "model_"):
            raise RuntimeError("SafePLSRegression is not fitted.")
        return self.model_.predict(X)
