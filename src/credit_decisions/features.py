"""Leakage-safe preprocessing: every statistic is learned inside the fitted pipeline."""

from __future__ import annotations

import numpy as np
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)


def _sklearn_version() -> tuple[int, int]:
    major, minor = sklearn.__version__.split(".")[:2]
    return int(major), int("".join(ch for ch in minor if ch.isdigit()) or 0)


def make_target_encoder(random_state: int, folds: int = 5) -> TargetEncoder:
    """Cross-fitted binary target encoder, portable across scikit-learn versions
    (1.9 moved shuffling control from ``random_state`` to a ``cv`` splitter)."""
    if _sklearn_version() >= (1, 9):
        return TargetEncoder(target_type="binary",
                             cv=KFold(folds, shuffle=True, random_state=random_state))
    return TargetEncoder(target_type="binary", cv=folds, shuffle=True, random_state=random_state)


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Winsorize numeric columns at quantiles learned from the training data only."""

    def __init__(self, lower: float = 0.001, upper: float = 0.999):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):  # noqa: N803 - scikit-learn naming convention
        values = np.asarray(X, dtype=float)
        if not 0 <= self.lower < self.upper <= 1:
            raise ValueError("Quantiles must satisfy 0 <= lower < upper <= 1.")
        self.n_features_in_ = values.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        with np.errstate(all="ignore"):
            self.lower_ = np.nanquantile(values, self.lower, axis=0)
            self.upper_ = np.nanquantile(values, self.upper, axis=0)
        return self

    def transform(self, X):  # noqa: N803
        values = np.asarray(X, dtype=float)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected number of columns.")
        return np.clip(values, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def _numeric_pipe(quantiles: tuple[float, float], log: bool, scale: bool) -> Pipeline:
    steps = [("clip", QuantileClipper(*quantiles))]
    if log:
        steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True,
                                          keep_empty_features=True)))
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def linear_preprocessor(numeric, categorical, log_transform=(), winsor=(0.001, 0.999),
                        min_frequency: int = 20) -> ColumnTransformer:
    """Winsorize, log-transform skewed amounts, impute (with indicators), scale, one-hot."""
    log_cols = [c for c in numeric if c in set(log_transform)]
    plain_cols = [c for c in numeric if c not in set(log_transform)]
    transformers = []
    if plain_cols:
        transformers.append(("numeric", _numeric_pipe(winsor, False, True), plain_cols))
    if log_cols:
        transformers.append(("log_numeric", _numeric_pipe(winsor, True, True), log_cols))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=min_frequency))]), list(categorical)))
    return ColumnTransformer(transformers, remainder="drop")


def tree_preprocessor(numeric, categorical, high_cardinality=(), random_state: int = 0,
                      ) -> tuple[ColumnTransformer, list[bool]]:
    """Numeric pass-through (trees are scale-invariant; NaN handled natively), ordinal
    encoding for low-cardinality categories and cross-fitted target encoding for
    high-cardinality categories. Returns the transformer and a categorical-column mask."""
    low_card = [c for c in categorical if c not in set(high_cardinality)]
    high_card = [c for c in categorical if c in set(high_cardinality)]
    transformers, mask = [], []
    if numeric:
        transformers.append(("numeric", "passthrough", list(numeric)))
        mask += [False] * len(numeric)
    if low_card:
        transformers.append(("ordinal", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=np.nan,
            encoded_missing_value=np.nan, dtype=float), low_card))
        mask += [True] * len(low_card)
    if high_card:
        transformers.append(("target_encoded", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("encode", make_target_encoder(random_state))]),
            high_card))
        mask += [False] * len(high_card)
    return ColumnTransformer(transformers, remainder="drop"), mask


def build_preprocessor(numeric, categorical) -> ColumnTransformer:
    """Backward-compatible default preprocessor (the linear-model variant)."""
    return linear_preprocessor(list(numeric), list(categorical), min_frequency=10)
