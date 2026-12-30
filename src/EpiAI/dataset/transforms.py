"""
Data transformations for the preprocessing pipeline.

Every transform is a ``Transform`` subclass with optional ``fit``,
required ``transform``, and optional ``inverse``.

``SlidingWindow`` is NOT a ``Transform`` — it converts a 2-D DataFrame
into 3-D numpy arrays and is applied *after* all other transforms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Transform
from .container import _columns


def _numeric_columns(transform, df):
    """Numeric identifiers are keys even when the feature list is inferred."""
    entity_col = getattr(transform, "_entity_col", None)
    names = transform.columns
    if names is None:
        names = df.select_dtypes(include=[np.number]).columns
    return [c for c in names if c in df.columns and c != entity_col]


# ============================================================================
# Identity (no-op)
# ============================================================================


class Identity(Transform):
    """No transformation — pass-through."""

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def inverse(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


# ============================================================================
# StandardScaler  —  (x - μ) / σ
# ============================================================================


class StandardScaler(Transform):
    """Z-score standardization.

    Fits mean / std on the *training* split (via ``fit``), then
    applies to any split.

    Parameters
    ----------
    columns : list of str or None
        Columns to standardize.  When *None*, all numeric columns.
    with_mean : bool, optional
        Center before scaling (default ``True``).
    with_std : bool, optional
        Divide by standard deviation (default ``True``).
    eps : float, optional
        Small constant to avoid division by zero (default ``1e-8``).
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        with_mean: bool = True,
        with_std: bool = True,
        eps: float = 1e-8,
    ) -> None:
        self.columns = columns
        self.with_mean = with_mean
        self.with_std = with_std
        self.eps = eps
        self.mean_: pd.Series | None = None
        self.std_: pd.Series | None = None

    def fit(
        self,
        df: pd.DataFrame,
        target_cols: list[str] | None = None,
        feature_cols: list[str] | None = None,
    ) -> StandardScaler:
        cols = self._resolve_columns(df)
        self.mean_ = df[cols].mean()
        self.std_ = df[cols].std().fillna(0.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self._resolve_columns(df)
        df = df.copy()
        if self.with_mean:
            df[cols] = df[cols] - self.mean_[cols].values
        if self.with_std:
            df[cols] = df[cols] / (self.std_[cols].values + self.eps)
        return df

    def inverse(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self._resolve_columns(df)
        df = df.copy()
        if self.with_std:
            df[cols] = df[cols] * (self.std_[cols].values + self.eps)
        if self.with_mean:
            df[cols] = df[cols] + self.mean_[cols].values
        return df

    def _resolve_columns(self, df: pd.DataFrame) -> list[str]:
        return _numeric_columns(self, df)


# ============================================================================
# RobustScaler  —  (x - median) / IQR
# ============================================================================


class RobustScaler(Transform):
    """Robust standardization using median and IQR.

    Parameters
    ----------
    columns : list of str or None
        Columns to scale.  When *None*, all numeric columns.
    with_centering : bool, optional
        Center by median (default ``True``).
    with_scaling : bool, optional
        Scale by IQR (default ``True``).
    quantile_range : tuple, optional
        Lower / upper quantile for IQR (default ``(25, 75)``).
    eps : float, optional
        Small constant to avoid division by zero (default ``1e-8``).
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        with_centering: bool = True,
        with_scaling: bool = True,
        quantile_range: tuple[float, float] = (25.0, 75.0),
        eps: float = 1e-8,
    ) -> None:
        self.columns = columns
        self.with_centering = with_centering
        self.with_scaling = with_scaling
        self.quantile_range = quantile_range
        self.eps = eps
        self.center_: pd.Series | None = None
        self.scale_: pd.Series | None = None

    def fit(
        self,
        df: pd.DataFrame,
        target_cols: list[str] | None = None,
        feature_cols: list[str] | None = None,
    ) -> RobustScaler:
        cols = self._resolve_columns(df)
        self.center_ = df[cols].median()
        lower = df[cols].quantile(self.quantile_range[0] / 100)
        upper = df[cols].quantile(self.quantile_range[1] / 100)
        self.scale_ = upper - lower
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self._resolve_columns(df)
        df = df.copy()
        if self.with_centering:
            df[cols] = df[cols] - self.center_[cols].values
        if self.with_scaling:
            df[cols] = df[cols] / (self.scale_[cols].values + self.eps)
        return df

    def inverse(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self._resolve_columns(df)
        df = df.copy()
        if self.with_scaling:
            df[cols] = df[cols] * (self.scale_[cols].values + self.eps)
        if self.with_centering:
            df[cols] = df[cols] + self.center_[cols].values
        return df

    def _resolve_columns(self, df: pd.DataFrame) -> list[str]:
        return _numeric_columns(self, df)


# ============================================================================
# Log1pTransform  —  log(1 + x)
# ============================================================================


class Log1pTransform(Transform):
    """Apply ``log(1 + x)`` transformation.

    Parameters
    ----------
    columns : list of str or None
        Columns to transform.  When *None*, all numeric columns.
    """

    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self._resolve_columns(df)
        df = df.copy()
        df[cols] = np.log1p(df[cols].clip(lower=0))
        return df

    def inverse(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self._resolve_columns(df)
        df = df.copy()
        df[cols] = np.expm1(df[cols])
        return df

    def _resolve_columns(self, df: pd.DataFrame) -> list[str]:
        return _numeric_columns(self, df)


# ============================================================================
# BoxCoxTransform  —  Box-Cox power transform
# ============================================================================


class BoxCoxTransform(Transform):
    """Box-Cox power transform.

    Fits the ``λ`` parameter per column using ``scipy.stats.boxcox``.

    Parameters
    ----------
    columns : list of str or None
        Columns to transform.  When *None*, all numeric columns.
    lmbda : float or None, optional
        Fixed lambda.  When *None*, estimate from training data.
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        lmbda: float | dict[str, float] | None = None,
    ) -> None:
        self.columns = columns
        self.lmbda_input = lmbda
        self.lmbda_: dict[str, float] = {}

    def fit(
        self,
        df: pd.DataFrame,
        target_cols: list[str] | None = None,
        feature_cols: list[str] | None = None,
    ) -> BoxCoxTransform:
        try:
            from scipy import stats
        except ImportError as exc:
            raise ImportError("BoxCoxTransform requires scipy.") from exc

        if self.lmbda_input is not None and isinstance(self.lmbda_input, dict):
            self.lmbda_ = dict(self.lmbda_input)
            return self

        cols = self._resolve_columns(df)
        for col in cols:
            vals = df[col].clip(lower=1e-8)
            if self.lmbda_input is not None and isinstance(self.lmbda_input, (int, float)):
                self.lmbda_[col] = float(self.lmbda_input)
            else:
                _, lmbda = stats.boxcox(vals)
                self.lmbda_[col] = lmbda
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            from scipy import stats
        except ImportError as exc:
            raise ImportError("BoxCoxTransform requires scipy.") from exc

        cols = self._resolve_columns(df)
        df = df.copy()
        for col in cols:
            if col not in self.lmbda_:
                continue
            vals = df[col].clip(lower=1e-8)
            df[col] = stats.boxcox(vals, lmbda=self.lmbda_[col])
        return df

    def inverse(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self._resolve_columns(df)
        df = df.copy()
        for col in cols:
            if col not in self.lmbda_:
                continue
            lmbda = self.lmbda_[col]
            if abs(lmbda) < 1e-8:
                df[col] = np.exp(df[col])
            else:
                df[col] = np.power(df[col] * lmbda + 1, 1.0 / lmbda)
        return df

    def _resolve_columns(self, df: pd.DataFrame) -> list[str]:
        return _numeric_columns(self, df)


# ============================================================================
# SelectColumns  — keep / drop columns
# ============================================================================


class SelectColumns(Transform):
    """Keep only specified columns or drop specified columns.

    Parameters
    ----------
    keep : list of str or None, optional
        Columns to keep.
    drop : list of str or None, optional
        Columns to drop.  Ignored when ``keep`` is set.
    """

    def __init__(
        self,
        keep: list[str] | None = None,
        drop: list[str] | None = None,
    ) -> None:
        if keep is not None and drop is not None:
            raise ValueError("Specify either keep or drop, not both.")
        self.keep = keep
        self.drop = drop

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.keep is not None:
            return df[[c for c in self.keep if c in df.columns]]
        if self.drop is not None:
            return df.drop(columns=[c for c in self.drop if c in df.columns])
        return df

    def inverse(self, df: pd.DataFrame) -> pd.DataFrame:
        # Retained values were not changed.
        return df


# ============================================================================
# DateFeatures  —  extract temporal features from a datetime column
# ============================================================================


class DateFeatures(Transform):
    """Add calendar features extracted from a datetime column.

    Parameters
    ----------
    time_col : str
        Name of the datetime column.
    features : list of str, optional
        Which features to extract.
        Options: ``"year"``, ``"month"``, ``"day"``, ``"dayofweek"``,
        ``"quarter"``, ``"weekofyear"``, ``"is_month_start"``,
        ``"is_month_end"``, ``"season"``.
        Default: ``["year", "month", "dayofweek"]``.
    drop_original : bool, optional
        Remove the original time column (default ``False``).
    """

    _VALID_FEATURES = {
        "year",
        "month",
        "day",
        "dayofweek",
        "quarter",
        "weekofyear",
        "is_month_start",
        "is_month_end",
        "season",
    }

    SEASON_MAP = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}

    def __init__(
        self,
        time_col: str,
        features: list[str] | None = None,
        drop_original: bool = False,
    ) -> None:
        self.time_col = time_col
        self.features = features or ["year", "month", "dayofweek"]
        unknown = set(self.features) - self._VALID_FEATURES
        if unknown:
            raise ValueError(f"Unknown date features: {unknown}")
        self.drop_original = drop_original

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        dt = df[self.time_col]

        for feat in self.features:
            if feat == "season":
                df["season"] = dt.dt.month.map(self.SEASON_MAP)
            elif feat == "weekofyear":
                df["weekofyear"] = dt.dt.isocalendar().week.astype(int)
            elif feat == "is_month_start":
                df["is_month_start"] = dt.dt.is_month_start.astype(int)
            elif feat == "is_month_end":
                df["is_month_end"] = dt.dt.is_month_end.astype(int)
            else:
                df[feat] = getattr(dt.dt, feat)

        if self.drop_original:
            df = df.drop(columns=[self.time_col])

        return df

    def inverse(self, df: pd.DataFrame) -> pd.DataFrame:
        """DateFeatures adds columns that don't need inverse (no-op)."""
        return df


# ============================================================================
# FeatureLag  —  add lagged versions of specified columns
# ============================================================================


class FeatureLag(Transform):
    """Add lagged values as new columns.

    For multi-entity data, pass ``entity_col`` so lagging is computed
    per entity independently (otherwise lags would leak across entity
    boundaries).

    Parameters
    ----------
    columns : list of str
        Columns to lag.
    lags : list of int
        Lag values (e.g. ``[1, 3, 6]`` for t-1, t-3, t-6).
    entity_col : str or None, optional
        When set, lags are computed per entity group.
    drop_na : bool, optional
        Drop rows with NaN introduced by lagging (default ``True``).
    suffix : str, optional
        Suffix for lag column names (default ``"_lag"``).
    """

    def __init__(
        self,
        columns: list[str],
        lags: list[int],
        entity_col: str | None = None,
        drop_na: bool = True,
        suffix: str = "_lag",
    ) -> None:
        self.columns = columns
        if any(not isinstance(lag, (int, np.integer)) or lag < 0 for lag in lags):
            raise ValueError("Lags must be nonnegative integers.")
        self.lags = sorted(lags)
        self.entity_col = entity_col
        self.drop_na = drop_na
        self.suffix = suffix

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        entity_col = self.entity_col or getattr(self, "_entity_col", None)
        groups = (
            df.groupby(entity_col, observed=True, sort=False)
            if entity_col is not None and entity_col in df
            else df
        )
        lagged = []
        for col in self.columns:
            if col not in df:
                continue
            for lag in self.lags:
                name = f"{col}{self.suffix}_{lag}"
                df[name] = groups[col].shift(lag)
                lagged.append(name)
        if self.drop_na:
            df = df.dropna(subset=lagged)
        return df

    def inverse(self, df: pd.DataFrame) -> pd.DataFrame:
        # Lagging adds features without changing the original target.
        return df


# ============================================================================
# SlidingWindow  —  converts 2-D DataFrame → 3-D numpy arrays
# ============================================================================


class SlidingWindow:
    """Convert a flat 2-D DataFrame into sliding-window 3-D arrays.

    This is NOT a ``Transform`` subclass because it changes the data
    shape fundamentally (DataFrame → numpy arrays).  It is applied
    *after* all other transforms and separately to each split.

    Parameters
    ----------
    lookback : int
        Number of past time steps to use as input.
    horizon : int
        Number of future time steps to predict.
    ahead : int, optional
        Gap between input and prediction (default ``0``).
    stride : int, optional
        Step between consecutive windows (default ``1``).
    """

    def __init__(
        self,
        lookback: int,
        horizon: int,
        ahead: int = 0,
        stride: int = 1,
    ) -> None:
        for name, value, minimum in (
            ("lookback", lookback, 1),
            ("horizon", horizon, 1),
            ("stride", stride, 1),
            ("ahead", ahead, 0),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        self.lookback = lookback
        self.horizon = horizon
        self.ahead = ahead
        self.stride = stride

    def apply(
        self,
        df: pd.DataFrame,
        target_cols: list[str],
        feature_cols: list[str] | None = None,
        time_col: str | None = None,
        entity_col: str | None = None,
        *,
        history: pd.DataFrame | None = None,
        in_frame_order: bool = False,
    ) -> WindowArrays:
        """Build windows independently per entity.

        History supplies inputs only. All target rows must come from df.
        Stride starts at the first valid target in this split for each entity.
        By default the results are grouped by entity, then by time. Set
        in_frame_order to align results with the input's first target rows.
        """
        target_cols = _columns(target_cols)
        if feature_cols is None:
            excluded = {*target_cols, time_col, entity_col}
            feature_cols = [c for c in df.select_dtypes(include=[np.number]) if c not in excluded]
        else:
            feature_cols = _columns(feature_cols)

        offset = 0 if history is None else len(history)
        rows = pd.concat([history, df], ignore_index=True) if offset else df.reset_index(drop=True)
        if entity_col is not None:
            if entity_col not in rows or rows[entity_col].isna().any():
                raise ValueError(f"Missing entity column or identifier: {entity_col!r}.")
            groups = rows.groupby(entity_col, sort=True, observed=True)
        else:
            groups = [(None, rows)]

        # Indices in rows identify whether a row is in the current split.
        # Indices within each group define that entity's actual time order.
        x_rows, y_rows = [], []
        context = self.lookback + self.ahead
        for _, group in groups:
            if time_col is not None:
                group = group.sort_values(time_col, kind="stable")
            positions = group.index.to_numpy()
            origins = np.arange(context, len(group) - self.horizon + 1, dtype=int)
            if offset:
                origins = origins[positions[origins] >= offset]
                # A custom split can interleave context and evaluation rows.
                if self.horizon > 1:
                    valid = positions[origins[:, None] + np.arange(self.horizon)] >= offset
                    origins = origins[valid.all(axis=1)]
            origins = origins[:: self.stride]
            x_rows.append(positions[origins[:, None] - context + np.arange(self.lookback)])
            y_rows.append(positions[origins[:, None] + np.arange(self.horizon)])

        x_rows = np.vstack(x_rows) if x_rows else np.empty((0, self.lookback), dtype=int)
        y_rows = np.vstack(y_rows) if y_rows else np.empty((0, self.horizon), dtype=int)
        if in_frame_order:
            order = np.argsort(y_rows[:, 0], kind="stable")
            x_rows, y_rows = x_rows[order], y_rows[order]

        times = rows[time_col].array if time_col is not None else rows.index.to_numpy()
        first = y_rows[:, 0]
        index = pd.DataFrame(
            {
                "entity": (
                    rows[entity_col].array[first] if entity_col is not None else [None] * len(first)
                ),
                "as_of": times[x_rows[:, -1]],
                "first_target_time": times[first],
                "target_times": [tuple(times[indices]) for indices in y_rows],
                "lead": [tuple(range(self.ahead + 1, self.ahead + self.horizon + 1))] * len(first),
            }
        )
        return WindowArrays(
            x=rows[feature_cols].to_numpy(dtype=np.float32)[x_rows],
            y=rows[target_cols].to_numpy(dtype=np.float32)[y_rows],
            feature_names=feature_cols,
            target_names=target_cols,
            index=index,
        )

    def apply_features_only(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
    ) -> np.ndarray:
        """Generate feature windows only (for inference where targets are unknown).

        Returns
        -------
        np.ndarray
            Shape ``(N, lookback, n_features)``.
        """
        features = []
        n = len(df)
        for i in range(0, n - self.lookback + 1, self.stride):
            features.append(df[feature_cols].iloc[i : i + self.lookback].values)
        return np.array(features, dtype=np.float32).reshape(
            len(features), self.lookback, len(feature_cols)
        )


# ============================================================================
# WindowArrays  —  result container for SlidingWindow
# ============================================================================


class WindowArrays:
    """Container for sliding-window output.

    Attributes
    ----------
    x : np.ndarray  — shape ``(n_windows, lookback, n_features)``
    y : np.ndarray  — shape ``(n_windows, horizon, n_targets)``
    feature_names : list of str
    target_names : list of str
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        target_names: list[str],
        index: pd.DataFrame | None = None,
    ) -> None:
        self.index = index
        self.x = x
        self.y = y
        self.feature_names = feature_names
        self.target_names = target_names

    def __repr__(self) -> str:
        return (
            f"WindowArrays(x={self.x.shape}, y={self.y.shape}, "
            f"features={len(self.feature_names)}, targets={len(self.target_names)})"
        )


__all__ = [
    "Identity",
    "StandardScaler",
    "RobustScaler",
    "Log1pTransform",
    "BoxCoxTransform",
    "SelectColumns",
    "DateFeatures",
    "FeatureLag",
    "SlidingWindow",
    "WindowArrays",
]
