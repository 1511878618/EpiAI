"""
Unified data containers for the EpiAI data pipeline.

``TimeSeriesData`` is the single currency that every loader produces
and every splitter / transform consumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd


def _columns(names) -> list[str]:
    if names is None:
        return []
    if isinstance(names, str):
        return [names]
    return list(names)


def validate_panel(
    frame: pd.DataFrame,
    *,
    time_col: str,
    entity_col: str | None = None,
    target_cols=None,
    feature_cols=None,
    freq: str | None = None,
) -> pd.DataFrame:
    """Return a sorted copy with one observation per entity and timestamp.

    Only specified targets/features are checked for finite numeric values.
    A requested frequency is verified independently over each entity's own
    time span. No rows are filled and entity identifiers keep their dtype.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if frame.empty:
        raise ValueError("The time series is empty.")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate column names in the time series.")
    keys = [time_col] if entity_col is None else [entity_col, time_col]
    targets, features = _columns(target_cols), _columns(feature_cols)
    if len(set(keys)) != len(keys) or set(keys).intersection(targets + features):
        raise ValueError("Time and entity columns must be distinct from targets and features.")
    for cols in (targets, features):
        if len(set(cols)) != len(cols):
            raise ValueError(f"Duplicate column names in {cols!r}.")
    missing = [c for c in dict.fromkeys(keys + targets + features) if c not in frame]
    if missing:
        raise ValueError(f"Columns not found: {missing}")

    df = frame.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="raise")
    if df[time_col].isna().any():
        raise ValueError(f"Missing timestamps in {time_col!r}.")
    if entity_col is not None:
        ids = df[entity_col]
        if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing entity identifiers in {entity_col!r}.")
    duplicated = df.duplicated(keys)
    if duplicated.any():
        example = df.loc[duplicated, keys].iloc[0].to_dict()
        raise ValueError(f"Duplicate time series key: {example}")
    for name in dict.fromkeys(targets + features):
        values = pd.to_numeric(df[name], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"Non-numeric, missing or infinite values in {name!r}.")
        df[name] = values
    df = df.sort_values(time_col, kind="stable").reset_index(drop=True)
    if freq is not None:
        groups = (
            [(None, df)]
            if entity_col is None
            else df.groupby(entity_col, observed=True, sort=False)
        )
        for entity, group in groups:
            actual = pd.DatetimeIndex(group[time_col])
            expected = pd.date_range(actual[0], periods=len(actual), freq=freq)
            if not (actual == expected).all():
                raise ValueError(
                    f"Unexpected frequency for entity {entity!r}. "
                    f"Expected a continuous {freq!r} calendar."
                )
    return df


# ============================================================================
# TimeSeriesData
# ============================================================================


@dataclass
class TimeSeriesData:
    """Core data abstraction, agnostic to the original file format.

    Attributes
    ----------
    df : pd.DataFrame
        Tabular data with at least a time column.
    time_col : str
        Name of the column holding timestamps (parsed as ``datetime``).
    target_cols : List[str]
        Names of the columns to forecast.
    feature_cols : List[str]
        Names of the input feature columns (may overlap with target_cols).
    entity_col : str or None
        When each row belongs to a distinct entity (city / region),
        name of the column holding the entity label.
    entity_values : List[str] or None
        Sorted unique entity labels (e.g. ``["北京", "上海"]``).
    covariates : Dict[str, pd.DataFrame] or None
        Optional extra data frames keyed by name (e.g. weather).
    metadata : dict
        Arbitrary key-value store (original file path, feature
        descriptions, etc.).
    """

    df: pd.DataFrame
    time_col: str
    target_cols: list[str]
    feature_cols: list[str]
    entity_col: str | None = None
    entity_values: list[str] | None = None
    covariates: dict[str, pd.DataFrame] | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.target_cols = _columns(self.target_cols)
        self.feature_cols = _columns(self.feature_cols)
        missing = [c for c in self.target_cols + self.feature_cols if c not in self.df]
        if missing:
            raise ValueError(f"Columns not found: {missing}")
        if self.entity_col is not None or self.metadata.get("freq") is not None:
            # Legacy tensor files can represent missing readings as NaNs.
            check_values = self.entity_col is not None and self.metadata.get("loader") in {
                "csv",
                "dataframe",
                "parquet",
                "feather",
            }
            self.df = validate_panel(
                self.df,
                time_col=self.time_col,
                entity_col=self.entity_col,
                target_cols=self.target_cols if check_values else None,
                feature_cols=self.feature_cols if check_values else None,
                freq=self.metadata.get("freq"),
            )
        else:
            self.df = self.df.copy()
            self.df[self.time_col] = pd.to_datetime(self.df[self.time_col])
            self.df = self.df.sort_values(self.time_col, kind="stable").reset_index(drop=True)
        if self.entity_col is not None:
            self.entity_values = sorted(self.df[self.entity_col].unique())

    def select_entities(self, entities) -> TimeSeriesData:
        """Subset a panel while keeping the original keys and column mapping."""
        if self.entity_col is None:
            raise ValueError("select_entities requires an entity column.")
        names = [entities] if pd.api.types.is_scalar(entities) else list(entities)
        if not names or len(set(names)) != len(names):
            raise ValueError("Provide one or more distinct entity identifiers.")
        unknown = [name for name in names if name not in self.entity_values]
        if unknown:
            raise ValueError(f"Unknown entities: {unknown}")
        return replace(
            self,
            df=self.df.loc[self.df[self.entity_col].isin(names)],
            metadata=self.metadata.copy(),
        )

    def series(self, entity=None) -> pd.DataFrame:
        """Get one entity's rows in chronological order, including its keys."""
        if self.entity_col is None:
            if entity is not None:
                raise ValueError("This time series has no entity column.")
            return self.df.copy()
        if entity is None and self.n_entities == 1:
            entity = self.entity_values[0]
        if entity not in self.entity_values:
            raise ValueError(f"Unknown entity: {entity!r}. Choose one of {self.entity_values}.")
        return self.df.loc[self.df[self.entity_col].eq(entity)].reset_index(drop=True)

    @property
    def n_entities(self) -> int:
        return len(self.entity_values) if self.entity_values else 1

    @property
    def time_range(self) -> tuple:
        return (self.df[self.time_col].min(), self.df[self.time_col].max())


# ============================================================================
# SplitResult
# ============================================================================


@dataclass
class SplitResult:
    """Holds the result of applying a SplitStrategy.

    Stores **row indices** into the original DataFrame for each split.
    Also stores the actual subset DataFrames for convenience.

    Attributes
    ----------
    train_idx : np.ndarray
        Integer indices of training rows.
    val_idx : np.ndarray
        Integer indices of validation rows.
    test_idx : np.ndarray
        Integer indices of test rows.
    train_data : TimeSeriesData or None
        Subset copy for the training split.
    val_data : TimeSeriesData or None
        Subset copy for the validation split.
    test_data : TimeSeriesData or None
        Subset copy for the test split.
    """

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_data: pd.DataFrame | None = None
    val_data: pd.DataFrame | None = None
    test_data: pd.DataFrame | None = None

    @property
    def n_train(self) -> int:
        return len(self.train_idx)

    @property
    def n_val(self) -> int:
        return len(self.val_idx)

    @property
    def n_test(self) -> int:
        return len(self.test_idx)


# ============================================================================
# WindowBundle — output of the sliding-window transform
# ============================================================================


@dataclass
class WindowBundle:
    """Container for sliding-window arrays, one per split.

    Each array has shape ``(n_windows, lookback, n_features)`` for
    encoder input and ``(n_windows, horizon, n_targets)`` for decoder
    target.
    """

    train_x: np.ndarray | None = None
    train_y: np.ndarray | None = None
    train_x_mark: np.ndarray | None = None
    train_y_mark: np.ndarray | None = None

    val_x: np.ndarray | None = None
    val_y: np.ndarray | None = None
    val_x_mark: np.ndarray | None = None
    val_y_mark: np.ndarray | None = None

    test_x: np.ndarray | None = None
    test_y: np.ndarray | None = None
    test_x_mark: np.ndarray | None = None
    test_y_mark: np.ndarray | None = None

    x_scaler: object | None = None
    y_scaler: object | None = None


__all__ = [
    "TimeSeriesData",
    "validate_panel",
    "SplitResult",
    "WindowBundle",
]
