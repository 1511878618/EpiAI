"""
Train / validation / test splitting strategies.

Every strategy returns a ``SplitResult`` containing the row indices
(and optionally the subset DataFrames) for each split.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .base import SplitStrategy
from .container import SplitResult, TimeSeriesData


# ============================================================================
# TimeSplit  — split by a time threshold
# ============================================================================

class TimeSplit(SplitStrategy):
    """Split chronologically by time.

    In a panel, ratio boundaries fall on distinct timestamps shared by
    all entities. A single cutoff reserves the remainder for validation.
    For no validation, set val_ratio=0 or val_end=train_end.

    Parameters
    ----------
    train_end : str or pd.Timestamp or None, optional
        End of training period (exclusive).  Rows with time < *train_end*
        go to training.  When *None*, infer from ``train_ratio``.
    val_end : str or pd.Timestamp or None, optional
        End of validation period (exclusive).  Rows with
        ``train_end <= time < val_end`` go to validation.
        When *None*, all remaining rows go to validation.
    train_ratio : float or None, optional
        Fraction of time points to use for training (alternative to ``train_end``).
        Ignored when ``train_end`` is set.
    val_ratio : float or None, optional
        Fraction of time points to use for validation (alternative to ``val_end``).
        Ignored when ``val_end`` is set.
    """

    def __init__(
        self,
        train_end: Optional[Union[str, pd.Timestamp]] = None,
        val_end: Optional[Union[str, pd.Timestamp]] = None,
        train_ratio: Optional[float] = None,
        val_ratio: Optional[float] = None,
    ) -> None:
        self.train_end = pd.Timestamp(train_end) if train_end else None
        self.val_end = pd.Timestamp(val_end) if val_end else None
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

    def split(self, data: TimeSeriesData) -> SplitResult:
        df = data.df
        n = len(df)

        if self.train_end is None and self.train_ratio is not None:
            if self.val_end is not None:
                raise ValueError("val_end requires train_end.")
            if not 0 < self.train_ratio <= 1:
                raise ValueError("train_ratio must be in (0, 1].")
            if self.train_ratio == 1:
                return NoSplit().split(data)
            if self.val_ratio is not None and not 0 <= self.val_ratio <= 1 - self.train_ratio + 1e-12:
                raise ValueError("val_ratio must be nonnegative and train_ratio + val_ratio <= 1.")

            # The sorted data can have a different entity count at each date.
            # Compute both boundaries on the shared calendar before selecting rows.
            panel = data.entity_col is not None
            positions = (pd.factorize(df[data.time_col])[0] if panel else np.arange(n))
            periods = positions[-1] + 1 if n else 0
            start = max(1, int(periods * self.train_ratio + (1e-12 if panel else 0)))
            if self.val_ratio is None:
                end = periods
            elif self.val_ratio == 0:
                end = start
            elif panel:
                end = max(start, int(periods * (self.train_ratio + self.val_ratio) + 1e-12))
            else:
                # Preserve the historical rounding rule for a single series.
                end = start + int(periods * self.val_ratio)
            return SplitResult(
                train_idx=np.flatnonzero(positions < start),
                val_idx=np.flatnonzero((positions >= start) & (positions < end)),
                test_idx=np.flatnonzero(positions >= end),
            )

        # ── Date mode: time-threshold based ─────────────────────────
        time = df[data.time_col]

        if self.train_end is None:
            raise ValueError("Either train_end or train_ratio must be provided.")

        train_end = pd.Timestamp(self.train_end)
        train_mask = time < train_end
        train_idx = np.where(train_mask)[0]

        if self.val_end is not None:
            val_end = pd.Timestamp(self.val_end)
            if val_end < train_end:
                raise ValueError("val_end cannot be earlier than train_end.")
            val_mask = (time >= train_end) & (time < val_end)
            test_mask = time >= val_end
        else:
            # No val_end → everything after train_end is validation
            val_mask = time >= train_end
            test_mask = pd.Series([False] * n)

        val_idx = np.where(val_mask)[0]
        test_idx = np.where(test_mask)[0]

        return SplitResult(
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
        )


# ============================================================================
# EntitySplit  — split by entity (city / region)
# ============================================================================

class EntitySplit(SplitStrategy):
    """Split by entity column.  All time points of an entity stay together.

    Parameters
    ----------
    train_entities : list of str
        Entity labels assigned to the training set.
    val_entities : list of str
        Entity labels assigned to the validation set.
    test_entities : list of str
        Entity labels assigned to the test set.
    """

    def __init__(
        self,
        train_entities: List[str],
        val_entities: List[str],
        test_entities: List[str],
    ) -> None:
        self.train_entities = train_entities
        self.val_entities = val_entities
        self.test_entities = test_entities

    def split(self, data: TimeSeriesData) -> SplitResult:
        if data.entity_col is None:
            raise ValueError(
                "EntitySplit requires an entity column. "
                "Set entity_col when creating TimeSeriesData."
            )

        col = data.entity_col
        assigned = [*self.train_entities, *self.val_entities, *self.test_entities]
        if len(set(assigned)) != len(assigned):
            raise ValueError("Entities must be assigned to only one split.")
        train_idx = np.where(data.df[col].isin(self.train_entities))[0]
        val_idx = np.where(data.df[col].isin(self.val_entities))[0]
        test_idx = np.where(data.df[col].isin(self.test_entities))[0]

        return SplitResult(
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
        )


# ============================================================================
# EntityTimeSplit  — split per entity *and* per time threshold
# ============================================================================

EntityTimeMap = Dict[str, Tuple[str, str]]


class EntityTimeSplit(SplitStrategy):
    """Each entity gets its own time thresholds.

    Useful when different cities/countries have different outbreak
    timelines and you need per-entity train/val/test windows.

    Parameters
    ----------
    split_map : dict
        ``{entity_label: (train_end, val_end)}`` where each value
        is a 2-tuple of timestamps (or timestamp strings).
        Rows before ``train_end`` → train,
        ``train_end ≤ time < val_end`` → val,
        ``val_end ≤ time`` → test.
    """

    def __init__(self, split_map: EntityTimeMap) -> None:
        self.split_map = {
            k: (pd.Timestamp(v0), pd.Timestamp(v1))
            for k, (v0, v1) in split_map.items()
        }

    def split(self, data: TimeSeriesData) -> SplitResult:
        if data.entity_col is None:
            raise ValueError(
                "EntityTimeSplit requires an entity column."
            )

        df = data.df
        time_col = data.time_col
        entity_col = data.entity_col

        train_idx, val_idx, test_idx = [], [], []

        omitted = [key for key in df[entity_col].unique() if key not in self.split_map]
        if omitted:
            raise ValueError(
                f"Missing split dates for entities {omitted[:10]}. "
                "Select a subset with select_entities() before splitting."
            )
        for entity, (train_end, val_end) in self.split_map.items():
            if pd.isna(train_end) or pd.isna(val_end):
                raise ValueError(f"Missing split boundary for entity {entity!r}.")
            mask = df[entity_col] == entity
            if not mask.any():
                raise ValueError(f"Unknown entity: {entity!r}")
            if val_end < train_end:
                raise ValueError(f"val_end precedes train_end for entity {entity!r}.")
            entity_time = df[time_col]

            train_mask = mask & (entity_time < train_end)
            val_mask = mask & (entity_time >= train_end) & (entity_time < val_end)
            test_mask = mask & (entity_time >= val_end)

            train_idx.extend(np.where(train_mask)[0])
            val_idx.extend(np.where(val_mask)[0])
            test_idx.extend(np.where(test_mask)[0])

        return SplitResult(
            train_idx=np.array(sorted(train_idx), dtype=int),
            val_idx=np.array(sorted(val_idx), dtype=int),
            test_idx=np.array(sorted(test_idx), dtype=int),
        )


# ============================================================================
# CustomIndexSplit  — user provides explicit integer indices
# ============================================================================

class CustomIndexSplit(SplitStrategy):
    """Use pre-computed train / val / test indices (e.g. from a previous
    run, from a file, or from scikit-learn's ``train_test_split``).

    Parameters
    ----------
    train_idx : list of int or np.ndarray
    val_idx : list of int or np.ndarray
    test_idx : list of int or np.ndarray
    """

    def __init__(
        self,
        train_idx: Union[List[int], np.ndarray],
        val_idx: Union[List[int], np.ndarray],
        test_idx: Union[List[int], np.ndarray],
    ) -> None:
        self.train_idx = np.asarray(train_idx)
        self.val_idx = np.asarray(val_idx)
        self.test_idx = np.asarray(test_idx)

    def split(self, data: TimeSeriesData) -> SplitResult:
        n = len(data.df)
        for name, idx in [
            ("train", self.train_idx),
            ("val", self.val_idx),
            ("test", self.test_idx),
        ]:
            if len(idx) == 0:
                continue
            if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
                raise ValueError(f"{name}_idx must be a vector of integer positions.")
            if idx.min() < 0 or idx.max() >= n:
                raise ValueError(
                    f"{name}_idx has values outside [0, {n - 1}]"
                )
        rows = np.concatenate([self.train_idx, self.val_idx, self.test_idx])
        if len(rows) != len(np.unique(rows)):
            raise ValueError("A row cannot be repeated within or across splits.")
        return SplitResult(
            train_idx=self.train_idx,
            val_idx=self.val_idx,
            test_idx=self.test_idx,
        )


# ============================================================================
# NoSplit  — everything is training (for inference / full-fit)
# ============================================================================

class NoSplit(SplitStrategy):
    """Use all data as training (no validation or test)."""

    def split(self, data: TimeSeriesData) -> SplitResult:
        n = len(data.df)
        return SplitResult(
            train_idx=np.arange(n),
            val_idx=np.array([], dtype=int),
            test_idx=np.array([], dtype=int),
        )


# ============================================================================
# CrossValidationSplit — time-series aware cross-validation
# ============================================================================

class CrossValidationSplit(SplitStrategy):
    """Rolling-window cross-validation for time series.

    Each fold uses an expanding or sliding training window followed
    by a fixed-size validation horizon.

    Parameters
    ----------
    n_splits : int, optional
        Number of folds (default 5).
    val_horizon : int, optional
        Number of time steps per validation window (default ``None``:
        inferred as ``len(data) // (n_splits + 1)``).
    expanding : bool, optional
        If ``True`` (default), the training window grows.
        If ``False``, it slides (fixed-size training window).
    train_len : int or None, optional
        Fixed training window length when ``expanding=False``.
    """

    def __init__(
        self,
        n_splits: int = 5,
        val_horizon: Optional[int] = None,
        expanding: bool = True,
        train_len: Optional[int] = None,
    ) -> None:
        self.n_splits = n_splits
        self.val_horizon = val_horizon
        self.expanding = expanding
        self.train_len = train_len

    def split(self, data: TimeSeriesData) -> SplitResult:
        return next(self.folds(data))

    def folds(self, data: TimeSeriesData):
        """Yield splits in calendar steps, keeping simultaneous rows together."""
        positions = (pd.factorize(data.df[data.time_col])[0]
                     if data.entity_col is not None else np.arange(len(data.df)))
        n = positions[-1] + 1 if len(positions) else 0
        if self.n_splits < 1:
            raise ValueError("n_splits must be positive.")
        horizon = self.val_horizon if self.val_horizon is not None else n // (self.n_splits + 1)
        train_len = self.train_len if self.train_len is not None else n - self.n_splits * horizon
        if train_len < 1 or horizon < 1 or train_len + self.n_splits * horizon > n:
            raise ValueError("The requested folds do not fit the available time points.")
        for fold in range(self.n_splits):
            start = 0 if self.expanding else fold * horizon
            boundary = train_len + fold * horizon
            yield SplitResult(
                train_idx=np.flatnonzero((positions >= start) & (positions < boundary)),
                val_idx=np.flatnonzero((positions >= boundary) & (positions < boundary + horizon)),
                test_idx=np.array([], dtype=int),
            )


__all__ = [
    "TimeSplit",
    "EntitySplit",
    "EntityTimeSplit",
    "CustomIndexSplit",
    "NoSplit",
    "CrossValidationSplit",
    "EntityTimeMap",
]
