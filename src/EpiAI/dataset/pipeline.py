"""
ForecastPipeline — high-level orchestrator.

Combines a DataLoader, SplitStrategy, optional transforms, and
SlidingWindow into a single ``run()`` call.

Usage::

    pipeline = ForecastPipeline(
        loader=CsvLoader(time_col="time", target_cols="dengue",
                         feature_cols=["temp", "humid"]),
        split=TimeSplit(train_ratio=0.6, val_ratio=0.2),
        transforms=Compose([
            Log1pTransform(columns=["dengue"]),
            StandardScaler(),
        ]),
        window=SlidingWindow(lookback=12, horizon=3),
    )
    bundle = pipeline.run("data.csv")
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from EpiAI._compat import legacy_methods

from .base import Compose, SplitStrategy, Transform
from .container import SplitResult, TimeSeriesData
from .loaders import DataLoader, _loader_for
from .transforms import (
    BoxCoxTransform,
    FeatureLag,
    Log1pTransform,
    RobustScaler,
    SlidingWindow,
    StandardScaler,
    WindowArrays,
)

# ============================================================================
# PipelineBundle — the output of ForecastPipeline.run()
# ============================================================================


@dataclass
@legacy_methods(get_X_series="get_x_series", get_X_series_inverse="get_x_series_inverse")
class PipelineBundle:
    """Everything produced by a full pipeline run.

    .. rubric:: Windowed data (transform space, for model training/eval)

    ==========  =================================================
    ``train_x``  ``(n_windows, lookback, n_features)``
    ``train_y``  ``(n_windows, horizon, n_targets)``
    ``val_x``
    ``val_y``
    ``test_x``
    ``test_y``
    ==========  =================================================

    .. rubric:: Flat DataFrames (transform space, for TS models)

    =============  ==============================================
    ``train_df``   Transformed training DataFrame (not windowed).
    ``val_df``
    ``test_df``
    =============  ==============================================

    .. rubric:: Metadata

    ================  ============================================
    ``feature_names``  List of input feature column names.
    ``target_names``   List of target column names.
    ``transforms``     Fitted ``Compose`` (or ``None``).
    ``freq``           Pandas frequency string (e.g. ``\"MS\"``, ``\"D\"``).
                       Used by models to set ``season_length`` and by
                       ``DeploymentRuntime`` for time continuity checks.
    ================  ============================================

    .. rubric:: Convenience properties

    ``n_train``  ``n_val``  ``n_test``  ``lookback``
    ``horizon``  ``n_features``  ``n_targets``

    .. rubric:: Raw series access (flat, transform space)

    ``get_y_series(split)``   y in transform space  — for TS models.
    ``get_X_series(split)``   X in transform space.

    .. rubric:: Raw series access (flat, original space)

    ``get_y_series_inverse(split)``   y back in observation units.
    ``get_X_series_inverse(split)``   X back in observation units.
    """

    data: TimeSeriesData
    split: SplitResult

    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    test_x: np.ndarray | None = None
    test_y: np.ndarray | None = None

    feature_names: list[str] = field(default_factory=list)
    target_names: list[str] = field(default_factory=list)

    transforms: Compose | None = None

    freq: str | None = None
    """Pandas frequency string (e.g. ``\"MS\"``, ``\"D\"``)."""

    train_df: pd.DataFrame | None = None
    val_df: pd.DataFrame | None = None
    test_df: pd.DataFrame | None = None

    train_index: pd.DataFrame = field(default_factory=pd.DataFrame)
    val_index: pd.DataFrame = field(default_factory=pd.DataFrame)
    test_index: pd.DataFrame = field(default_factory=pd.DataFrame)
    ahead: int = 0
    stride: int = 1

    @property
    def entity_col(self) -> str | None:
        return self.data.entity_col

    @property
    def time_col(self) -> str:
        return self.data.time_col

    def evaluation_windows(self, coverage: str = "full", split: str = "test"):
        """Return (x, y, index) for a split.

        "full" returns stored windows with a complete target horizon.
        "first_step" covers all eligible first targets, even when fewer
        than horizon observations remain. Its y has shape (N, 1, T) and
        follows the order of the corresponding split DataFrame.
        """
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test.")
        if coverage not in ("full", "first_step"):
            raise ValueError("coverage must be full or first_step.")
        if "first_target_time" not in self.train_index:
            raise ValueError("Evaluation requires a pipeline with SlidingWindow.")
        if coverage == "full" and getattr(self, f"{split}_x") is not None:
            return (
                getattr(self, f"{split}_x"),
                getattr(self, f"{split}_y"),
                getattr(self, f"{split}_index"),
            )
        window = SlidingWindow(
            lookback=self.lookback,
            horizon=1 if coverage == "first_step" else self.horizon,
            ahead=self.ahead,
            stride=self.stride,
        )
        result = _window_split(
            window,
            self.data,
            self.feature_names,
            split,
            self.train_df,
            self.val_df,
            self.test_df,
            in_frame_order=True,
        )
        return result.x, result.y, result.index

    # ── Utility methods for TimeSeries (ARIMA/ETS) models ──────────

    def get_y_series(self, split: str = "train") -> np.ndarray:
        """Return the transformed raw time series ``(T, n_targets)``.

        Unlike ``train_y`` (which is windowed into 3-D), this returns
        the **flat** sequence.  Used by TS-paradigm models.
        """
        df = getattr(self, f"{split}_df")
        if df is None:
            raise ValueError(f"No {split}_df available; pipeline may not have saved it.")
        return df[self.target_names].values.astype(np.float32)

    def get_y_series_inverse(self, split: str = "train") -> np.ndarray:
        """Return the inverse-transformed raw time series ``(T, n_targets)``.

        Unlike ``get_y_series()`` (which returns values in transform space),
        this returns values in original (observation) space by calling
        ``transforms.inverse()`` on each target column.

        Safe for repeated calls — never modifies internal state.
        """
        y = self.get_y_series(split).copy()
        if self.transforms is None:
            return y
        for i, tn in enumerate(self.target_names):
            inv_series = pd.Series(y[:, i], name=tn)
            inv_df = self.transforms.inverse(inv_series.to_frame())
            y[:, i] = inv_df[tn].values
        return y

    def get_x_series(self, split: str = "train") -> np.ndarray:
        """Return the transformed raw feature series ``(T, n_features)``."""
        df = getattr(self, f"{split}_df")
        if df is None:
            raise ValueError(f"No {split}_df available; pipeline may not have saved it.")
        return df[self.feature_names].values.astype(np.float32)

    def get_x_series_inverse(self, split: str = "train") -> np.ndarray:
        """Return the inverse-transformed raw feature series ``(T, n_features)``."""
        x = self.get_X_series(split).copy()
        if self.transforms is None:
            return x
        for i, fn in enumerate(self.feature_names):
            inv_series = pd.Series(x[:, i], name=fn)
            inv_df = self.transforms.inverse(inv_series.to_frame())
            x[:, i] = inv_df[fn].values
        return x

    @property
    def n_train(self) -> int:
        return len(self.train_x)

    @property
    def n_val(self) -> int:
        return len(self.val_x) if self.val_x is not None else 0

    @property
    def n_test(self) -> int:
        return len(self.test_x) if self.test_x is not None else 0

    @property
    def lookback(self) -> int:
        return self.train_x.shape[1] if self.train_x.ndim > 1 else 0

    @property
    def horizon(self) -> int:
        return self.train_y.shape[1] if self.train_y.ndim > 1 else 0

    @property
    def n_features(self) -> int:
        return self.train_x.shape[2] if self.train_x.ndim > 2 else 0

    @property
    def n_targets(self) -> int:
        return self.train_y.shape[2] if self.train_y.ndim > 2 else 0

    def __repr__(self) -> str:
        return (
            f"PipelineBundle(train=({self.n_train}, {self.lookback}, {self.n_features}), "
            f"val=({self.n_val}, {self.lookback}, {self.n_features}), "
            f"test=({self.n_test}, …))"
        )


# ============================================================================
# ForecastPipeline
# ============================================================================


class ForecastPipeline:
    """End-to-end data pipeline: load → split → transform → window.

    Parameters
    ----------
    loader : DataLoader
        How to read the raw data.
    split : SplitStrategy
        How to split into train/val/test.
    transforms : Transform or list of Transform or None, optional
        Transforms to apply *before* windowing.  Pass a ``Compose`` or
        a list (will be wrapped in ``Compose`` automatically).
    window : SlidingWindow or None, optional
        Sliding window configuration.  When *None*, windowing is skipped
        and the pipeline returns the transformed DataFrames instead.
    """

    def __init__(
        self,
        loader: DataLoader,
        split: SplitStrategy,
        transforms: Transform | None = None,
        window: SlidingWindow | None = None,
    ) -> None:
        self.loader = loader
        self.split_strategy = split
        self.window = window

        # Normalize transforms
        if isinstance(transforms, list):
            self.transforms = Compose(transforms)
        else:
            self.transforms = transforms

    # ── Primary entry point ──────────────────────────────────────────

    def run(self, path) -> PipelineBundle:
        """Run on a file, a DataFrame or previously loaded TimeSeriesData."""
        data = path if isinstance(path, TimeSeriesData) else self.loader.load(path)
        split = self.split_strategy.split(data)

        # ---- 1. Extract split DataFrames ----
        if len(split.train_idx) == 0:
            raise ValueError("No training observations. Check the split dates and entities.")
        train_df = data.df.iloc[split.train_idx].copy()
        val_df = data.df.iloc[split.val_idx].copy() if len(split.val_idx) > 0 else None
        test_df = data.df.iloc[split.test_idx].copy() if len(split.test_idx) > 0 else None

        # ---- 2. Fit transforms on train, apply to all ----
        if self.transforms is not None:
            has_lags = _configure_transforms(self.transforms, data.entity_col)
            self.transforms.fit(
                train_df, target_cols=data.target_cols, feature_cols=data.feature_cols
            )

            def transform(frame, history=()):
                if frame is None:
                    return None
                source = frame
                if history and has_lags:
                    source = pd.concat([*history, frame]).sort_index()
                output = self.transforms.transform(source)
                # Preserve row keys for window construction even if a
                # transform drops columns (SelectColumns, DateFeatures).
                if history and has_lags:
                    output = output.loc[output.index.isin(frame.index)]
                output = output.copy()
                for col in (data.entity_col, data.time_col):
                    if col is not None:
                        output[col] = frame.loc[output.index, col]
                return output

            test_df = transform(test_df, [train_df, val_df])
            val_df = transform(val_df, [train_df])
            train_df = transform(train_df)

            # Respect the declared feature order. Only newly generated numeric
            # columns may be added; unused fields are never inferred as inputs.
            numeric = train_df.select_dtypes(include=[np.number]).columns
            resolved_feature_cols = [c for c in data.feature_cols if c in numeric]
            resolved_feature_cols.extend(c for c in numeric if c not in data.df.columns)
        else:
            resolved_feature_cols = data.feature_cols

        # ---- 3. Windowing (optional) ----
        if self.window is None:
            # Return DataFrames directly (no windowing)
            return _bundle_from_dfs(
                data=data,
                split=split,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                feature_cols=resolved_feature_cols,
                transforms=self.transforms,
            )

        def make_windows(name):
            return _window_split(
                self.window, data, resolved_feature_cols, name, train_df, val_df, test_df
            )

        train_w = make_windows("train")
        val_w = make_windows("val")
        test_w = make_windows("test") if test_df is not None else None

        return PipelineBundle(
            data=data,
            split=split,
            train_x=train_w.x,
            train_y=train_w.y,
            val_x=val_w.x,
            val_y=val_w.y,
            test_x=test_w.x if test_w is not None else None,
            test_y=test_w.y if test_w is not None else None,
            feature_names=train_w.feature_names,
            target_names=train_w.target_names,
            transforms=self.transforms,
            train_index=train_w.index,
            val_index=val_w.index,
            test_index=test_w.index if test_w is not None else train_w.index.iloc[:0].copy(),
            ahead=self.window.ahead,
            stride=self.window.stride,
            freq=data.metadata.get("freq"),
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
        )

    # ── Convenience: quick one-shot without boilerplate ──────────────

    @classmethod
    def quick(
        cls,
        path,
        time_col: str,
        target_cols,
        feature_cols,
        entity_col: str | None = None,
        lookback: int = 12,
        horizon: int = 3,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        normalize: bool = True,
        *,
        ahead: int = 0,
        stride: int = 1,
        freq: str | None = None,
    ) -> PipelineBundle:
        """Quick-start pipeline with sensible defaults.

        Parameters
        ----------
        path : str, pathlib.Path or DataFrame
            CSV, Feather, Parquet or an in-memory table.
        time_col : str
            Time column name.
        target_cols : list of str
            Target column(s).
        feature_cols : list of str
            Feature column(s).
        entity_col : str or None, optional
            Entity column for multi-city data.
        lookback : int
            Lookback window.
        horizon : int
            Prediction horizon.
        train_ratio : float
            Fraction for training.
        val_ratio : float
            Fraction for validation.
        normalize : bool
            Whether to apply StandardScaler.
        ahead : int
            Number of observations to skip between input and first target.
        stride : int
            Spacing of consecutive origins within each entity and split.
        freq : str or None
            Check the calendar of each series against this pandas frequency.

        Returns
        -------
        PipelineBundle
        """
        from .splits import TimeSplit

        # Normalize str → list
        if isinstance(target_cols, str):
            target_cols = [target_cols]
        if isinstance(feature_cols, str):
            feature_cols = [feature_cols]

        transforms = [StandardScaler()] if normalize else None
        if transforms:
            transforms = Compose(transforms)

        pipeline = cls(
            loader=_loader_for(
                path,
                freq=freq,
                time_col=time_col,
                target_cols=target_cols,
                feature_cols=feature_cols,
                entity_col=entity_col,
            ),
            split=TimeSplit(train_ratio=train_ratio, val_ratio=val_ratio),
            transforms=transforms,
            window=SlidingWindow(lookback=lookback, horizon=horizon, ahead=ahead, stride=stride),
        )
        return pipeline.run(path)


# ============================================================================
# Internal helpers
# ============================================================================


def _configure_transforms(transform, entity_col) -> bool:
    """Protect numeric entity IDs and bind lag operations to the panel key."""
    if isinstance(transform, Compose):
        stages = [_configure_transforms(stage, entity_col) for stage in transform.transforms]
        return any(stages)
    if isinstance(
        transform, (FeatureLag, StandardScaler, RobustScaler, Log1pTransform, BoxCoxTransform)
    ):
        transform._entity_col = entity_col
    if isinstance(transform, FeatureLag):
        if entity_col and transform.entity_col not in (None, entity_col):
            raise ValueError("FeatureLag must use the pipeline entity column.")
        return True
    return False


def _window_split(
    window,
    data,
    features,
    split,
    train_df,
    val_df,
    test_df,
    *,
    in_frame_order=False,
) -> WindowArrays:
    current = {"train": train_df, "val": val_df, "test": test_df}[split]
    history = None
    if current is None:
        current = train_df.iloc[:0]
    elif split != "train":
        history = train_df
        if split == "test" and val_df is not None:
            history = pd.concat([train_df, val_df])
    return window.apply(
        current,
        target_cols=data.target_cols,
        feature_cols=features,
        time_col=data.time_col,
        entity_col=data.entity_col,
        history=history,
        in_frame_order=in_frame_order,
    )


def _bundle_from_dfs(
    data: TimeSeriesData,
    split: SplitResult,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    test_df: pd.DataFrame | None,
    feature_cols: list[str],
    transforms: Compose | None,
) -> PipelineBundle:
    """Create a PipelineBundle with DataFrame output (no windowing)."""

    # Convert DataFrames to arrays (2D → 3D with dummy lookback=1)
    def _to_3d(df, cols):
        if df is None:
            return None
        arr = df[cols].values.astype(np.float32)
        return arr.reshape(arr.shape[0], 1, arr.shape[1])  # (N, 1, D)

    feat = feature_cols
    tgt = data.target_cols

    return PipelineBundle(
        data=data,
        split=split,
        train_x=_to_3d(train_df, feat),
        train_y=_to_3d(train_df, tgt),
        val_x=_to_3d(val_df, feat),
        val_y=_to_3d(val_df, tgt),
        test_x=_to_3d(test_df, feat),
        test_y=_to_3d(test_df, tgt),
        feature_names=feat,
        target_names=tgt,
        transforms=transforms,
        freq=data.metadata.get("freq"),
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )


__all__ = [
    "ForecastPipeline",
    "PipelineBundle",
]
