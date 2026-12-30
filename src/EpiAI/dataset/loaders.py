"""
Data loaders for common file formats.

Every loader returns a ``TimeSeriesData``, making the rest of the
pipeline format-agnostic.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .base import DataLoader
from .container import TimeSeriesData, _columns


class DataFrameLoader(DataLoader):
    """Read a DataFrame with explicit time, target and feature columns.

    Set entity_col for a panel. Specify freq to require a continuous
    calendar per entity, e.g. freq="MS" for month-start observations.
    """

    def __init__(
        self,
        time_col: str,
        target_cols,
        feature_cols=None,
        entity_col: str | None = None,
        *,
        freq: str | None = None,
    ) -> None:
        self.time_col = time_col
        self.target_cols = _columns(target_cols)
        self.feature_cols = _columns(feature_cols)
        self.entity_col = entity_col
        self.freq = freq

    def load(self, path: pd.DataFrame) -> TimeSeriesData:
        if not isinstance(path, pd.DataFrame):
            raise TypeError("DataFrameLoader expects a pandas DataFrame.")
        return self._pack(path, "dataframe")

    def _pack(self, frame, loader, path=None) -> TimeSeriesData:
        metadata = {"loader": loader}
        if path is not None:
            metadata["path"] = str(path)
        if self.freq is not None:
            metadata["freq"] = self.freq
        return TimeSeriesData(
            df=frame,
            time_col=self.time_col,
            target_cols=self.target_cols,
            feature_cols=self.feature_cols,
            entity_col=self.entity_col,
            metadata=metadata,
        )


class CsvLoader(DataFrameLoader):
    """Load CSV data. Extra options are passed to pandas.read_csv.

    Region codes such as "001" and "NA" are preserved as text by default.
    Pass an explicit dtype or converter to override this behavior.
    """

    def __init__(
        self,
        time_col: str,
        target_cols,
        feature_cols=None,
        entity_col: str | None = None,
        sep: str = ",",
        parse_dates: bool = True,
        *,
        freq: str | None = None,
        **csv_kwargs,
    ) -> None:
        super().__init__(time_col, target_cols, feature_cols, entity_col, freq=freq)
        self.sep = sep
        self.parse_dates = parse_dates
        self.csv_kwargs = csv_kwargs

    def load(self, path) -> TimeSeriesData:
        if isinstance(path, pd.DataFrame):
            return super().load(path)
        options = self.csv_kwargs.copy()
        dtype = options.get("dtype", {})
        if self.entity_col and isinstance(dtype, dict) and self.entity_col not in dtype:
            converters = dict(options.get("converters") or {})
            converters.setdefault(self.entity_col, str)
            options["converters"] = converters
        return self._pack(pd.read_csv(path, sep=self.sep, **options), "csv", path)


class FeatherLoader(DataFrameLoader):
    """Load a Feather file or reuse its column mapping on a DataFrame."""

    def load(self, path) -> TimeSeriesData:
        if isinstance(path, pd.DataFrame):
            return super().load(path)
        return self._pack(pd.read_feather(path), "feather", path)


class ParquetLoader(DataFrameLoader):
    """Load a Parquet file or reuse its column mapping on a DataFrame."""

    def __init__(
        self,
        time_col: str,
        target_cols,
        feature_cols=None,
        entity_col: str | None = None,
        *,
        freq: str | None = None,
        **parquet_kwargs,
    ) -> None:
        super().__init__(time_col, target_cols, feature_cols, entity_col, freq=freq)
        self.parquet_kwargs = parquet_kwargs

    def load(self, path) -> TimeSeriesData:
        if isinstance(path, pd.DataFrame):
            return super().load(path)
        return self._pack(pd.read_parquet(path, **self.parquet_kwargs), "parquet", path)


# ============================================================================
# Tensor Loader  (legacy .pt 3-D tensor format)
# ============================================================================


class TensorLoader(DataLoader):
    """Load the legacy ``Align_data_tensor_with_name.pt`` format.

    The tensor shape is expected to be ``[time, city, feature]`` with
    a ``coords`` dict describing each axis.

    Parameters
    ----------
    target_feature_names : list of str
        Feature names to predict.
    input_feature_mode : {"all", "exclude_targets", "explicit"}, optional
        How to select input features.
    input_feature_names : list of str or None
        Required when ``input_feature_mode="explicit"``.
    mark_feature_names : list of str or None
        Time-mark features (hour, day, month) kept separate.
    remove_mark_from_input : bool
        Whether to exclude mark features from the input tensor.
    city_dim : int
        Dimension index for cities in the tensor (default ``1``).
    time_label : str
        Label used to find the time coordinate (default ``"Year/Month"``).
    """

    def __init__(
        self,
        target_feature_names: list[str],
        input_feature_mode: str = "all",
        input_feature_names: list[str] | None = None,
        mark_feature_names: list[str] | None = None,
        remove_mark_from_input: bool = True,
        city_dim: int = 1,
        time_label: str = "Year/Month",
        province_label: str = "province",
        feature_label: str = "feature",
    ) -> None:
        self.target_feature_names = (
            target_feature_names
            if isinstance(target_feature_names, list)
            else [target_feature_names]
        )
        self.input_feature_mode = input_feature_mode
        self.input_feature_names = input_feature_names or []
        self.mark_feature_names = mark_feature_names or []
        self.remove_mark_from_input = remove_mark_from_input
        self.city_dim = city_dim
        self.time_label = time_label
        self.province_label = province_label
        self.feature_label = feature_label

    def load(self, path: str) -> TimeSeriesData:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("TensorLoader requires PyTorch (torch).") from exc

        obj = torch.load(path, weights_only=False)
        tensor = obj["tensor"]  # (time, city, feature)
        coords: dict = obj["coords"]

        n_time, n_city, n_feat = tensor.shape

        # ── Resolve feature names ────────────────────────────────────
        all_feature_names: list[str] = coords.get(self.feature_label, [])
        if not all_feature_names:
            all_feature_names = [f"feat_{i}" for i in range(n_feat)]

        # Build feature name → index mapping
        feat_name_to_idx = {name: i for i, name in enumerate(all_feature_names)}

        # ── Resolve target indices ────────────────────────────────────
        target_indices = [feat_name_to_idx[n] for n in self.target_feature_names]

        # ── Resolve input feature indices ─────────────────────────────
        if self.input_feature_mode == "all":
            input_indices = list(range(n_feat))
        elif self.input_feature_mode == "exclude_targets":
            input_indices = [i for i in range(n_feat) if i not in set(target_indices)]
        elif self.input_feature_mode == "explicit":
            input_indices = [feat_name_to_idx[n] for n in self.input_feature_names]
        else:
            raise ValueError(f"Unknown input_feature_mode: {self.input_feature_mode}")

        # Optionally remove mark features
        if self.remove_mark_from_input and self.mark_feature_names:
            mark_indices = {
                feat_name_to_idx[n] for n in self.mark_feature_names if n in feat_name_to_idx
            }
            input_indices = [i for i in input_indices if i not in mark_indices]

        # ── Resolve time axis ────────────────────────────────────────
        time_labels: list[str] = coords.get(self.time_label, [])
        if not time_labels:
            time_labels = [str(t) for t in range(n_time)]

        # ── Resolve city labels ──────────────────────────────────────
        city_labels: list[str] = coords.get(self.province_label, [])
        if not city_labels:
            city_labels = [f"city_{c}" for c in range(n_city)]

        # ── Expand 3-D tensor → DataFrame ────────────────────────────
        rows = []
        for t in range(n_time):
            for c in range(n_city):
                row = {
                    self.time_label: time_labels[t],
                    self.province_label: city_labels[c],
                }
                for fi in input_indices:
                    row[all_feature_names[fi]] = tensor[t, c, fi].item()
                for fi in target_indices:
                    if fi not in input_indices:
                        row[all_feature_names[fi]] = tensor[t, c, fi].item()
                rows.append(row)

        df = pd.DataFrame(rows)

        # Build feature / target column names
        feature_cols = [all_feature_names[i] for i in input_indices]
        target_cols = [all_feature_names[i] for i in target_indices]

        return TimeSeriesData(
            df=df,
            time_col=self.time_label,
            target_cols=target_cols,
            feature_cols=feature_cols,
            entity_col=self.province_label,
            metadata={
                "loader": "tensor",
                "path": str(path),
                "tensor_shape": list(tensor.shape),
                "all_feature_names": all_feature_names,
                "all_city_names": city_labels,
            },
        )


# ============================================================================
# Auto-detect loader
# ============================================================================

_EXTENSION_MAP: dict[str, type] = {}


def _register(ext: str, loader_cls: type) -> None:
    _EXTENSION_MAP[ext.lower()] = loader_cls


def load_data(path, **kwargs) -> TimeSeriesData:
    """Convenience: auto-detect the loader by file extension.

    For DataFrames and CSV, Feather and Parquet files you must also pass the column-mapping
    arguments (``time_col``, ``target_cols``, ``feature_cols``, …).

    Parameters
    ----------
    path : str
        File path.
    **kwargs
        Forwarded to the appropriate loader constructor.

    Returns
    -------
    TimeSeriesData
    """
    return _loader_for(path, **kwargs).load(path)


def _loader_for(path, **kwargs) -> DataLoader:
    if isinstance(path, pd.DataFrame):
        return DataFrameLoader(**kwargs)
    if hasattr(path, "read"):
        # Legacy quick() accepts open CSV files, StringIO and BytesIO.
        return CsvLoader(**kwargs)
    ext = Path(path).suffix.lower()

    if ext not in _EXTENSION_MAP:
        raise ValueError(
            f"Unsupported extension {ext!r}. " f"Supported: {list(_EXTENSION_MAP.keys())}"
        )

    cls = _EXTENSION_MAP[ext]
    return cls(**kwargs)


# Register known extensions
_register(".csv", CsvLoader)
_register(".parquet", ParquetLoader)
_register(".pq", ParquetLoader)
_register(".feather", FeatherLoader)
_register(".pt", TensorLoader)


__all__ = [
    "CsvLoader",
    "DataFrameLoader",
    "ParquetLoader",
    "FeatherLoader",
    "TensorLoader",
    "load_data",
]
