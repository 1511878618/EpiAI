"""
InferencePipeline — run predictions on new data with a trained model.
ModelVault — store, compare, and deploy multiple trained models.

Usage::

    # After training
    result = EpiAITrainer(model).fit(bundle)
    inferer = InferencePipeline.from_train_result_with_bundle(result, bundle)

    # Single-step prediction (torch / sklearn)
    pred = inferer.predict(new_df)          # (N, horizon, target_dim)
    by_city = inferer.predict_by_entity(panel_df)  # for a panel model

    # Pure forecast (ARIMA / ETS)
    forecast = inferer.forecast(steps=6)

    # Online update (ARIMA)
    updated = inferer.update(new_observations)

    # Persist
    inferer.save("model_package.zip")
    inferer = InferencePipeline.load("model_package.zip")

    # Multi-model vault
    vault = ModelVault.from_results({"RF": result_rf, "XGB": result_xgb}, bundle)
    vault.save("/tmp/dengue_vault/")
    vault.summary()                         # comparison table
    vault.predict_all(new_data)             # all models at once
"""

from __future__ import annotations

import json
import pickle
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from EpiAI._compat import legacy_keywords
from EpiAI.dataset.base import Compose
from EpiAI.dataset.transforms import SlidingWindow
from EpiAI.models.base import BaseForecaster
from EpiAI.models.registry import list_models as list_models
from EpiAI.trainer import TrainResult

# ── 阈值计算（预警评估共用）─────────────────────────────────


def _compute_threshold(data: pd.DataFrame, target: str, method: str, level: float) -> float:
    """按方法从历史数据计算预警阈值。

    - ``"quantile"``:  level=0.90 → 90% 分位数
    - ``"zscore"``:    level=2.0  → 均值 + 2×标准差
    - ``"threshold"``: level=500  → 绝对值阈值
    """
    vals = data[target].values.astype(float)
    if method == "quantile":
        return float(np.nanquantile(vals, level))
    elif method == "zscore":
        mean = np.nanmean(vals)
        std = np.nanstd(vals) or 1.0
        return float(mean + level * std)
    elif method == "threshold":
        return float(level)
    else:
        raise ValueError(f"不支持的方法: {method}")


def _parse_risk_spec(spec: str) -> tuple[str, str, float]:
    """解析风险策略字符串。

    ``"quantile@0.90"`` → (``"quantile_0_90"``, ``"quantile"``, 0.90)。
    策略名与 ``attach_risk`` 的列名规则一致（``@`` / 小数点 → ``_``）。
    """
    if "@" not in spec:
        raise ValueError(
            f"风险策略需含 @level（如 'quantile@0.90' / 'zscore@1.0' / "
            f"'threshold@500'），收到: {spec!r}"
        )
    method, _, level_str = spec.partition("@")
    if method not in ("quantile", "zscore", "threshold"):
        raise ValueError(f"不支持的风险方法: {method!r}（可用 quantile / zscore / threshold）")
    try:
        level = float(level_str)
    except ValueError:
        raise ValueError(f"风险策略 level 无法解析为数值: {level_str!r}") from None
    name = spec.replace("@", "_").replace(".", "_")
    return name, method, level


def _safe_ratio(numerator, denominator) -> float:
    """除法，除数为 0 / 任一为 NaN 时返回 NaN。"""
    try:
        num = float(numerator)
        den = float(denominator)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(num) or not np.isfinite(den) or den == 0:
        return np.nan
    return num / den


def _youden_operating_point(y_event, y_score) -> dict:
    """扫描模型预测值，求 Youden 最优预警 cutoff（模型侧校准）。

    候选阈值 = 测试段预测值去重升序（与 ROC 各工作点等价）。
    平分时取更低的 cutoff（同 Youden 下更偏向敏感、不漏报）。
    事件缺失或全为事件时无法校准（cutoff 等为 NaN，调用方跳过固化）。

    Returns
    -------
    dict
        ``cutoff, youden, sens, spec, tp, fp, fn, tn, n``
    """
    y_score = np.asarray(y_score, dtype=float).ravel()
    y_event = np.asarray(y_event).ravel()
    mask = ~np.isnan(y_score)
    y_score = y_score[mask]
    y_event = y_event[mask].astype(int)
    n = int(len(y_score))
    n_pos = int((y_event == 1).sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        # 无事件 / 全事件 → 无法定义有意义的工作点
        return {
            "cutoff": np.nan,
            "youden": np.nan,
            "sens": np.nan,
            "spec": np.nan,
            "tp": np.nan,
            "fp": np.nan,
            "fn": np.nan,
            "tn": np.nan,
            "n": n,
        }
    best = None
    for c in np.unique(y_score):
        alert = y_score > c
        tp = int((alert & (y_event == 1)).sum())
        fp = int((alert & (y_event == 0)).sum())
        tn = n_neg - fp
        fn = n_pos - tp
        sens = tp / n_pos
        spec = tn / n_neg
        youden = sens + spec - 1
        if best is None or youden > best[0]:
            best = (youden, float(c), sens, spec, tp, fp, fn, tn)
    if best is None:  # 防御：上面已排除单类情形，正常不会到达
        return {
            "cutoff": np.nan,
            "youden": np.nan,
            "sens": np.nan,
            "spec": np.nan,
            "tp": np.nan,
            "fp": np.nan,
            "fn": np.nan,
            "tn": np.nan,
            "n": n,
        }
    youden, cutoff, sens, spec, tp, fp, fn, tn = best
    return {
        "cutoff": cutoff,
        "youden": youden,
        "sens": sens,
        "spec": spec,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": n,
    }


# =====================================================================
# InferencePipeline
# =====================================================================


class InferencePipeline:
    """Deploy a trained model to make predictions on new data.

    Parameters
    ----------
    model : BaseForecaster
        Trained model instance.
    transforms : Compose or None
        Fitted transform pipeline (may be None if no transforms were used).
    lookback : int
        Number of past time steps used by the model.
    horizon : int
        Number of future time steps predicted.
    feature_names : list of str
        Names of input feature columns.
    target_names : list of str
        Names of target columns.
    paradigm : {"torch", "sklearn", "ts"}
        Model paradigm.
    entity_col, time_col : str or None
        Columns identifying the series and ordering observations within it.
    """

    def __init__(
        self,
        model: BaseForecaster,
        transforms: Compose | None,
        lookback: int,
        horizon: int,
        feature_names: list[str],
        target_names: list[str],
        paradigm: str,
        entity_col: str | None = None,
        time_col: str | None = None,
    ) -> None:
        self.model = model
        self.transforms = transforms
        self.lookback = lookback
        self.horizon = horizon
        self.feature_names = list(feature_names)
        self.target_names = list(target_names)
        self.paradigm = paradigm
        self.entity_col = entity_col
        self.time_col = time_col
        # 记录模型 init 参数，供 retrain 时重建模型实例使用
        self.model_config: dict = {}

    # ── Factory ─────────────────────────────────────────────────

    @classmethod
    def from_train_result(cls, result: TrainResult) -> InferencePipeline:
        """Build from a TrainResult.

        Requires that the original ``PipelineBundle`` was attached to
        the result (via ``result._bundle`` or similar).  If not, use
        ``from_components()`` or pass bundle explicitly.
        """
        bundle = getattr(result, "_bundle", None)
        if bundle is None:
            raise ValueError(
                "TrainResult has no attached bundle. "
                "Use from_components() or pass bundle explicitly."
            )
        return cls.from_train_result_with_bundle(result, bundle)

    @classmethod
    def from_train_result_with_bundle(
        cls,
        result: TrainResult,
        bundle: Any,
    ) -> InferencePipeline:
        """Build from a TrainResult + the original PipelineBundle."""
        return cls(
            model=result.model,
            transforms=bundle.transforms,
            lookback=bundle.lookback,
            horizon=bundle.horizon,
            feature_names=bundle.feature_names,
            target_names=bundle.target_names,
            paradigm=result.model.paradigm(),
            entity_col=getattr(bundle, "entity_col", None),
            time_col=getattr(bundle, "time_col", None),
        )

    @classmethod
    def from_components(
        cls,
        model: BaseForecaster,
        transforms: Compose | None = None,
        lookback: int = 12,
        horizon: int = 3,
        feature_names: list[str] | None = None,
        target_names: list[str] | None = None,
        entity_col: str | None = None,
        time_col: str | None = None,
    ) -> InferencePipeline:
        """Build from individual components (for manual assembly)."""
        return cls(
            model=model,
            transforms=transforms,
            lookback=lookback,
            horizon=horizon,
            feature_names=feature_names or [],
            target_names=target_names or [],
            paradigm=model.paradigm(),
            entity_col=entity_col,
            time_col=time_col,
        )

    # ── Prediction ──────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict on new data.

        Parameters
        ----------
        df : pd.DataFrame
            New data with the same columns as training data
            (including ``entity_col`` when configured). Pass one entity
            at a time or use ``predict_by_entity`` for a panel.

        Returns
        -------
        np.ndarray
            Predictions, shape ``(N, horizon, target_dim)``,
            inverse-transformed to original scale.
        """
        if self.paradigm == "ts":
            raise TypeError(
                "TS-paradigm models do not support predict(df). "
                "Use forecast() or update() instead."
            )

        if self.entity_col:
            col = self.entity_col
            if col not in df or df[col].isna().any():
                raise ValueError(f"请保留无缺失的地区列 {col!r}，以便检查输入窗口。")
            if df[col].nunique() > 1:
                raise ValueError(f"{col!r} 包含多个地区。请用 predict_by_entity(df) 逐地预测。")
        if self.time_col and self.time_col in df:
            dates = pd.to_datetime(df[self.time_col])
            if dates.isna().any() or dates.duplicated().any():
                raise ValueError(f"同一序列的时间列 {self.time_col!r} 存在缺失或重复。")
            df = df.assign(**{self.time_col: dates}).sort_values(self.time_col, ignore_index=True)

        # 1. Apply transforms (no re-fitting)
        df_t = self._apply_transforms(df)

        # 2. Generate sliding windows (no target values needed during inference)
        sw = SlidingWindow(lookback=self.lookback, horizon=self.horizon)
        x_windows = sw.apply_features_only(df_t, self.feature_names)

        if len(x_windows) == 0:
            raise ValueError(
                f"Input has {len(df)} rows, but need at least "
                f"{self.lookback} rows to make one window."
            )

        # 3. Model prediction
        raw_pred = self.model.predict(x_windows)
        raw_pred = np.asarray(raw_pred, dtype=np.float32)

        # 4. Inverse transform predictions back to original scale
        return self._inverse_target(raw_pred)

    def predict_by_entity(self, df: pd.DataFrame, *, entity_col: str | None = None) -> dict:
        """Return a prediction array per entity, using independent histories.

        Rows are sorted by the configured time column within each entity.
        If it is absent, pass rows in chronological order.
        """
        col = entity_col or self.entity_col
        if not col or col not in df:
            raise ValueError("请通过 entity_col 指定输入表中的地区列。")
        if self.entity_col and col != self.entity_col:
            raise ValueError(f"地区列名应与训练时一致，即 {self.entity_col!r}。")
        if df[col].isna().any():
            raise ValueError(f"地区列 {col!r} 不能包含缺失值。")
        out = {}
        for entity, group in df.groupby(col, sort=False, observed=True):
            try:
                out[entity] = self.predict(group if self.entity_col else group.drop(columns=col))
            except ValueError as exc:
                raise ValueError(f"{col}={entity!r}: {exc}") from exc
        return out

    @legacy_keywords(X_future="x_future")
    def forecast(
        self, steps: int, x_future: pd.DataFrame | None = None, level: int | None = None
    ) -> np.ndarray:
        """Pure forecast into unknown future (TS-paradigm models only).

        Parameters
        ----------
        steps : int
            Number of time steps to forecast.
        X_future : pd.DataFrame or None, optional
            Future exogenous features (if the model supports them).
        level : int or None, optional
            Confidence level for prediction intervals (e.g. 95).
            When set, ``self.model._last_ci`` is populated after the call.

        Returns
        -------
        np.ndarray
            Forecast, shape ``(steps, horizon, target_dim)``.
        """
        if self.paradigm != "ts":
            raise TypeError(
                "forecast() is only for TS-paradigm models. "
                "Use predict() for window-based models."
            )
        x_arr = None
        if x_future is None and self.exogenous_names:
            raise ValueError(
                f"X_future must provide columns {self.exogenous_names} for {steps} steps"
            )
        if x_future is not None:
            if not isinstance(x_future, pd.DataFrame) or len(x_future) != steps:
                raise ValueError(f"X_future must be a DataFrame with {steps} rows")
            if self.entity_col and self.entity_col in x_future:
                if x_future[self.entity_col].nunique(dropna=False) > 1:
                    raise ValueError("X_future 只能包含一个地区的未来特征。")
                x_future = x_future.drop(columns=self.entity_col)
            cols = self.exogenous_names
            if cols:
                if not x_future.columns.is_unique or not set(cols).issubset(x_future):
                    raise ValueError(f"X_future must provide unique columns {cols}")
                x_future = x_future.loc[:, cols]
            x_arr = self._apply_transforms(x_future).to_numpy(dtype=float)
            if not np.isfinite(x_arr).all():
                raise ValueError("X_future must contain only finite values")
        if x_arr is not None:
            raw = self.model.forecast(steps, x_arr, level=level)
        else:
            raw = self.model.forecast(steps, level=level)
        raw = np.asarray(raw, dtype=np.float32)
        while raw.ndim < 3:
            raw = np.expand_dims(raw, -1)

        # Inverse-transform CI bounds if present
        ci = getattr(self.model, "_last_ci", None)
        if ci is not None:
            for key in ("lower", "upper"):
                arr = np.asarray(ci[key], dtype=np.float32).reshape(-1, 1, 1)
                inv = self._inverse_target(arr)[:, 0, 0]
                ci[key] = inv
            self.model._last_ci = ci

        return self._inverse_target(raw)

    @property
    def exogenous_names(self) -> list[str]:
        """Match the order of the exogenous columns used by EpiAITrainer."""
        if self.paradigm != "ts" or not getattr(self.model, "exogenous_supported", False):
            return []
        return [name for name in self.feature_names if name not in self.target_names]

    @legacy_keywords(X_new="x_new")
    def update(
        self,
        y_new: np.ndarray,
        x_new: np.ndarray | None = None,
    ) -> np.ndarray:
        """Online update with new observations (TS-paradigm only).

        Uses the model's ``predict_sequence()`` with ``update_state=True``
        to incorporate new observations and update internal state.

        Parameters
        ----------
        y_new : np.ndarray
            Newly observed target values, shape ``(T,)`` or ``(T, 1)``.
        X_new : np.ndarray or None, optional
            Corresponding exogenous features.

        Returns
        -------
        np.ndarray
            Updated predictions for the observed period.
        """
        if self.paradigm != "ts":
            raise TypeError("update() is only for TS-paradigm models.")
        y_new = np.asarray(y_new, dtype=np.float32).ravel()
        raw = self.model.predict_sequence(y_new, x_new, update_state=True)
        # Handle DataFrame output (ETS returns DataFrame with y_pred column)
        if isinstance(raw, pd.DataFrame):
            raw = raw["y_pred"].values
        raw = np.asarray(raw, dtype=np.float32)
        while raw.ndim < 3:
            raw = np.expand_dims(raw, -1)
        return self._inverse_target(raw)

    # ── Serialisation ───────────────────────────────────────────

    def save(self, path: str | Path) -> str:
        """Save the inference pipeline to a zip archive.

        The archive contains::

            config.json        — metadata (lookback, horizon, …)
            model.pkl          — pickled model
            transforms.pkl     — pickled transforms (or empty)

        Parameters
        ----------
        path : str or Path
            Output path (``.zip`` extension recommended).

        Returns
        -------
        str
            The absolute path of the saved file.
        """
        path = Path(path)
        if path.suffix != ".zip":
            path = path.with_suffix(".zip")

        config = {
            "paradigm": self.paradigm,
            "entity_col": self.entity_col,
            "time_col": self.time_col,
            "lookback": self.lookback,
            "horizon": self.horizon,
            "feature_names": self.feature_names,
            "target_names": self.target_names,
            "model_class": f"{type(self.model).__module__}.{type(self.model).__name__}",
        }

        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("config.json", json.dumps(config, indent=2))
            zf.writestr("model.pkl", pickle.dumps(self.model))
            zf.writestr(
                "transforms.pkl",
                pickle.dumps(self.transforms) if self.transforms else b"",
            )

        resolved = str(path.resolve())
        return resolved

    @classmethod
    def load(cls, path: str | Path) -> InferencePipeline:
        """Load an inference pipeline from a zip archive.

        Parameters
        ----------
        path : str or Path
            Path to the ``.zip`` archive produced by ``save()``.

        Returns
        -------
        InferencePipeline
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No such file: {path}")

        with zipfile.ZipFile(path, "r") as zf:
            config = json.loads(zf.read("config.json"))
            model = pickle.loads(zf.read("model.pkl"))
            transforms_raw = zf.read("transforms.pkl")
            transforms = pickle.loads(transforms_raw) if transforms_raw else None

        return cls(
            model=model,
            transforms=transforms,
            lookback=config["lookback"],
            horizon=config["horizon"],
            feature_names=config["feature_names"],
            target_names=config["target_names"],
            paradigm=config["paradigm"],
            entity_col=config.get("entity_col"),
            time_col=config.get("time_col"),
        )

    # ── Internal helpers ────────────────────────────────────────

    def _apply_transforms(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transforms to a new DataFrame.

        Only ``transform()`` is called — never ``fit()``.
        """
        if self.transforms is None:
            return df
        return self.transforms.transform(df)

    def _inverse_target(self, preds: np.ndarray) -> np.ndarray:
        """Inverse-transform prediction columns using the shared helper."""
        from EpiAI.trainer import inverse_predictions as _inv

        return _inv(preds, self.target_names, self.transforms, y_true=None)

    def __repr__(self) -> str:
        return (
            f"InferencePipeline(paradigm={self.paradigm}, "
            f"model={type(self.model).__name__}, "
            f"lookback={self.lookback}, horizon={self.horizon}, "
            f"features={len(self.feature_names)}, targets={len(self.target_names)})"
        )


# =====================================================================
# ModelVault — multi-model store, compare & deploy
# =====================================================================


def _split_metadata(split) -> dict:
    """Keep built-in split parameters JSON-safe without coercing entity IDs to strings."""
    info = {"type": type(split).__name__}
    if hasattr(split, "split_map"):
        # A JSON object's keys are always strings. Records distinguish 1 and "1".
        info["split_map"] = [
            {
                "entity": key.item() if isinstance(key, np.generic) else key,
                "train_end": str(train_end),
                "val_end": str(val_end),
            }
            for key, (train_end, val_end) in split.split_map.items()
        ]
    for name in (
        "train_end",
        "val_end",
        "train_ratio",
        "val_ratio",
        "train_idx",
        "val_idx",
        "test_idx",
        "train_entities",
        "val_entities",
        "test_entities",
        "n_splits",
        "val_horizon",
        "expanding",
        "train_len",
    ):
        if not hasattr(split, name):
            continue
        value = getattr(split, name)
        if isinstance(value, pd.Timestamp):
            value = str(value)
        elif isinstance(value, (np.generic, np.ndarray)):
            value = value.tolist()
        elif isinstance(value, (list, tuple, set)):
            value = [v.item() if isinstance(v, np.generic) else v for v in value]
        info[name] = value
    return info


class ModelVault:
    """自包含的模型单元：评估档案 + 上线模型 + 在线预测，贯穿全生命周期。

    vault 由 ``ForecastTask.compare()`` 创建（评估档案），经 ``fit_full()``
    升级到上线态（运行区 = 全量数据训练的最终权重），此后直接承担
    ``predict()`` / ``feed()`` 等运行职责，是 server 端 load 的唯一单元。

    Directory structure::

        /path/to/vault/
        ├── manifest.json            # all models with metrics + phase
        ├── config.json              # task 档案（问题定义/切分边界）
        ├── transforms.pkl           # 变换定义（供 fit_full 重建）
        ├── data_table.parquet       # 唯一全量原始观测
        ├── compare_records.json     # compare 评估记录（指标表）
        ├── test_predictions/        # 每模型测试集预测（y_true/y_pred）
        ├── fit_history.json         # 历次 fit_full 记录
        └── models/<name>/           # 上线模型（fit_full 权重）
            ├── model.zip
            └── meta.json

    Parameters
    ----------
    models : dict of str → InferencePipeline
        Name → inference pipeline map（运行区：fit_full 后的上线权重）。
    metrics : pd.DataFrame
        Comparison table (model × MAE/RMSE/R²/PearsonR/n) —— compare 档案。
    bundle : PipelineBundle
        最近一次训练/评估使用的数据 bundle。

    Attributes
    ----------
    phase : {"empty", "eval", "full"}
        生命周期阶段：compare 后为 "eval"（只有档案，运行区空，predict 被拒）；
        fit_full 后为 "full"（运行区持全量权重，predict/feed 可用）。
    config : dict
        task 档案：time_col/freq/lookback/horizon/targets/features/transforms/切分边界。
    data_table : pd.DataFrame
        唯一全量原始观测（初始 = task 数据；feed 在此增长）。
    fit_history : list of dict
        历次 fit_full 档案（模型名、时间戳、数据范围、指纹）。
    risk_scorers : dict of str → RiskScorer
        在线预警评分器（attach_risk 挂载，predict 自动附列）。
    risk_cutoffs : dict of str → dict of str → dict
        校准档案：策略名（如 ``quantile_0_90``）→ 模型名 → 校准记录
        {cutoff, youden, sens, spec, event_method, event_level,
        event_threshold, estimated_at}。由 ``evaluate_risk(persist=True)``
        写入；predict 用模型专属 cutoff 做 0/1 报警判定（feed/重训不动）。
    test_predictions : dict of str → pd.DataFrame
        compare 档案：每模型 {time, y_true, y_pred}，多目标多一列 target。
    metrics_by_target : pd.DataFrame
        按 (model, target) 索引的留出指标。metrics 按模型对各目标等权平均。
    """

    def __init__(
        self,
        models: dict[str, InferencePipeline],
        metrics: pd.DataFrame,
        bundle: Any,
    ) -> None:
        self.models = models
        self.metrics = metrics
        self.metrics_by_target = pd.DataFrame()
        self.bundle = bundle

        # ── 生命周期 / 档案 ──────────────────────────────────
        self.phase: str = "empty"
        self.config: dict = {}
        self._transforms_def = None  # 变换定义（未随训练 fit 的原始配置）
        self.fit_history: list[dict] = []
        self.test_predictions: dict[str, pd.DataFrame] = {}
        self.metrics_origin: str | None = None
        # 最近一次建档的训练失败明细（task.compare / task.fit_full 填充，瞬态不持久化）
        self.compare_failures: list[dict] | None = None
        self.fit_failures: list[dict] | None = None

        # ── 在线运行态 ───────────────────────────────────────
        self.data_table: pd.DataFrame = pd.DataFrame()
        self.risk_scorers: dict[str, object] = {}
        self.risk_cutoffs: dict[str, dict[str, dict]] = {}
        self.strict: bool = True
        self._path: Path | None = None
        self._time_delta = None
        self._history_end_time: pd.Timestamp | None = None

    # ── Factory ─────────────────────────────────────────────────

    @classmethod
    def from_results(
        cls,
        results: dict[str, TrainResult],
        bundle: Any,
    ) -> ModelVault:
        """Build from a dict of ``{model_name: TrainResult}``.

        Each result gets an attached ``_bundle`` if not already set.
        """
        pipelines: dict[str, InferencePipeline] = {}
        rows = []
        by_target = {}

        for name, result in results.items():
            if not hasattr(result, "_bundle") or result._bundle is None:
                result._bundle = bundle
            pip = InferencePipeline.from_train_result(result)
            pipelines[name] = pip

            # Keep one row per model for compatibility. Multi-target scores
            # are macro averages; detail remains available for model selection.
            m = result.metrics.mean(numeric_only=True) if len(result.metrics) else None
            if m is not None:
                if "target" in result.metrics:
                    by_target[name] = result.metrics.set_index("target")
                rows.append(
                    {
                        "model": name,
                        "paradigm": result.model.paradigm(),
                        "MAE": m["MAE"],
                        "RMSE": m["RMSE"],
                        "MAPE": m.get("MAPE", float("nan")),
                        "R2": m["R2"],
                        "PearsonR": m["PearsonR"],
                        "n": int(m["n"]),
                    }
                )
            else:
                # 全量训练模型（fit_full）无留出指标 → 占位 NaN 行
                rows.append(
                    {
                        "model": name,
                        "paradigm": result.model.paradigm(),
                        "MAE": float("nan"),
                        "RMSE": float("nan"),
                        "MAPE": float("nan"),
                        "R2": float("nan"),
                        "PearsonR": float("nan"),
                        "n": float("nan"),
                    }
                )

        columns = ["model", "paradigm", "MAE", "RMSE", "MAPE", "R2", "PearsonR", "n"]
        metrics = pd.DataFrame(rows, columns=columns).set_index("model")
        vault = cls(pipelines, metrics, bundle)
        if by_target:
            vault.metrics_by_target = pd.concat(by_target, names=["model", "target"])
        return vault

    # ── Query ───────────────────────────────────────────────────

    def summary(self) -> pd.DataFrame:
        """Return comparison table (sorted by Pearson r descending)."""
        return self.metrics.sort_values("PearsonR", ascending=False)

    def best(self, metric: str = "PearsonR", *, target: str | None = None) -> str:
        """Minimize error metrics, maximize correlations and R².

        With multiple targets, pass target=... for a specific output, or
        omit it for the mean score over targets with defined measurements.
        """
        metrics = self.metrics
        if target is not None:
            if self.metrics_by_target.empty:
                raise ValueError("No per-target metrics are available")
            metrics = self.metrics_by_target.xs(target, level="target")
        scores = pd.to_numeric(metrics[metric], errors="raise")
        scores = scores[np.isfinite(scores)]
        if scores.empty:
            raise ValueError(f"No finite {metric} values available for model selection")
        return (
            scores.idxmin()
            if metric.upper() in {"MAE", "RMSE", "MAPE", "MSE", "SMAPE"}
            else scores.idxmax()
        )

    def get(self, name: str) -> InferencePipeline:
        """Get a specific model's inference pipeline."""
        return self.models[name]

    def __getitem__(self, name: str) -> InferencePipeline:
        return self.models[name]

    # ── Batch inference ────────────────────────────────────────

    def predict_all(
        self,
        new_data: pd.DataFrame | None = None,
        steps: int = 6,
    ) -> dict[str, np.ndarray]:
        """Run inference on all models and return ``{name: predictions}``.

        For window-based (torch/sklearn) models: pass ``new_data``
        with feature columns.  For TS models: pass ``steps``.
        """
        out: dict[str, np.ndarray] = {}
        for name, pip in self.models.items():
            if pip.paradigm == "ts":
                out[name] = pip.forecast(steps)
            else:
                out[name] = pip.predict(new_data)
        return out

    # ── Persistence ────────────────────────────────────────────

    # ════════════════════════════════════════════════════════════════
    # 生命周期档案（由 ForecastTask 建档时调用）
    # ════════════════════════════════════════════════════════════════

    def set_task_archive(self, task, data_df: pd.DataFrame) -> ModelVault:
        """写入 task 档案（问题定义 + 切分边界）并接管全量原始数据。

        由 ``ForecastTask.compare()`` / ``fit_full()`` 建档时调用。
        之后 vault 自带重建所需全部配置，可脱离 task 独立 fit_full。
        """
        self.config = {
            "time_col": task.time_col,
            "entity_col": getattr(task, "entity_col", None),
            "freq": task.freq,
            "lookback": task.lookback,
            "horizon": task.horizon,
            "targets": list(task.target),
            "features": list(task.features) if task.features else None,
            "split": _split_metadata(task.split),
            "created": str(pd.Timestamp.now()),
        }
        from copy import deepcopy

        self._transforms_def = deepcopy(task.transforms)
        self.data_table = data_df.copy().reset_index(drop=True)
        col = self.config["entity_col"]
        if col:
            if col not in data_df or data_df[col].isna().any():
                raise ValueError(f"存档需要无缺失的地区列 {col!r}。")
            self.config["entity_is_string"] = pd.api.types.infer_dtype(data_df[col]) == "string"
        if self.config["time_col"] in self.data_table.columns:
            self.data_table[self.config["time_col"]] = pd.to_datetime(
                self.data_table[self.config["time_col"]]
            )
            self.data_table = self.data_table.sort_values(
                self.config["time_col"], kind="stable"
            ).reset_index(drop=True)
        self._sync_time_state()
        return self

    def _sync_time_state(self) -> None:
        """从 config/data_table 同步时间参数。"""
        freq = self.config.get("freq") or "MS"
        self._time_delta = pd.tseries.frequencies.to_offset(freq)
        if not self.data_table.empty:
            tc = self.config.get("time_col")
            if tc and tc in self.data_table.columns:
                self._history_end_time = pd.to_datetime(self.data_table[tc].iloc[-1])

    # ── 阶段守卫 ────────────────────────────────────────────────

    def _require_single_entity(self, action: str) -> None:
        col = self.config.get("entity_col")
        if col and not self.data_table.empty and self.data_table[col].nunique(dropna=False) > 1:
            raise ValueError(f"{action}() 只支持单地区，请先按 {col!r} 分开建档。")

    def _require_online(self, action: str = "predict") -> None:
        """predict/feed 等运行操作要求 vault 已进入上线态。"""
        if self.phase not in ("full", "legacy"):
            raise ValueError(
                f"vault 处于 phase={self.phase!r}，无法执行 {action}()。"
                "请先调用 vault.fit_full([...]) 用全量数据训练上线模型。"
                "流程: vault = task.compare([...]) → vault.fit_full([best]) → vault.predict(...)"
            )

    # ════════════════════════════════════════════════════════════════
    # 在线预测 / 数据接入
    # ════════════════════════════════════════════════════════════════

    @legacy_keywords(X_future="x_future")
    def predict(
        self,
        horizon: int = 1,
        level: int | None = None,
        *,
        x_future: pd.DataFrame | None = None,
        entity: Any = None,
    ) -> pd.DataFrame:
        """预测未来 horizon 步，返回 时间×模型 表格（原始尺度）。

        要求 vault 已 ``fit_full()``（运行区为全量训练的最终权重），
        因此 TS 模型的 ``_last_ds`` 与 data_table 末尾对齐，直接从
        最新观测外推（gap=0）。

        Parameters
        ----------
        horizon : int
            预测步数，默认 1。
        level : int or None, optional
            置信水平（如 95）。支持此参数的模型会在原预测值旁追加
            ``{model}_lo`` / ``{model}_hi`` 列。

        X_future : pandas.DataFrame or None
            TS 外生变量未来值。按时间递增，提供 horizon 行，列名同训练期。
        entity : optional
            多地区模型需指定地区。使用该地区最后一次观测作为预测起点。

        Returns
        -------
        pd.DataFrame
            单目标每时间点一行。多目标按时间和 target 排列，每目标一行。
        """
        self._require_online("predict")
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        targets = self.config.get("targets") or ["target"]
        if len(targets) > 1 and (self.risk_scorers or self.risk_cutoffs):
            raise ValueError("Risk scoring requires a single target")
        if self.data_table.empty:
            raise RuntimeError("data_table 为空，无法预测。")
        tc = self.config.get("time_col", "time")
        col = self.config.get("entity_col")
        history = self.data_table
        if col:
            if entity is None:
                if history[col].nunique(dropna=False) > 1:
                    raise ValueError(f"请用 predict(entity=...) 指定 {col!r} 中的一个地区。")
                entity = history[col].iloc[0]
            history = history.loc[history[col] == entity]
            if history.empty:
                raise ValueError(f"没有 {col}={entity!r} 的历史记录。")
            if (
                isinstance(x_future, pd.DataFrame)
                and col in x_future
                and (x_future[col].isna().any() or not x_future[col].eq(entity).all())
            ):
                raise ValueError(f"X_future 必须只包含 {col}={entity!r} 的未来特征。")
        elif entity is not None:
            raise ValueError("该模型未指定 entity_col，无法按地区筛选。")
        last_time = pd.to_datetime(history[tc].iloc[-1])
        future = pd.date_range(
            start=last_time + self._time_delta,
            periods=horizon,
            freq=self._time_delta,
        )

        results: dict[str, np.ndarray] = {}
        ci_bounds: dict[str, dict] = {}
        for name, inferer in self.models.items():
            try:
                if inferer.paradigm == "ts":
                    last_ds = pd.Timestamp(inferer.model._last_ds)
                    # gap = data_table 末尾到 _last_ds 的步数（fit_full 后为 0），
                    # 按 vault 自身 freq 计步，月/周/日通用
                    gap = len(pd.date_range(last_ds, last_time, freq=self._time_delta)) - 1
                    exog = None
                    cols = inferer.exogenous_names
                    if cols:
                        if (
                            not isinstance(x_future, pd.DataFrame)
                            or len(x_future) != horizon
                            or not x_future.columns.is_unique
                            or not set(cols).issubset(x_future)
                        ):
                            raise ValueError(
                                f"X_future must have {horizon} rows and columns {cols}"
                            )
                        if tc in x_future and not pd.DatetimeIndex(x_future[tc]).equals(future):
                            raise ValueError(
                                f"X_future column {tc!r} does not match forecast dates"
                            )
                        exog = x_future.loc[:, cols]
                        if gap:
                            gap_data = history.loc[history[tc] > last_ds, cols]
                            exog = pd.concat([gap_data, exog], ignore_index=True)
                    raw = inferer.forecast(gap + horizon, X_future=exog, level=level)
                    pred = np.asarray(raw, dtype=np.float32).ravel()
                    pred = pred[-horizon:]
                    ci = getattr(inferer.model, "_last_ci", None)
                    if ci is not None:
                        ci_bounds[name] = {
                            "lower": np.asarray(ci["lower"], dtype=float)[-horizon:],
                            "upper": np.asarray(ci["upper"], dtype=float)[-horizon:],
                        }
                else:
                    lb = inferer.lookback
                    if len(history) < lb:
                        raise RuntimeError(f"需要 {lb} 行历史, 当前 {len(history)}.")
                    raw = inferer.predict(history.iloc[-lb:])
                    raw = np.asarray(raw, dtype=np.float32)
                    n_out = min(horizon, raw.shape[1])
                    if raw.shape[2] != len(targets):
                        raise ValueError(
                            f"Expected {len(targets)} output channels, got {raw.shape[2]}"
                        )
                    pred = raw[0, :n_out, :].ravel()
                    if n_out < horizon:
                        pred = np.pad(
                            pred,
                            (0, (horizon - n_out) * len(targets)),
                            "constant",
                            constant_values=np.nan,
                        )
                results[name] = pred
            except Exception as exc:
                if self.strict:
                    raise
                warnings.warn(f"Forecast failed for {name}: {exc}", RuntimeWarning, stacklevel=2)
                results[name] = np.full(horizon * len(targets), np.nan)

        if len(targets) > 1:
            index = pd.MultiIndex.from_product([future, targets], names=[tc, "target"])
            output = pd.DataFrame(results, index=index).reset_index()
            if col:
                output.insert(0, col, entity)
            return output
        result_df = pd.DataFrame(results, index=future)
        for mname, bounds in ci_bounds.items():
            result_df[f"{mname}_lo"] = bounds["lower"]
            result_df[f"{mname}_hi"] = bounds["upper"]

        # 在线风险列：模型专属校准 cutoff（evaluate_risk persist）优先，
        # 无校准档案时回退到 RiskScorer 统计阈值判定（旧流程兜底）。
        model_cols = set(results.keys())
        strategy_names = sorted(set(self.risk_scorers) | set(self.risk_cutoffs))
        for sname in strategy_names:
            suffix = f"_{sname}" if sname != "risk" else "_risk"
            cutoffs_tbl = self.risk_cutoffs.get(sname) or {}
            scorer = self.risk_scorers.get(sname)
            for model_col in model_cols:
                risk_col = f"{model_col}{suffix}"
                vals = result_df[model_col].values
                if cutoffs_tbl:
                    # 校准模式：预测值 > 该模型专属 cutoff → 报警(1)。
                    # 预测失败(NaN)或该模型未校准 → NaN（明确不给判定，
                    # 不静默套用统计阈值）。
                    rec = cutoffs_tbl.get(model_col)
                    if rec is not None and np.isfinite(float(rec["cutoff"])):
                        c = float(rec["cutoff"])
                        result_df[risk_col] = np.where(
                            np.isnan(vals),
                            np.nan,
                            (np.asarray(vals, dtype=float) > c).astype(float),
                        )
                    else:
                        result_df[risk_col] = np.nan
                elif scorer is not None:
                    result_df[risk_col] = np.array(
                        [
                            scorer.score(float(v), t)
                            for v, t in zip(vals, result_df.index, strict=False)
                        ],
                        dtype=int,
                    )

        result_df.index.name = tc
        if col:
            result_df.insert(0, col, entity)
        return result_df.reset_index()

    def feed(self, new_data: pd.DataFrame) -> None:
        """追加新观测到 data_table（模型冻结，不触发重训）。

        新数据首条记录须严格接续 data_table 末条记录（按 freq 步进）；
        时间断裂时抛 ``TimeGapError``（可设 ``vault.strict = False`` 降级为警告）。
        """
        self._require_single_entity("feed")
        col = self.config.get("entity_col")
        if col:
            if col not in new_data or new_data[col].isna().any() or new_data[col].nunique() != 1:
                raise ValueError(f"feed() 需要单个地区的 {col!r}。")
            if not self.data_table.empty and new_data[col].iloc[0] != self.data_table[col].iloc[0]:
                raise ValueError(f"feed() 的地区 {col!r} 与历史数据不一致。")
        new_data = new_data.copy().reset_index(drop=True)
        tc = self.config.get("time_col", "time")
        if tc in new_data.columns:
            new_data[tc] = pd.to_datetime(new_data[tc])
        self._check_time_continuity(new_data)
        self.data_table = pd.concat([self.data_table, new_data], ignore_index=True)
        self._sync_time_state()

    def update_ts(self, names: list[str] | None = None) -> None:
        """用 data_table 最近的数据重新拟合 TS 模型（滑窗追平）。

        常规更新用 ``feed()`` + 预测即可；结构性变化后应走
        ``vault.fit_full()`` 全量重训。此方法保留用于兼容场景。
        """
        self._require_online("update_ts")
        self._require_single_entity("update_ts")
        dt = self.data_table
        if dt.empty:
            raise RuntimeError("data_table 为空。")
        tc = self.config.get("time_col", "time")

        for name, inferer in self.models.items():
            if inferer.paradigm != "ts":
                continue
            if names is not None and name not in names:
                continue
            model = inferer.model
            orig_size = (
                getattr(model, "train_size_", None)
                or getattr(model, "_n_train", None)
                or (len(getattr(model, "_y_train", [])) or None)
            )
            if orig_size is None:
                continue
            n = min(orig_size, len(dt))
            dt_slice = dt.iloc[-n:]
            dates = pd.to_datetime(dt_slice[tc]).values
            transformed = inferer._apply_transforms(dt_slice)
            y_full = transformed[inferer.target_names].to_numpy(dtype=float).reshape(-1)
            cols = inferer.exogenous_names
            x_full = transformed[cols].to_numpy(dtype=float) if cols else None
            model.fit_sequence(y_full, x_full, dates=dates)
            if dates is not None and len(dates) > 0:
                model._last_ds = pd.to_datetime(dates[-1])

    # ── 时间连续性校验（自 data_table）────────────────────────

    def _check_time_continuity(self, new_data: pd.DataFrame) -> None:
        new_times = pd.to_datetime(new_data[self.config.get("time_col", "time")])
        if self.data_table.empty:
            if self._history_end_time is not None:
                expected = self._history_end_time + self._time_delta
                if new_times[0] != expected:
                    self._raise_or_warn(
                        TimeGapError,
                        f"First feed time {new_times[0]} does not follow "
                        f"train_end {self._history_end_time}. Expected {expected}.",
                    )
            return
        last = pd.to_datetime(self.data_table[self.config.get("time_col", "time")].iloc[-1])
        if new_times[0] <= last:
            self._raise_or_warn(
                TimeOrderError,
                f"Time disorder: last={last}, new={new_times[0]}",
            )
        expected = last + self._time_delta
        for i, t in enumerate(new_times):
            expected_i = expected + i * self._time_delta
            if t != expected_i:
                self._raise_or_warn(
                    TimeGapError,
                    f"Time gap: last={last}, expected={expected_i}, got={t}.",
                )

    def _raise_or_warn(self, exc_type, msg: str) -> None:
        if self.strict:
            raise exc_type(msg)
        import warnings

        warnings.warn(f"[ModelVault] {msg}", stacklevel=3)

    # ════════════════════════════════════════════════════════════════
    # 模型更新：fit_full（全量数据训练，升级到上线态）
    # ════════════════════════════════════════════════════════════════

    def fit_full(
        self,
        model_names: list[str] | None = None,
        cache_dir: str | Path | None = None,
        verbose: bool = True,
        risk=None,
        skip_on_error: bool = True,
    ) -> ModelVault:
        """用 data_table 的 100% 数据训练最终上线模型（无留出）。

        vault 自带 task 档案与全量数据，因此可脱离 ForecastTask 独立执行
        （server 端 load 后可直接调用）。升级过程:

        - 运行区 ``models`` 替换为全量训练权重
        - ``phase`` → ``"full"``，此后 ``predict()`` / ``feed()`` 可用
        - ``fit_history`` 追加一条档案（时间戳/数据范围），可追溯
        - 原 compare 评估档案（metrics/test_predictions）保持不变

        Parameters
        ----------
        model_names : list of str or None
            要全量训练的模型名。默认 ``None`` 时使用当前运行区模型
            （即上一次 fit_full 的模型集）。
        cache_dir : str or Path or None, optional
            透传给内部训练流程的缓存目录。
        verbose : bool, default True
        risk : optional
            若提供，等价于随后调用 ``attach_risk(risk)``。
        skip_on_error : bool, default True
            设为 False 时任一模型失败都会抛出异常，保留原有运行区。

        Returns
        -------
        ModelVault
            self（原地升级）。
        """
        if not self.config:
            raise ValueError("vault 缺少 task 档案（config 为空），无法重建训练流程。")
        if risk is not None:
            self._require_single_entity("attach_risk")

        names = model_names or list(self.models.keys())
        if not names:
            raise ValueError(
                "未指定要训练的模型：vault 运行区为空且未传 model_names。"
                '请显式传入: vault.fit_full(["sf_auto_ets", ...])'
            )

        from copy import deepcopy

        from EpiAI import ForecastTask
        from EpiAI.dataset import TimeSplit

        transforms = deepcopy(self._transforms_def) if self._transforms_def is not None else None
        task = ForecastTask(
            data=self.data_table,
            target=self.config["targets"],
            features=self.config.get("features"),
            time_col=self.config.get("time_col", "time"),
            entity_col=self.config.get("entity_col"),
            freq=self.config.get("freq"),
            horizon=self.config.get("horizon", 3),
            lookback=self.config.get("lookback", 12),
            transforms=transforms,
            split=TimeSplit(train_ratio=1.0),
        )

        full_vault = task.fit_full(
            list(dict.fromkeys(names)),
            cache_dir=cache_dir,
            eval_vault=None,
            verbose=verbose,
            skip_on_error=skip_on_error,
        )
        # 运行区替换为全量权重
        self.models = full_vault.models
        self.bundle = full_vault.bundle
        # 无 compare 档案时补 metrics（NaN 占位），有则保留评估档案
        if self.metrics.empty:
            self.metrics = full_vault.metrics
        # 透传单模型失败明细（task.fit_full 的 skip_on_error 记录）
        self.fit_failures = full_vault.fit_failures

        self.fit_history.append(
            {
                "models": list(full_vault.models.keys()),
                "time": str(pd.Timestamp.now()),
                "n_rows": len(self.data_table),
                "last_time": str(self._history_end_time) if self._history_end_time else None,
                "phase_prev": self.phase,
            }
        )
        self.phase = "full"
        self._sync_time_state()

        if risk is not None:
            self.attach_risk(risk)
        return self

    # ════════════════════════════════════════════════════════════════
    # 风险：在线评分器挂载 + 离线档案评估（AUC 等）
    # ════════════════════════════════════════════════════════════════

    def attach_risk(self, risk) -> ModelVault:
        """挂载在线风险评分器（基于百分比/绝对值等的区间划分）。

        支持与 ``ForecastTask.deploy(risk=...)`` 相同的语法::

            vault.attach_risk("quantile")          # 多级 0-3（默认 70/90/95%）
            vault.attach_risk("quantile@0.80")     # 二分类预警
            vault.attach_risk(["quantile", "zscore@1.0", "threshold@500"])

        评分器基线 fit 在当前 data_table 上；之后每次 ``predict()``
        自动附加 ``{model}_{name}`` 风险列。
        """
        self._require_single_entity("attach_risk")
        from EpiAI.risk import RiskScorer

        risk_list: list[tuple[str, str | RiskScorer]] = []
        items = risk if isinstance(risk, list) else [risk]
        tc = self.config.get("time_col", "time")
        if len(self.config.get("targets") or []) > 1:
            raise ValueError("Risk scoring requires a single target")
        value_col = (self.config.get("targets") or [None])[0]

        for item in items:
            if isinstance(item, str):
                if "@" in item:
                    method, level_str = item.split("@", 1)
                    # 列名去掉小数点：quantile@0.90 → quantile_0_90
                    name = item.replace("@", "_").replace(".", "_")
                    risk_list.append((name, (method, float(level_str))))
                else:
                    risk_list.append((item, item))
            elif isinstance(item, RiskScorer):
                name = getattr(item, "method", "risk")
                risk_list.append((name, item))
            else:
                raise TypeError(f"Unsupported risk type: {type(item)}")

        for name, spec in risk_list:
            if isinstance(spec, str):
                scorer = RiskScorer(method=spec, time_col=tc, value_col=value_col)
            elif isinstance(spec, tuple):
                method, level = spec
                bounds_map = {
                    "quantile": [level, level, level],
                    "zscore": [level, level, level],
                    "threshold": [level, level, level],
                }
                scorer = RiskScorer(
                    method=method,
                    quantile_bounds=bounds_map["quantile"],
                    zscore_bounds=bounds_map["zscore"],
                    thresholds=bounds_map["threshold"],
                    binary=True,
                    time_col=tc,
                    value_col=value_col,
                )
            else:
                scorer = spec
            scorer.fit(self.data_table)
            self.risk_scorers[name] = scorer
        return self

    def evaluate_risk(
        self,
        risk: str | list[str] | None = None,
        method: str = "quantile",
        level: float = 0.90,
        event_method: str | None = None,
        event_level: float | None = None,
        persist: bool = False,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """校准式预警评估：为每个 (模型 × 风险策略) 估计 Youden 最优 cutoff。

        分两层语义（事件规则与模型阈值解耦）：

        ① 事件定义（业务侧，与模型无关）—— 风险策略
        （``quantile@0.90`` / ``zscore@1.0`` / ``threshold@500`` …）作用于
        **测试段 y_true**，二值化为事件 0/1；基准统计（分位/均值±σ）只取
        训练段（time < train_end，见 ``_eval_threshold_history``），与后续
        feed 解耦、可复现。

        ② 模型侧校准 —— 对每个模型在测试段 y_pred 上扫描候选阈值，取
        Youden（sens + spec − 1）最大的点作为该模型在该策略下的专属
        ``cutoff``。上线判定即 ``预测值 > cutoff``，取代旧版"所有模型
        共用一个统计阈值"的判定。

        Parameters
        ----------
        risk : str or list of str, optional
            一个或多个风险策略（``@level`` 语法，如 ``\"quantile@0.90\"``）。
            缺省时用 ``method``/``level`` 拼成单个策略（兼容旧签名）。
        method : str, default \"quantile\"
            risk=None 时的事件方法（quantile / zscore / threshold）。
        level : float, default 0.90
            risk=None 时的事件级别。
        event_method, event_level : str/float or None
            可选：显式覆盖事件定义（默认沿用策略本身的方法/级别）。
        persist : bool, default False
            是否将本次校准结果固化进 ``vault.risk_cutoffs``。只有
            persist=True 才写入/更新；feed()、predict()、模型重训均不
            改变已固化的 cutoff —— 换策略 = 换 spec 重新 persist。
        verbose : bool, default False
            persist 时打印固化摘要。

        Returns
        -------
        pd.DataFrame
            逐 (strategy, model) 一行：
            ``strategy, model, auc, cutoff, youden, sens, spec, hit_rate,
            fa_rate, precision, recall, f1, n_alerts, n_events, tp, fp,
            fn, tn``。cutoff 为 NaN 表示该模型无法校准（测试段无事件 /
            全事件 / 预测全 NaN），不会写入 risk_cutoffs。
        """
        self._require_single_entity("evaluate_risk")
        if not self.test_predictions:
            raise ValueError(
                "vault 无 compare 档案（test_predictions 为空）。" "请先执行 task.compare() 建档。"
            )

        if len(self.config.get("targets") or []) > 1:
            raise ValueError("Risk evaluation requires a single target")
        history = self._eval_threshold_history()
        target = (self.config.get("targets") or [None])[0]
        if target is None or history is None or history.empty:
            raise ValueError("vault 档案缺少训练数据/目标列，无法计算事件基准。")
        assert history is not None

        if risk is None:
            specs = [f"{method}@{level}"]
        elif isinstance(risk, str):
            specs = [risk]
        else:
            specs = list(risk)

        records: list[dict] = []
        for spec in specs:
            sname, smethod, slevel = _parse_risk_spec(spec)
            em = event_method or smethod
            el = float(event_level) if event_level is not None else slevel
            event_threshold = _compute_threshold(history, target, em, el)

            cutoffs_tbl: dict[str, dict] = {}
            for model_name, td in self.test_predictions.items():
                y_true = td["y_true"].values.astype(float)
                y_pred = td["y_pred"].values.astype(float)
                events = (y_true > event_threshold).astype(int)
                op = _youden_operating_point(events, y_pred)

                auc = np.nan
                try:
                    from sklearn.metrics import roc_auc_score

                    valid = ~np.isnan(y_pred)
                    auc = float(roc_auc_score(events[valid], y_pred[valid]))
                except Exception:
                    auc = np.nan

                recall = op["sens"]  # Youden 点上的召回
                precision = _safe_ratio(op["tp"], op["tp"] + op["fp"])
                n_alerts = op["tp"] + op["fp"] if np.isfinite(op["tp"]) else np.nan
                records.append(
                    {
                        "strategy": sname,
                        "model": model_name,
                        "auc": auc,
                        "cutoff": op["cutoff"],
                        "youden": op["youden"],
                        "sens": op["sens"],
                        "spec": op["spec"],
                        "hit_rate": recall,
                        "fa_rate": _safe_ratio(op["fp"], op["fp"] + op["tn"]),
                        "precision": precision,
                        "recall": recall,
                        "f1": _safe_ratio(2 * precision * recall, precision + recall),
                        "n_alerts": n_alerts,
                        "n_events": int((events == 1).sum()),
                        "tp": op["tp"],
                        "fp": op["fp"],
                        "fn": op["fn"],
                        "tn": op["tn"],
                    }
                )

                if persist and np.isfinite(op["cutoff"]):
                    cutoffs_tbl[model_name] = {
                        "cutoff": float(op["cutoff"]),
                        "youden": float(op["youden"]),
                        "sens": float(op["sens"]),
                        "spec": float(op["spec"]),
                        "auc": auc if np.isfinite(auc) else None,
                        "event_method": em,
                        "event_level": float(el),
                        "event_threshold": float(event_threshold),
                        "estimated_at": str(pd.Timestamp.now()),
                    }
            if persist and cutoffs_tbl:
                # 整表写回：同策略重估以本次为准（含被剔除的模型）
                self.risk_cutoffs[sname] = cutoffs_tbl
                if verbose:
                    print(
                        f"[evaluate_risk] 固化 {len(cutoffs_tbl)} 个模型 cutoff "
                        f"→ risk_cutoffs['{sname}'] (event_threshold="
                        f"{event_threshold:.4g})"
                    )

        if not records:
            raise RuntimeError("无评估记录生成。")
        cols = [
            "strategy",
            "model",
            "auc",
            "cutoff",
            "youden",
            "sens",
            "spec",
            "hit_rate",
            "fa_rate",
            "precision",
            "recall",
            "f1",
            "n_alerts",
            "n_events",
            "tp",
            "fp",
            "fn",
            "tn",
        ]
        df = pd.DataFrame(records)[cols]
        # 输出顺序：策略按传入顺序分组，组内按 auc 降序（NaN 排最后）。
        # lexsort 以最后一个键为主排序键。
        order_map = {s: i for i, s in enumerate(df["strategy"].unique())}
        strat_codes = np.array([order_map[s] for s in df["strategy"]])
        auc_arr = df["auc"].to_numpy(dtype=float)
        auc_key = np.where(np.isnan(auc_arr), np.inf, -auc_arr)  # NaN 排最后
        return df.iloc[np.lexsort((auc_key, strat_codes))].reset_index(drop=True)

    def _eval_threshold_history(self):
        """返回阈值基准：data_table 训练段（time < train_end）的 DataFrame。"""
        if self.data_table.empty:
            return None
        tc = self.config.get("time_col", "time")
        split = self.config.get("split") or {}
        train_end = split.get("train_end")
        if split.get("type") == "EntityTimeSplit":
            # evaluate_risk already checked the archive has one entity.
            entity = self.data_table[self.config["entity_col"]].iloc[0]
            train_end = next(
                row["train_end"] for row in split["split_map"] if row["entity"] == entity
            )
        if split.get("train_ratio") is not None:
            n = max(1, int(len(self.data_table) * split["train_ratio"]))
            return self.data_table.iloc[:n]
        if train_end:
            return self.data_table[pd.to_datetime(self.data_table[tc]) < pd.Timestamp(train_end)]
        return self.data_table

    def save(self, path: str | Path) -> str:
        """持久化 vault（档案 + 上线模型 + 全量数据）到目录。

        Directory::

            manifest.json        # models/metrics/phase
            config.json          # task 档案（问题定义 + 切分边界）
            transforms.pkl       # 变换定义（供 fit_full 重建）
            data_table.parquet   # 唯一全量原始观测
            test_predictions/    # compare 档案：每模型测试集预测
            fit_history.json     # 历次 fit_full 记录
            risk_*.pkl           # 在线风险评分器（若有）
            risk_cutoffs.json    # 校准档案（模型专属 cutoff，若有）
            <name>/model.zip     # 上线模型包

        Parameters
        ----------
        path : str or Path
            Directory path (created if it doesn't exist).

        Returns
        -------
        str
            Absolute path to the vault directory.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._path = path

        # ── 运行区模型 ────────────────────────────────────────
        for name, pip in self.models.items():
            model_dir = path / name
            model_dir.mkdir(exist_ok=True)
            pip.save(str(model_dir / "model.zip"))
            meta = {
                "model": name,
                "paradigm": pip.paradigm,
                "model_class": f"{type(pip.model).__module__}.{type(pip.model).__name__}",
                "lookback": pip.lookback,
                "horizon": pip.horizon,
                "n_features": len(pip.feature_names),
                "n_targets": len(pip.target_names),
                "feature_names": pip.feature_names,
                "target_names": pip.target_names,
                "model_config": pip.model_config,
            }
            if name in self.metrics.index:
                row = self.metrics.loc[name]
                meta["metrics"] = {
                    k: (
                        float(v)
                        if isinstance(v, (np.floating, float))
                        else int(v) if isinstance(v, (np.integer, int)) else v
                    )
                    for k, v in row.to_dict().items()
                    if k != "model"
                }
            (model_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

        # ── 档案 / 数据 / 配置 ────────────────────────────────
        manifest = {
            "models": list(self.models.keys()),
            "n_models": len(self.models),
            "phase": self.phase,
            "created": str(pd.Timestamp.now()),
        }
        manifest["metrics"] = {
            name: {
                k: (
                    float(v)
                    if isinstance(v, (np.floating, float))
                    else int(v) if isinstance(v, (np.integer, int)) else v
                )
                for k, v in row.to_dict().items()
            }
            for name, row in self.metrics.iterrows()
        }
        if not self.metrics_by_target.empty:
            manifest["metrics_by_target"] = self.metrics_by_target.reset_index().to_dict("records")
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        if self.config:
            (path / "config.json").write_text(json.dumps(self.config, indent=2, ensure_ascii=False))
        (path / "transforms.pkl").write_bytes(
            pickle.dumps(self._transforms_def) if self._transforms_def is not None else b""
        )
        (path / "fit_history.json").write_text(
            json.dumps(self.fit_history, indent=2, ensure_ascii=False)
        )
        if not self.data_table.empty:
            try:
                self.data_table.to_parquet(path / "data_table.parquet")
            except ImportError:
                self.data_table.to_csv(path / "data_table.csv", index=False)
        # compare 档案：测试集预测
        tp_dir = path / "test_predictions"
        tp_dir.mkdir(exist_ok=True)
        for name, td in self.test_predictions.items():
            td.to_csv(tp_dir / f"{name}.csv", index=False)
        # 在线风险评分器
        for sname, scorer in self.risk_scorers.items():
            with open(path / f"risk_{sname}.pkl", "wb") as f:
                pickle.dump(scorer, f)
        # 校准档案（模型专属 cutoff，evaluate_risk(persist=True) 固化）
        if self.risk_cutoffs:
            (path / "risk_cutoffs.json").write_text(
                json.dumps(self.risk_cutoffs, indent=2, ensure_ascii=False)
            )
        return str(path.resolve())

    @classmethod
    def load(cls, path: str | Path) -> ModelVault:
        """加载 vault 目录（server 端唯一入口）。

        支持两种格式：
        - 新格式：含 config.json / data_table.parquet 的自包含 vault
        - 旧格式（DeploymentRuntime 目录或纯 vault 目录）：无 config 时
          视作 legacy，尽量从 manifest/模型恢复；phase 标记为 "legacy"。
        """
        path = Path(path)
        if not (path / "manifest.json").exists():
            # 旧 DeploymentRuntime 目录（顶层 runtime_meta.json + vault/）
            if (path / "runtime_meta.json").exists():
                return DeploymentRuntime.load(path)
            raise FileNotFoundError(f"Not a vault directory: {path}")
        manifest = json.loads((path / "manifest.json").read_text())
        metrics = pd.DataFrame(manifest["metrics"]).T
        metrics.index.name = "model"

        models: dict[str, InferencePipeline] = {}
        for name in manifest["models"]:
            model_zip = path / name / "model.zip"
            if model_zip.exists():
                models[name] = InferencePipeline.load(str(model_zip))

        vault = cls(models, metrics, bundle=None)
        if manifest.get("metrics_by_target"):
            vault.metrics_by_target = pd.DataFrame(manifest["metrics_by_target"]).set_index(
                ["model", "target"]
            )
        vault.phase = manifest.get("phase", "legacy")
        vault._path = path

        # 兼容旧 runtime 目录：模型在 vault/ 子目录
        if not models and (path / "vault").exists():
            return DeploymentRuntime.load(path)

        if (path / "config.json").exists():
            vault.config = json.loads((path / "config.json").read_text())
        elif models:
            # legacy：从任一模型推断最小配置
            ref = next(iter(models.values()))
            vault.config = {
                "time_col": "time",
                "freq": "MS",
                "lookback": ref.lookback,
                "horizon": ref.horizon,
                "targets": ref.target_names,
                "features": ref.feature_names,
                "split": {},
                "created": None,
            }
            vault.phase = "legacy"

        t_path = path / "transforms.pkl"
        if t_path.exists():
            raw = t_path.read_bytes()
            vault._transforms_def = pickle.loads(raw) if raw else None

        # Preserve identifiers such as "001" and "NA" in the CSV fallback.
        col = vault.config.get("entity_col")
        tc = vault.config.get("time_col", "time")
        converters = {col: str} if col and vault.config.get("entity_is_string") else {}
        # 全量数据
        dt_path = path / "data_table.parquet"
        if dt_path.exists():
            vault.data_table = pd.read_parquet(dt_path)
        else:
            csv_path = path / "data_table.csv"
            if csv_path.exists():
                vault.data_table = pd.read_csv(csv_path, converters=converters)
        if tc in vault.data_table:
            vault.data_table[tc] = pd.to_datetime(vault.data_table[tc])

        # compare 档案：测试集预测
        tp_dir = path / "test_predictions"
        if tp_dir.exists():
            for csv in sorted(tp_dir.glob("*.csv")):
                keys = dict(converters)
                if keys:
                    keys["entity"] = str
                table = pd.read_csv(csv, converters=keys)
                for date_col in (tc, "time", "as_of", "first_target_time"):
                    if date_col in table and date_col != col:
                        table[date_col] = pd.to_datetime(table[date_col])
                vault.test_predictions[csv.stem] = table

        # fit 历史 / 风险评分器
        fh = path / "fit_history.json"
        if fh.exists():
            vault.fit_history = json.loads(fh.read_text())
        for pkl in sorted(path.glob("risk_*.pkl")):
            sname = pkl.stem.replace("risk_", "", 1)
            with open(pkl, "rb") as f:
                vault.risk_scorers[sname] = pickle.load(f)

        # 校准档案（模型专属 cutoff）
        rc_path = path / "risk_cutoffs.json"
        if rc_path.exists():
            vault.risk_cutoffs = json.loads(rc_path.read_text())

        vault._sync_time_state()
        return vault

    def __repr__(self) -> str:
        return (
            f"ModelVault(phase={self.phase}, {len(self.models)} models, "
            f"{len(self.data_table)} rows)"
        )


# =====================================================================
# DeploymentRuntime — production deployment with unified data table
# =====================================================================


class TimeGapError(ValueError):
    """Raised when new data creates a time gap."""


class TimeOrderError(ValueError):
    """Raised when new data is older than the latest record."""


class BufferError(RuntimeError):
    """Raised when data_table has fewer rows than a model's lookback."""


class DeploymentRuntime(ModelVault):
    """[兼容壳] 旧「部署运行时」—— v0.8 起职责已并入 ModelVault。

    ModelVault 现为唯一生命周期单元：自带 task 档案、全量数据表与
    在线 predict()/feed()/fit_full()/evaluate_risk() 能力。

    本类仅为旧代码/旧目录的平滑迁移保留：构造签名、refit()、save/load
    沿用旧用法但内部委托 ModelVault。新代码请直接使用 ModelVault。
    """

    def __init__(
        self,
        vault: ModelVault | None = None,
        time_col: str = "time",
        time_unit: str = "MS",
        strict: bool = True,
        data_table: pd.DataFrame | None = None,
    ):
        if vault is None:
            vault = ModelVault({}, pd.DataFrame(), None)
        super().__init__(models=vault.models, metrics=vault.metrics, bundle=vault.bundle)
        # 状态迁移
        self.phase = getattr(vault, "phase", "full")
        self.config = dict(getattr(vault, "config", {}) or {})
        self._transforms_def = getattr(vault, "_transforms_def", None)
        self.fit_history = list(getattr(vault, "fit_history", []))
        self.test_predictions = dict(getattr(vault, "test_predictions", {}))
        self.metrics_by_target = getattr(vault, "metrics_by_target", pd.DataFrame()).copy()
        self.risk_scorers = dict(getattr(vault, "risk_scorers", {}))
        self.risk_cutoffs = dict(getattr(vault, "risk_cutoffs", {}))
        self.strict = strict
        if not self.config:
            self.config = {
                "time_col": time_col,
                "freq": time_unit,
                "lookback": 12,
                "horizon": 3,
                "targets": [],
                "features": None,
                "split": {},
                "created": None,
            }
        self.config.setdefault("time_col", time_col)
        self.config.setdefault("freq", time_unit)
        if data_table is not None:
            self.data_table = data_table.copy()
        else:
            self.data_table = getattr(vault, "data_table", pd.DataFrame()).copy()
        tc = self.config.get("time_col", "time")
        if not self.data_table.empty and tc in self.data_table.columns:
            self.data_table[tc] = pd.to_datetime(self.data_table[tc])
        self._sync_time_state()

    # ── 兼容：refit → fit_full ─────────────────────────────────

    def refit(
        self,
        model_names: list[str] | None = None,
        cache_dir: str | Path | None = None,
        verbose: bool = True,
    ):
        """[弃用] 等价于 ModelVault.fit_full()（全量数据重训上线模型）。"""
        import warnings

        warnings.warn(
            "DeploymentRuntime.refit() 已由 ModelVault.fit_full() 取代："
            "vault 自带全量数据，直接 vault.fit_full(...) 即可。",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.fit_full(model_names=model_names, cache_dir=cache_dir, verbose=verbose)

    # ── 兼容：save/load（新格式与 ModelVault 互通）───────────

    def save(self, path: str | Path) -> str:
        """持久化（输出新 vault 格式，ModelVault.load 可直接读取）。"""
        return ModelVault.save(self, path)

    @classmethod
    def load(cls, path: str | Path) -> DeploymentRuntime:
        """加载部署目录；兼容旧 runtime_meta.json 格式与 ModelVault.load。"""
        path = Path(path)
        if (path / "config.json").exists() or not (path / "runtime_meta.json").exists():
            return ModelVault.load(path)
        # ── 旧 DeploymentRuntime 目录 ──────────────────────────
        meta = json.loads((path / "runtime_meta.json").read_text())
        vault_path = path / "vault"
        vault = (
            ModelVault.load(vault_path)
            if vault_path.exists()
            else ModelVault({}, pd.DataFrame(), None)
        )
        runtime = cls(
            vault=vault,
            time_col=meta.get("time_col", "time"),
            time_unit=meta.get("time_unit", "MS"),
            strict=meta.get("strict", True),
        )
        dt_path = path / "data_table.parquet"
        if dt_path.exists():
            runtime.data_table = pd.read_parquet(dt_path)
        else:
            csv_path = path / "data_table.csv"
            if csv_path.exists():
                runtime.data_table = pd.read_csv(csv_path)
        tc = runtime.config.get("time_col", "time")
        if not runtime.data_table.empty and tc in runtime.data_table.columns:
            runtime.data_table[tc] = pd.to_datetime(runtime.data_table[tc])
        if meta.get("history_end_time"):
            runtime._history_end_time = pd.Timestamp(meta["history_end_time"])
        for pkl in sorted(path.glob("risk_*.pkl")):
            sname = pkl.stem.replace("risk_", "", 1)
            with open(pkl, "rb") as f:
                runtime.risk_scorers[sname] = pickle.load(f)
        runtime.phase = "legacy"
        runtime._sync_time_state()
        return runtime


__all__ = [
    "InferencePipeline",
    "ModelVault",
    "DeploymentRuntime",
    "TimeGapError",
    "TimeOrderError",
    "BufferError",
]
