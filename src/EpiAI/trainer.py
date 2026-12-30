"""
EpiAITrainer — unified training entry point.

Automatically routes to the correct training strategy based on
the model's ``paradigm()``:

- ``"torch"``    → epoch loop, AdamW, EarlyStopping, LR scheduler
- ``"sklearn"``  → one-shot ``model.fit(train_x, train_y, ...)``
- ``"ts"``       → ``model.fit_sequence(y_train)`` + ``predict_sequence(y_test)``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from EpiAI.models.base import BaseForecaster

# =====================================================================
# TrainResult
# =====================================================================


@dataclass
class TrainResult:
    """Unified training output across all model families.

    Attributes
    ----------
    model : BaseForecaster
        The trained model instance.
    predictions : np.ndarray
        Test-set predictions, shape ``(N, horizon, target_dim)``,
        **inverse-transformed** back to original scale.
    metrics : pd.DataFrame
        Per-target, per-split evaluation metrics
        (MAE, RMSE, MAPE, R², PearsonR).
    history : dict or None
        Training history (loss curves for torch models).
    prediction_index : pd.DataFrame or None
        One row per prediction (entity, as_of, first_target_time). Window
        models include the final origins even when fewer than horizon
        targets are known. For TS models the origin depends on the model.
    actuals : np.ndarray or None
        Observations on the original scale, shape (N, target_dim), aligned
        to predictions[:, 0, :]. These pairs are used to compute metrics.
    """

    model: BaseForecaster
    predictions: np.ndarray
    metrics: pd.DataFrame
    history: dict | None = None
    prediction_index: pd.DataFrame | None = None
    actuals: np.ndarray | None = None

    def __repr__(self) -> str:
        return (
            f"TrainResult(model={type(self.model).__name__}, "
            f"preds={self.predictions.shape}, "
            f"metrics={self.metrics.shape})"
        )


# =====================================================================
# EpiAITrainer
# =====================================================================


class EpiAITrainer:
    """Unified trainer that auto-routes by model paradigm.

    Parameters
    ----------
    model : BaseForecaster
        An instantiated model (any paradigm).
    loss : torch.nn.Module or None, optional
        Loss function.  Only used for ``"torch"`` models.
        Sklearn and TS models ignore this parameter.
    optimizer_config : dict or None, optional
        Optimizer kwargs (``lr``, ``weight_decay``, …).
        Only used for ``"torch"`` models.
    early_stopping_config : dict or None, optional
        Early-stopping kwargs (``patience``, ``min_delta``, …).
        Only used for ``"torch"`` models.
    device : str, optional
        Torch device (``"auto"``, ``"cuda"``, ``"cpu"``).
        Only used for ``"torch"`` models.
    verbose : bool, optional
        Print progress during training.
    """

    def __init__(
        self,
        model: BaseForecaster,
        loss=None,
        optimizer_config: dict | None = None,
        early_stopping_config: dict | None = None,
        device: str = "auto",
        verbose: bool = True,
    ) -> None:
        self.model = model
        self.loss = loss
        self.optimizer_config = optimizer_config or {}
        self.early_stopping_config = early_stopping_config or {}
        self.device = device
        self.verbose = verbose

    # ── Public entry point ──────────────────────────────────────────

    def fit(self, bundle) -> TrainResult:
        """Train the model using data from a ``PipelineBundle``.

        Parameters
        ----------
        bundle : PipelineBundle
            Output of ``ForecastPipeline.run()``.

        Returns
        -------
        TrainResult
        """
        paradigm = self.model.paradigm()

        if paradigm == "tsfm":
            raise ValueError("TSFM is inference-only; call model.predict(context, horizon)")
        if paradigm in ("torch", "sklearn") and not len(bundle.train_x):
            raise ValueError("训练集没有完整窗口。请增加训练历史或缩短 lookback 和 horizon。")
        if paradigm == "torch":
            return self._fit_torch(bundle)
        elif paradigm == "sklearn":
            return self._fit_sklearn(bundle)
        elif paradigm == "ts":
            return self._fit_ts(bundle)
        else:
            raise ValueError(f"Unknown paradigm: {paradigm}")

    # ── Full-data path (no hold-out) ────────────────────────────────

    def fit_full(self, bundle) -> TrainResult:
        """在完整数据集上训练模型，不做留出评估（用于最终上线模型）。

        与 ``fit(bundle)`` 的分工：fit() 在 train 上训练、在 test 上评估，
        用于模型**选择**；fit_full() 忽略 val/test，让 100% 数据参与训练，
        用于模型**上线**。二者由 ``ForecastTask.compare()`` 与
        ``ForecastTask.fit_full()`` 分别调用，形成
        「切分评估选型 → 全量训练 → 冻结部署」的生产流程。

        Notes
        -----
        - 传入的 bundle 须为全量 bundle（``TimeSplit(train_ratio=1.0)``），
          使 ``train_df`` / ``train_x`` 覆盖全部数据行。
        - 不产生 test 预测与指标——全量模型没有诚实的样本外指标，
          模型选择必须来自 fit()/compare() 的留出评估。
        - TS 模型的 ``_last_ds`` 会被设为最后一条训练时间戳，使
          ``DeploymentRuntime.predict`` 直接从数据末尾外推（gap=0）。
        """
        paradigm = self.model.paradigm()
        if paradigm in ("torch", "sklearn") and not len(bundle.train_x):
            raise ValueError("训练集没有完整窗口。请增加训练历史或缩短 lookback 和 horizon。")
        if paradigm == "torch":
            return self._fit_torch_full(bundle)
        elif paradigm == "tsfm":
            raise ValueError("TSFM is inference-only; call model.predict(context, horizon)")
        elif paradigm == "sklearn":
            return self._fit_sklearn_full(bundle)
        elif paradigm == "ts":
            return self._fit_ts_full(bundle)
        else:
            raise ValueError(f"Unknown paradigm: {paradigm}")

    def _empty_result(self) -> TrainResult:
        """fit_full 的结果：模型已训练，无测试预测与指标。"""
        return TrainResult(
            model=self.model,
            predictions=np.empty((0,), dtype=np.float32),
            metrics=pd.DataFrame(columns=["target", "MAE", "RMSE", "MAPE", "R2", "PearsonR", "n"]),
            history=getattr(self, "_history", None),
        )

    # ── Torch path ──────────────────────────────────────────────────

    def _fit_torch(self, bundle):
        # Without complete validation labels there is no early stopping
        # signal. Use the fixed epoch budget and still score the holdout.
        if bundle.val_x is None or len(bundle.val_x) == 0:
            self._fit_torch_full(bundle)
            self.model.eval()
            return self._evaluate_windows(bundle)
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError as exc:
            raise ImportError("PyTorch is required for torch-paradigm models.") from exc

        device = self._resolve_device()
        self._history = {"train_loss": [], "val_loss": []}

        model = self.model.to(device)
        loss_fn = self.loss or nn.MSELoss()

        # Split optimizer_config into AdamW params vs training config
        _opt_keys = {"lr", "weight_decay", "betas", "eps", "amsgrad"}
        _opt_kw = {k: v for k, v in self.optimizer_config.items() if k in _opt_keys}
        optimizer = torch.optim.AdamW(model.parameters(), **_opt_kw if _opt_kw else {"lr": 1e-3})
        early_stopper = self._make_early_stopper()

        batch_size = self.optimizer_config.get("batch_size", 32)
        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(bundle.train_x, dtype=torch.float32),
                torch.tensor(bundle.train_y, dtype=torch.float32),
            ),
            batch_size=batch_size,
            shuffle=True,
        )
        val_loader = DataLoader(
            TensorDataset(
                torch.tensor(bundle.val_x, dtype=torch.float32),
                torch.tensor(bundle.val_y, dtype=torch.float32),
            ),
            batch_size=256,
        )

        max_epochs = self.optimizer_config.get("max_epochs", 50)
        for epoch in range(1, max_epochs + 1):
            train_loss = self._train_epoch(model, train_loader, loss_fn, optimizer, device)
            val_loss = self._eval_epoch(model, val_loader, loss_fn, device)

            self._history["train_loss"].append(train_loss)
            self._history["val_loss"].append(val_loss)

            if self.verbose:
                print(f"Epoch [{epoch}/{max_epochs}] " f"train={train_loss:.6f} val={val_loss:.6f}")

            early_stopper.step(val_loss, model)
            if early_stopper.should_stop:
                if self.verbose:
                    print(f"Early stopping at epoch {epoch}")
                break

        early_stopper.restore(model)

        # Predict
        model.eval()
        with torch.no_grad():
            return self._evaluate_windows(bundle)

    def _fit_torch_full(self, bundle):
        """Torch 全量训练：无验证集 → 无 early stopping，按固定 epoch 预算训练。"""
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError as exc:
            raise ImportError("PyTorch is required for torch-paradigm models.") from exc

        device = self._resolve_device()
        self._history = {"train_loss": []}

        model = self.model.to(device)
        loss_fn = self.loss or nn.MSELoss()

        _opt_keys = {"lr", "weight_decay", "betas", "eps", "amsgrad"}
        _opt_kw = {k: v for k, v in self.optimizer_config.items() if k in _opt_keys}
        optimizer = torch.optim.AdamW(model.parameters(), **_opt_kw if _opt_kw else {"lr": 1e-3})

        batch_size = self.optimizer_config.get("batch_size", 32)
        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(bundle.train_x, dtype=torch.float32),
                torch.tensor(bundle.train_y, dtype=torch.float32),
            ),
            batch_size=batch_size,
            shuffle=True,
        )

        max_epochs = self.optimizer_config.get("max_epochs", 50)
        for epoch in range(1, max_epochs + 1):
            train_loss = self._train_epoch(model, train_loader, loss_fn, optimizer, device)
            self._history["train_loss"].append(train_loss)
            if self.verbose:
                print(f"Epoch [{epoch}/{max_epochs}] train={train_loss:.6f}")

        return self._empty_result()

    # ── Sklearn path ────────────────────────────────────────────────

    def _fit_sklearn(self, bundle):
        validation = {}
        if bundle.val_x is not None and len(bundle.val_x):
            validation = {"val_x": bundle.val_x, "val_y": bundle.val_y}
        self.model.fit(bundle.train_x, bundle.train_y, **validation)
        return self._evaluate_windows(bundle)

    def _fit_sklearn_full(self, bundle):
        """Sklearn 全量训练：直接 fit 全部窗口样本，无需 val/test。"""
        self.model.fit(bundle.train_x, bundle.train_y)
        return self._empty_result()

    # ── TimeSeries path ─────────────────────────────────────────────

    @staticmethod
    def _require_single_series(bundle):
        # Never feed observations of different cities into one stateful model,
        # including a split that assigns different cities to train and test.
        col = bundle.entity_col
        if col and bundle.data.df[col].nunique(dropna=False) > 1:
            raise ValueError(
                f"TS models require a single entity. {col!r} 包含多个地区，"
                "请按地区拆分数据，每个地区单独拟合一个统计模型。"
            )

    @staticmethod
    def _ts_targets(bundle, split):
        # Keep the time dimension even for a single observation.
        y = bundle.get_y_series(split)
        return y[:, 0] if y.shape[1] == 1 else y

    def _fit_ts(self, bundle):
        self._require_single_series(bundle)
        # ── TS 模型不使用验证集，合入训练集 ────────────────
        # 验证集对 TS 模型无意义（无 early stopping、无超参选择），
        # 且会在训练集和测试集之间制造日期 gap，导致 forecast 错位。
        y_train = self._ts_targets(bundle, "train")
        y_test = self._ts_targets(bundle, "test")

        # Extract real dates from the bundle
        try:
            time_col = bundle.data.time_col
            train_dates = bundle.train_df[time_col].values
            test_dates = bundle.test_df[time_col].values
        except (AttributeError, KeyError):
            train_dates = test_dates = None

        # Merge val into train (TS models don't use val)
        if bundle.val_df is not None:
            y_val = self._ts_targets(bundle, "val")
            y_train = np.concatenate([y_train, y_val])
            if train_dates is not None:
                val_dates = bundle.val_df[time_col].values
                train_dates = np.concatenate([train_dates, val_dates])

        # Strip feature columns that overlap with targets.
        _overlap = set(bundle.feature_names) & set(bundle.target_names)
        if _overlap:
            _keep = [c for c in bundle.feature_names if c not in _overlap]
            if _keep:
                _idx = [bundle.feature_names.index(c) for c in _keep]
                x_train = bundle.get_X_series("train")[:, _idx]
                x_test = bundle.get_X_series("test")[:, _idx]
                # Merge val X into train X
                if bundle.val_df is not None:
                    x_val = bundle.get_X_series("val")[:, _idx]
                    x_train = np.concatenate([x_train, x_val])
            else:
                x_train = x_test = None
        else:
            x_train = bundle.get_X_series("train") if bundle.feature_names else None
            x_test = bundle.get_X_series("test") if bundle.feature_names else None
            # Merge val X into train X
            if bundle.val_df is not None and x_train is not None:
                x_val = bundle.get_X_series("val")
                x_train = np.concatenate([x_train, x_val])
        # ── 验证集已合入训练集，train 与 test 直接相邻 ──────────

        # 为所有 TS 模型设置 _last_ds（供 DeploymentRuntime 使用）
        # 这样每个 TS 模型都知道自己的训练结束日期
        if train_dates is not None and len(train_dates) > 0:
            self.model._last_ds = pd.to_datetime(train_dates[-1])

        # Check how many targets this TS model supports
        n_targets = len(bundle.target_names)
        sup = getattr(self.model, "target_dim_supported", 1)
        if sup != "n" and n_targets != sup:
            raise ValueError(
                f"{type(self.model).__name__} supports "
                f"{'univariate' if sup == 1 else f'{sup}-variable'} targets, "
                f"got {n_targets} target(s): {bundle.target_names}. "
                f"TS models are typically univariate; "
                f"train one model per target."
            )

        # Drop X if the model does not support exogenous features
        if not getattr(self.model, "exogenous_supported", False):
            x_train = x_test = None

        # Fit and predict
        self.model.fit_sequence(y_train, x_train, dates=train_dates)
        preds = self.model.predict_sequence(
            y_test,
            x_test,
            update_state=False,
            dates=test_dates,
        )

        # preds 已直接与测试期对齐（无 gap 需要截取）

        # Ensure preds is numpy array, (N, horizon, target_dim)
        if isinstance(preds, pd.DataFrame):
            preds = preds["y_pred"].values
        preds = np.asarray(preds, dtype=np.float32)
        if preds.ndim == 1:
            preds = preds.reshape(-1, 1, 1)
        elif preds.ndim == 2:
            preds = preds.reshape(preds.shape[0], -1, 1)

        # Some TS models forecast the holdout at once, others update
        # after each step. A shared as_of date would mislabel one of them.
        col = bundle.entity_col
        index = pd.DataFrame(
            {
                "entity": bundle.test_df[col].to_numpy() if col else None,
                "as_of": pd.NaT,
                "first_target_time": pd.to_datetime(bundle.test_df[bundle.time_col]).array,
            }
        )
        return self._build_result(bundle, preds, bundle.get_y_series("test"), index)

    def _fit_ts_full(self, bundle):
        """TS 全量训练：整段序列一次性 fit，无测试集对齐问题。"""
        self._require_single_series(bundle)
        y_train = self._ts_targets(bundle, "train")

        try:
            time_col = bundle.data.time_col
            dates = bundle.train_df[time_col].values
        except (AttributeError, KeyError):
            dates = None

        # 外生变量准备：剔除与目标重叠的自回归列；无外生支持的模型置空
        x_train = bundle.get_X_series("train") if bundle.feature_names else None
        if x_train is not None:
            _overlap = set(bundle.feature_names) & set(bundle.target_names)
            if _overlap:
                _keep = [c for c in bundle.feature_names if c not in _overlap]
                if _keep:
                    _idx = [bundle.feature_names.index(c) for c in _keep]
                    x_train = x_train[:, _idx]
                else:
                    x_train = None
        if x_train is not None and not getattr(self.model, "exogenous_supported", False):
            x_train = None

        n_targets = len(bundle.target_names)
        sup = getattr(self.model, "target_dim_supported", 1)
        if sup != "n" and n_targets != sup:
            raise ValueError(
                f"{type(self.model).__name__} supports "
                f"{'univariate' if sup == 1 else f'{sup}-variable'} targets, "
                f"got {n_targets} target(s): {bundle.target_names}. "
                f"TS models are typically univariate; "
                f"train one model per target."
            )

        self.model.fit_sequence(y_train, x_train, dates=dates)
        if dates is not None and len(dates) > 0:
            self.model._last_ds = pd.to_datetime(dates[-1])
        return self._empty_result()

    # ── Internal helpers ────────────────────────────────────────────

    def _evaluate_windows(self, bundle) -> TrainResult:
        # Complete H-step windows (bundle.test_x) omit the last H-1 origins
        # of *each* region. Request one known target per origin for scoring.
        x, y, index = bundle.evaluation_windows(coverage="first_step", split="test")
        if not len(x):
            raise ValueError(
                "测试集没有可评分的窗口。请检查各地区的历史长度和测试期，"
                "如需用全部数据训练，请使用 fit_full()。"
            )
        predictions = self.model.predict(x)
        return self._build_result(bundle, predictions, y[:, 0, :], index)

    def _build_result(self, bundle, predictions, y_true, index) -> TrainResult:
        predictions = np.asarray(predictions)
        n, outputs = len(index), len(bundle.target_names)
        if (
            predictions.ndim != 3
            or predictions.shape[0] != n
            or (predictions.shape[1] < 1 or predictions.shape[2] != outputs)
        ):
            raise ValueError(
                f"Expected predictions shaped ({n}, horizon, {outputs}), "
                f"got {predictions.shape}."
            )
        if y_true.shape != (n, outputs):
            raise ValueError(f"Expected observations shaped ({n}, {outputs}), got {y_true.shape}.")
        actuals = y_true.copy()
        predictions = inverse_predictions(
            predictions,
            bundle.target_names,
            bundle.transforms,
            y_true=actuals,
        )
        return TrainResult(
            model=self.model,
            predictions=predictions,
            metrics=_compute_metrics(actuals, predictions, bundle.target_names),
            history=getattr(self, "_history", None),
            prediction_index=index.reset_index(drop=True),
            actuals=actuals,
        )

    def _resolve_device(self):
        if self.device != "auto":
            return self.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            elif torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        except ImportError:
            return "cpu"

    def _make_early_stopper(self):
        from .train import EarlyStopping

        return EarlyStopping(**self.early_stopping_config)

    def _train_epoch(self, model, loader, loss_fn, optimizer, device):
        import torch

        model.train()
        total_loss, total = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            if self.optimizer_config.get("grad_clip_val"):
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.optimizer_config["grad_clip_val"]
                )
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            total += x.size(0)
        return total_loss / max(total, 1)

    def _eval_epoch(self, model, loader, loss_fn, device):
        model.eval()
        import torch

        total_loss, total = 0.0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                loss = loss_fn(model(x), y)
                total_loss += loss.item() * x.size(0)
                total += x.size(0)
        return total_loss / max(total, 1)


# ── Shared inverse helper (used by Trainer and InferencePipeline) ──


def inverse_predictions(
    predictions: np.ndarray,
    target_names: list[str],
    transforms: Any,
    y_true: np.ndarray | None = None,
) -> np.ndarray:
    """Inverse-transform predictions per target column.

    Parameters
    ----------
    predictions : np.ndarray, shape ``(N, horizon, target_dim)``
        Model output in transformed space.
    target_names : list of str
        Target column names.
    transforms : Compose or None
        Fitted transform pipeline.
    y_true : np.ndarray or None, shape ``(N, target_dim)``
        If provided, also inverse-transform y_true (for metrics).
        If None, only predictions are inverse-transformed (inference).

    Returns
    -------
    np.ndarray
        Predictions in original scale (``y_true`` is modified in-place
        when provided).
    """
    if transforms is None or not hasattr(transforms, "inverse"):
        return predictions

    # Never return a mix of scaled and unscaled targets after a failure.
    predictions = predictions.astype(np.result_type(predictions.dtype, np.float32), copy=True)
    for i, tn in enumerate(target_names):
        for h in range(predictions.shape[1]):
            column = pd.DataFrame({tn: predictions[:, h, i]})
            predictions[:, h, i] = transforms.inverse(column)[tn].to_numpy()
        if y_true is not None:
            column = pd.DataFrame({tn: y_true[:, i]})
            y_true[:, i] = transforms.inverse(column)[tn].to_numpy()

    return predictions


def _compute_metrics(y_true, y_pred, target_names) -> pd.DataFrame:
    # Arrays have already been checked against the prediction index.
    rows = []
    for i, tgt in enumerate(target_names):
        yp = y_pred[:, 0, i]
        yt = y_true[:, i]
        error = yp - yt
        mae = float(np.mean(np.abs(error)))
        rmse = float(np.sqrt(np.mean(error**2)))
        nonzero = yt != 0
        mape = (
            float(np.mean(np.abs(error[nonzero] / yt[nonzero]))) * 100
            if nonzero.sum() > 0
            else np.nan
        )
        ss_res = np.sum(error**2)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else np.nan
        corr = (
            float(np.corrcoef(yt, yp)[0, 1])
            if len(yt) >= 2 and np.std(yt) > 0 and np.std(yp) > 0
            else np.nan
        )

        rows.append(
            {
                "target": tgt,
                "MAE": mae,
                "RMSE": rmse,
                "MAPE": mape,
                "R2": r2,
                "PearsonR": corr,
                "n": len(yt),
            }
        )
    return pd.DataFrame(rows)


__all__ = ["EpiAITrainer", "TrainResult"]
