"""
Prophet forecaster wrapper.

Wraps Facebook Prophet (``prophet`` package) as an EpiAI TS-paradigm model.

Requires::

    pip install prophet

Or in conda::

    conda install -c conda-forge prophet
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from EpiAI._compat import legacy_keywords
from EpiAI.models.base import TSMixin
from EpiAI.models.registry import register

try:
    from prophet import Prophet
except ImportError:
    Prophet = None  # type: ignore[assignment]


@register("Prophet")
class ProphetForecaster(TSMixin):
    # ── Capability declarations ──────────────────────────────────
    target_dim_supported = 1
    exogenous_supported = True

    """Facebook Prophet forecaster.

    Prophet is a decomposable time series model with trend,
    seasonality, and holiday effects.

    Parameters
    ----------
    growth : str, default="linear"
        Trend type: ``"linear"``, ``"logistic"``, or ``"flat"``.
    seasonality_mode : str, default="additive"
        ``"additive"`` or ``"multiplicative"``.
    yearly_seasonality : bool or int, default=True
        Yearly seasonality. ``True`` = auto, ``int`` = Fourier order.
    weekly_seasonality : bool or int, default=False
        Weekly seasonality (usually False for monthly data).
    daily_seasonality : bool or int, default=False
        Daily seasonality.
    changepoint_prior_scale : float, default=0.05
        Flexibility of the trend.
    seasonality_prior_scale : float, default=10.0
        Strength of the seasonality.
    clip_negative : bool, default=True
        Clip negative predictions to zero.
    prophet_kwargs : dict, optional
        Additional kwargs passed to ``prophet.Prophet()``.
    """

    def __init__(
        self,
        growth: str = "linear",
        seasonality_mode: str = "additive",
        yearly_seasonality: bool | int = True,
        weekly_seasonality: bool | int = False,
        daily_seasonality: bool | int = False,
        season_length: int | None = None,
        changepoint_prior_scale: float = 0.05,
        seasonality_prior_scale: float = 10.0,
        clip_negative: bool = True,
        **prophet_kwargs,
    ) -> None:
        if Prophet is None:
            raise ImportError("Prophet is required. Install with: pip install prophet")

        self.growth = growth
        self.seasonality_mode = seasonality_mode
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.clip_negative = clip_negative
        self.prophet_kwargs = prophet_kwargs

        self._model: Prophet | None = None
        self._last_ds: pd.Timestamp | None = None
        self._history: pd.DataFrame | None = None
        self.n_features_ = 0

    @staticmethod
    @legacy_keywords(X="features")
    def _covariates(features, n_rows, name, expected=None):
        """Preserve column order, ignoring any external DataFrame row index."""
        if features is None:
            if expected:
                raise ValueError(f"{name} must be provided for a model fitted with X_train.")
            return pd.DataFrame(index=range(n_rows))
        values = np.asarray(features, dtype=float)
        if values.ndim != 2 or values.shape[0] != n_rows or not values.shape[1]:
            raise ValueError(f"{name} must have shape ({n_rows}, n_features), got {values.shape}")
        if expected is not None and values.shape[1] != expected:
            raise ValueError(f"{name} feature mismatch: expected {expected}, got {values.shape[1]}")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values.")
        # Internal names avoid collisions with Prophet's reserved columns (ds, y, trend...).
        names = [f"epiai_x{i}" for i in range(values.shape[1])]
        return pd.DataFrame(values, columns=names)

    @legacy_keywords(X_train="x_train")
    def fit_sequence(self, y_train, x_train=None, dates=None, **kwargs):
        """Fit Prophet on training sequence.

        Parameters
        ----------
        y_train : array-like, shape (n,)
            Training target values.
        X_train : array-like, shape (n, n_features), optional
            Numeric regressors. At prediction time supply the corresponding
            values in the same column order for every requested date.
        dates : array-like, optional
            Real date stamps corresponding to y_train. If None,
            synthetic dates are generated.
        """
        y_train = np.asarray(y_train, dtype=float)
        y_train = np.nan_to_num(y_train, nan=0.0, posinf=0.0, neginf=0.0)
        if y_train.ndim == 2 and y_train.shape[1] == 1:
            y_train = y_train[:, 0]
        if y_train.ndim != 1:
            raise ValueError("Prophet supports one target, of shape (n,) or (n, 1).")

        n = len(y_train)
        regressors = self._covariates(x_train, n, "X_train")
        if dates is not None and len(dates) != n:
            raise ValueError("Training dates must match the length of y_train.")
        if n > 0 and np.nanmax(y_train) == np.nanmin(y_train):
            y_train = y_train + np.random.default_rng(42).normal(0, 1e-6, n)

        # Use real dates when available
        if dates is not None:
            ds = pd.DatetimeIndex(pd.to_datetime(dates))
        else:
            from pandas.tseries.offsets import MonthBegin

            today_norm = pd.Timestamp.today().normalize()
            last_ms = today_norm + MonthBegin(-1)
            _dates = [last_ms + MonthBegin(-i) for i in range(n)]
            ds = pd.DatetimeIndex(reversed(_dates))

        df = pd.concat([pd.DataFrame({"ds": ds, "y": y_train}), regressors], axis=1)

        model = Prophet(
            growth=self.growth,
            seasonality_mode=self.seasonality_mode,
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            **self.prophet_kwargs,
        )
        for column in regressors:
            model.add_regressor(column)
        model.fit(df)
        self._model = model
        self.n_features_ = regressors.shape[1]
        # Prophet standardizes regressors internally. Keep original units for updates.
        self._history = df
        self._last_ds = ds[-1]
        return self

    @legacy_keywords(X="features")
    def _make_future(self, n_periods: int, features=None, *, dates=None, name="X_future"):
        """Align each regressor row with the exact requested timestamp."""
        if self._model is None or self._last_ds is None:
            raise RuntimeError("Model not fitted yet.")
        if n_periods <= 0:
            raise ValueError("n_periods must be positive.")
        regressors = self._covariates(features, n_periods, name, getattr(self, "n_features_", 0))
        if dates is None:
            future = self._model.make_future_dataframe(
                periods=n_periods,
                freq="MS",
                include_history=False,
            )
        else:
            ds = pd.DatetimeIndex(pd.to_datetime(dates))
            if len(ds) != n_periods or not ds.is_monotonic_increasing or not ds.is_unique:
                raise ValueError("Expected one increasing, unique date per prediction.")
            future = pd.DataFrame({"ds": ds})
        return pd.concat([future.reset_index(drop=True), regressors], axis=1)

    @legacy_keywords(X_test="x_test")
    def predict_sequence(self, y_test, x_test=None, update_state=True, dates=None, **kwargs):
        """Predict on test sequence.

        Parameters
        ----------
        y_test : array-like, shape (n_test,)
            Test values (used for length).
        X_test : array-like, shape (n_test, n_features), optional
            Required if regressors were supplied during fitting.
        update_state : bool, optional
            If True, append test values and refit (online update).
        dates : array-like, optional
            Explicit test dates, which may follow a validation gap.

        Returns
        -------
        np.ndarray, shape (n_test,)
        """
        future = self._make_future(len(y_test), x_test, dates=dates, name="X_test")
        pred = self._model.predict(future)["yhat"].to_numpy()
        if self.clip_negative:
            pred = np.clip(pred, 0, None)

        if update_state:
            history = getattr(self, "_history", None)
            if history is None:  # Univariate models saved before regressor support.
                history = self._model.history[["ds", "y"]]
            observed = future.assign(y=np.asarray(y_test, dtype=float).reshape(-1))
            combined = pd.concat([history, observed], ignore_index=True)
            features = combined.drop(columns=["ds", "y"])
            self.fit_sequence(
                combined["y"], None if features.empty else features, dates=combined["ds"]
            )

        return pred

    @legacy_keywords(X_future="x_future")
    def forecast(self, n_periods: int, x_future=None, **kwargs):
        """Forecast future values.

        Parameters
        ----------
        n_periods : int
            Number of steps to forecast.
        X_future : array-like, shape (n_periods, n_features), optional
            Known future values of the fitted regressors, in training order.

        Returns
        -------
        np.ndarray, shape (n_periods, 1, 1)
        """
        future = self._make_future(n_periods, x_future)
        fcst = self._model.predict(future)
        pred = fcst["yhat"].values
        if self.clip_negative:
            pred = np.clip(pred, 0, None)
        return pred.reshape(-1, 1, 1)

    def __repr__(self) -> str:
        return f"ProphetForecaster(growth={self.growth}, " f"seasonality={self.seasonality_mode})"
