"""Regression coverage for the optional ARIMAX and Prophet backends."""

import numpy as np
import pandas as pd
import pytest

from EpiAI.models import get


@pytest.fixture(params=["arima", "prophet"])
def model(request):
    if request.param == "arima":
        pytest.importorskip("pmdarima")
        return get("arima")(
            seasonal=False,
            m=1,
            horizon=3,
            clip_negative=False,
            auto_arima_kwargs={"start_p": 0, "start_q": 0, "max_p": 0, "max_q": 0, "d": 0},
        )
    pytest.importorskip("prophet")
    return get("prophet")(
        growth="flat",
        yearly_seasonality=False,
        uncertainty_samples=0,
        clip_negative=False,
    )


@pytest.fixture
def data():
    rng = np.random.default_rng(83)
    features = rng.normal(size=(63, 2))
    y = 12 + 3 * features[:, 0] - 2 * features[:, 1] + rng.normal(0, 0.04, len(features))
    dates = pd.date_range("2010-01-01", periods=len(y), freq="MS")
    return y, features, dates


def test_future_covariates_change_point_forecast_and_match_holdout(model, data):
    y, features, dates = data
    model.fit_sequence(y[:-3], X_train=features[:-3], dates=dates[:-3])
    baseline = model.forecast(3, X_future=features[-3:]).reshape(-1)
    assert baseline.shape == (3,) and np.isfinite(baseline).all()
    for delta, expected in [([1, 0], 3), ([0, 1], -2)]:
        changed = model.forecast(3, X_future=features[-3:] + delta).reshape(-1)
        np.testing.assert_allclose(changed - baseline, expected, atol=0.15)
    backtest = model.predict_sequence(
        y[-3:], X_test=features[-3:], dates=dates[-3:], update_state=False, return_df=False
    )
    np.testing.assert_allclose(backtest, baseline, atol=1e-6)
    np.testing.assert_allclose(model.forecast(3, features[-3:]).reshape(-1), baseline, atol=1e-6)
    model.predict_sequence(y[-3:], features[-3:], dates=dates[-3:], update_state=True)
    if model.paradigm() == "ts" and hasattr(model, "y_history_"):
        assert len(model.y_history_) == len(y) == len(model.X_history_)
    else:
        assert len(model._model.history) == len(y)
        assert model._last_ds == dates[-1]
    assert np.isfinite(model.forecast(3, features[-3:])).all()


def test_reject_malformed_or_missing_covariates(model, data):
    y, features, dates = data
    for bad in (features[:59], np.empty((60, 0)), features[:60] * np.nan, features[:60] * np.inf):
        with pytest.raises(ValueError):
            model.fit_sequence(y[:60], bad, dates=dates[:60])
    model.fit_sequence(y[:60], features[:60], dates=dates[:60])
    for bad in (None, features[:2], features[:3, :1], features[:3] * np.nan, features[:3] * np.inf):
        with pytest.raises(ValueError):
            model.forecast(3, X_future=bad)
        with pytest.raises(ValueError):
            model.predict_sequence(y[-3:], X_test=bad, update_state=False)


def test_univariate_fit_does_not_accept_new_features(model, data):
    y, features, dates = data
    model.fit_sequence(y[:60], dates=dates[:60])
    assert np.isfinite(model.forecast(3)).all()
    with pytest.raises(ValueError):
        model.forecast(3, X_future=features[-3:])
    with pytest.raises(ValueError):
        model.predict_sequence(y[-3:], X_test=features[-3:], update_state=False)


def test_prophet_preserves_covariate_alignment_across_date_gap(data):
    pytest.importorskip("prophet")
    y, features, dates = data
    model = get("prophet")(growth="flat", yearly_seasonality=False, uncertainty_samples=0)
    model.fit_sequence(y[:48], features[:48], dates=dates[:48])
    result = model.predict_sequence(
        y[-3:], features[-3:], dates=pd.Series(dates[-3:], index=[60, 61, 62]), update_state=True
    )
    np.testing.assert_allclose(result, y[-3:], atol=0.2)
    assert len(model._model.history) == 51 and model._last_ds == dates[-1]
