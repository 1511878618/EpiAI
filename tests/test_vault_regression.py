"""Integration checks for task archives, model selection and online prediction."""

import numpy as np
import pandas as pd
import pytest

from EpiAI import ForecastTask
from EpiAI.dataset import Compose, StandardScaler, TimeSplit
from EpiAI.inference import ModelVault


def make_task(multiple=True, transforms=None):
    t = np.arange(96)
    data = pd.DataFrame(
        {
            "time": pd.date_range("2015-01-01", periods=len(t), freq="MS"),
            "a": 5 + np.sin(t / 3),
            "b": 100 + t * 0.2 + np.cos(t / 5),
        }
    )
    return ForecastTask(
        data=data,
        target=["a", "b"] if multiple else "a",
        split=TimeSplit(train_ratio=0.6, val_ratio=0.2),
        freq="MS",
        horizon=3,
        lookback=6,
        transforms=transforms,
    )


@pytest.mark.parametrize(
    "metric,expected",
    [
        ("MAE", "a"),
        ("RMSE", "b"),
        ("MAPE", "a"),
        ("R2", "b"),
        ("PearsonR", "a"),
    ],
)
def test_best_metric_direction(metric, expected):
    metrics = pd.DataFrame(
        {
            "MAE": [1, 2],
            "RMSE": [4, 3],
            "MAPE": [1, 9],
            "R2": [-0.4, 0.3],
            "PearsonR": [0.8, 0.7],
        },
        index=["a", "b"],
    )
    assert ModelVault({}, metrics, None).best(metric) == expected


def test_best_requires_observed_scores():
    with pytest.raises(ValueError, match="MAE"):
        ModelVault({}, pd.DataFrame({"MAE": [np.nan]}), None).best("MAE")


@pytest.mark.parametrize(
    "method,attr", [("compare", "compare_failures"), ("fit_full", "fit_failures")]
)
def test_skip_on_error(method, attr):
    run = getattr(make_task(False), method)
    with pytest.raises(KeyError, match="no_such_model"):
        run(["no_such_model", "linearreg"], skip_on_error=False)
    vault = run(["no_such_model", "linearreg"])
    assert list(vault.metrics.index) == ["linearreg"]
    assert getattr(vault, attr)[0]["model"] == "no_such_model"
    empty = run(["no_such_model"])
    assert empty.metrics.empty and getattr(empty, attr)


def test_multiple_targets_with_transforms_and_cache(tmp_path):
    task = make_task(transforms=Compose([StandardScaler()]))
    cache = tmp_path / "cache"
    vault = task.compare(["linearreg"], cache_dir=cache, skip_on_error=False)
    table = vault.test_predictions["linearreg"]
    assert list(table) == ["time", "target", "y_true", "y_pred"]
    assert table.target.tolist() == ["a", "b"] * (len(table) // 2)
    expected = task.data.set_index("time")
    for target, group in table.groupby("target"):
        np.testing.assert_allclose(
            group.y_true,
            expected.loc[group.time, target],
            rtol=1e-5,
        )
        mae = (group.y_true - group.y_pred).abs().mean()
        assert vault.metrics_by_target.loc[("linearreg", target), "MAE"] == pytest.approx(mae)
    assert vault.metrics.loc["linearreg", "MAE"] == pytest.approx(
        vault.metrics_by_target.MAE.mean()
    )
    cached = task.compare(["linearreg"], cache_dir=cache, skip_on_error=False)
    pd.testing.assert_frame_equal(table, cached.test_predictions["linearreg"])
    assert vault.best("MAE", target="b") == "linearreg"
    vault.fit_full(["linearreg"], skip_on_error=False)
    report = vault.predict(3)
    assert list(report) == ["time", "target", "linearreg"]
    assert report.target.tolist() == ["a", "b"] * 3
    raw = vault.get("linearreg").predict(task.data.iloc[-6:])
    np.testing.assert_allclose(report.linearreg, raw.reshape(-1), rtol=1e-5)
    vault.save(tmp_path / "vault")
    restored = ModelVault.load(tmp_path / "vault")
    pd.testing.assert_frame_equal(vault.metrics_by_target, restored.metrics_by_target)
    pd.testing.assert_frame_equal(report, restored.predict(3))
    assert restored.best("RMSE", target="a") == "linearreg"


def test_single_target_layout_and_dataframe_input(tmp_path, monkeypatch):
    task = make_task(False)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    vault = task.compare(["linearreg"], skip_on_error=False)
    assert list(vault.test_predictions["linearreg"]) == ["time", "y_true", "y_pred"]
    vault.fit_full(["linearreg"])
    assert list(vault.predict(3)) == ["time", "linearreg"]
    assert not list(tmp_path.iterdir())


def test_vault_known_future_columns_and_gap():
    pytest.importorskip("statsforecast")
    task = make_task(False)
    task.features = ["a", "b"]
    vault = task.fit_full(["sf_arima"], skip_on_error=False)
    x = pd.DataFrame({"b": [120.0, 121.0, 122.0]})
    with pytest.raises(ValueError, match="X_future"):
        vault.predict(3)
    with pytest.raises(ValueError, match="b"):
        vault.predict(3, X_future=x.rename(columns={"b": "unknown"}))
    direct = vault.get("sf_arima").forecast(3, X_future=x).ravel()
    np.testing.assert_allclose(vault.predict(3, X_future=x).sf_arima, direct, rtol=1e-5)
    vault.feed(pd.DataFrame({"time": [pd.Timestamp("2023-01-01")], "a": [6.0], "b": [120.0]}))
    np.testing.assert_allclose(
        vault.predict(2, X_future=x.iloc[1:]).sf_arima, direct[1:], rtol=1e-5
    )


def test_explicit_failure_while_refitting_keeps_original_vault():
    vault = make_task(False).fit_full(["linearreg"], skip_on_error=False)
    before = vault.predict(2)
    with pytest.raises(KeyError, match="no_such_model"):
        vault.fit_full(["no_such_model"], skip_on_error=False)
    pd.testing.assert_frame_equal(before, vault.predict(2))


def test_avoid_mixing_targets_when_scoring_risk():
    vault = make_task().compare(["linearreg"], skip_on_error=False)
    with pytest.raises(ValueError, match="single target"):
        vault.evaluate_risk()
    full = make_task().fit_full(["linearreg"], eval_vault=vault, skip_on_error=False)
    pd.testing.assert_frame_equal(vault.metrics_by_target, full.metrics_by_target)
    with pytest.raises(ValueError, match="single target"):
        full.attach_risk("quantile")


def test_tsfm_training_guidance():
    with pytest.raises(ValueError, match="inference-only"):
        make_task(False).compare(["chronos_21m"], skip_on_error=False)
