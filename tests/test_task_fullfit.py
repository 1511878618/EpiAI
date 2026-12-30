"""ForecastTask / ModelVault — 全生命周期：评估建档 → 全量训练 → 在线预测。

新对象模型（v0.8）：
    vault = task.compare([...])        # phase="eval"：评估档案，运行区空
    vault.evaluate_risk(...)           # 档案离线预警评估（AUC 等）
    vault.fit_full([...])              # 原地升级：phase="full"，运行区=全量权重
    vault.predict() / feed() / save()  # 在线运行；server 端 load vault
DeploymentRuntime 仅为兼容壳。
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from EpiAI import ForecastTask
from EpiAI.dataset import TimeSplit
from EpiAI.inference import DeploymentRuntime, ModelVault


def _make_data(n=96, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2015-01-01", periods=n, freq="MS")
    trend = np.linspace(20, 60, n)
    season = 10 * np.sin(2 * np.pi * np.arange(n) / 12)
    noise = rng.normal(0, 2, n)
    cases = np.clip(trend + season + noise, 1, None)
    return pd.DataFrame({"time": t, "cases": cases})


@pytest.fixture(scope="module")
def task():
    return ForecastTask(
        data=_make_data(),
        target="cases",
        time_col="time",
        freq="MS",
        horizon=3,
        lookback=6,
        split=TimeSplit(train_ratio=0.7, val_ratio=0.15),
    )


@pytest.fixture(scope="module")
def eval_vault(task):
    return task.compare(["sf_naive", "linearreg"])


# ── compare 建档 / phase ─────────────────────────────────────


def test_compare_creates_archive_only(task):
    """compare 后 phase=eval：只有档案（metrics/test_predictions/config/data），
    运行区 models 默认为空（评估权重不留）。"""
    vault = task.compare(["sf_naive", "linearreg"])
    assert vault.phase == "eval"
    assert vault.models == {}  # 运行区空
    assert "sf_naive" in vault.metrics.index  # 评估档案在
    assert vault.test_predictions.keys() >= {"sf_naive", "linearreg"}
    assert vault.config["freq"] == "MS"
    assert len(vault.data_table) == len(task.data)  # 全量数据已接管
    # best()/summary() 读档案选型仍可用
    assert vault.best("PearsonR") in {"sf_naive", "linearreg"}


def test_eval_phase_predict_rejected(eval_vault):
    """评估态不允许 predict —— 必须先 fit_full。"""
    with pytest.raises(ValueError, match="fit_full"):
        eval_vault.predict(horizon=3)


# ── fit_full 原地升级 ───────────────────────────────────────


def test_fit_full_upgrade_then_predict(eval_vault, tmp_path):
    """fit_full 后 phase=full、运行区=全量权重，可直接 predict 且无 NaN。"""
    best = eval_vault.best("PearsonR")
    eval_vault.fit_full([best], cache_dir=str(tmp_path / "cache"))
    assert eval_vault.phase == "full"
    assert list(eval_vault.models) == [best]
    assert len(eval_vault.fit_history) >= 1
    # 评估档案保留
    assert eval_vault.test_predictions

    report = eval_vault.predict(horizon=3)
    assert len(report) == 3
    assert best in report.columns
    assert report[best].notna().all()

    # TS 模型 _last_ds 对齐 data_table 末尾 → gap=0
    if eval_vault.models[best].paradigm == "ts":
        model = eval_vault.models[best].model
        last_time = pd.to_datetime(eval_vault.data_table["time"].iloc[-1])
        assert pd.Timestamp(model._last_ds) == last_time


def test_task_fit_full_independent_returns_full_vault(task, tmp_path):
    """不先 compare，直接 task.fit_full() 也能产出上线 vault。"""
    vault = task.fit_full(["sf_naive"], cache_dir=str(tmp_path / "cache"))
    assert vault.phase == "full"
    assert list(vault.models) == ["sf_naive"]
    assert vault.predict(horizon=2)[["sf_naive"]].notna().all().all()


# ── 档案离线预警评估（AUC 等）───────────────────────────────


def test_evaluate_risk_on_archive(eval_vault):
    """evaluate_risk 直接消费 compare 档案，输出逐模型 AUC 指标。"""
    r = eval_vault.evaluate_risk(method="quantile", level=0.90)
    assert {"model", "auc", "hit_rate", "fa_rate", "f1"}.issubset(r.columns)
    assert len(r) >= 1
    # AUC 列存在且数值在合理范围（缺省为 NaN 也接受）
    assert r["auc"].between(0, 1).all() or r["auc"].isna().all()


# ── feed / save / load ──────────────────────────────────────


def test_feed_then_predict(eval_vault):
    eval_vault.fit_full(["linearreg"])
    n0 = len(eval_vault.data_table)
    last = eval_vault.data_table["time"].iloc[-1]
    new_row = pd.DataFrame({"time": [last + pd.DateOffset(months=1)], "cases": [500.0]})
    eval_vault.feed(new_row)
    assert len(eval_vault.data_table) == n0 + 1
    rep = eval_vault.predict(horizon=2)
    assert len(rep) == 2


def test_save_load_roundtrip(eval_vault, tmp_path):
    """server 端 load vault 后即可 predict/feed（自包含）。"""
    eval_vault.fit_full(["linearreg"])
    eval_vault.attach_risk("quantile@0.90")
    p = eval_vault.save(str(tmp_path / "vault"))
    v2 = ModelVault.load(p)
    assert v2.phase == "full"
    assert list(v2.models) == ["linearreg"]
    assert len(v2.data_table) == len(eval_vault.data_table)
    rep = v2.predict(horizon=3)
    assert "linearreg_quantile_0_90" in rep.columns
    assert rep["linearreg"].notna().all()


def test_legacy_runtime_dir_loadable(tmp_path):
    """旧 DeploymentRuntime 目录（runtime_meta.json + vault/）仍可加载。"""
    data = _make_data(n=60)
    task = ForecastTask(
        data=data,
        target="cases",
        time_col="time",
        freq="MS",
        horizon=3,
        lookback=6,
        split=TimeSplit(train_ratio=0.7, val_ratio=0.15),
    )
    vault = task.fit_full(["sf_naive"])

    old_dir = tmp_path / "old_runtime"
    old_dir.mkdir()
    # 模拟旧 runtime 布局
    vault.save(str(old_dir / "vault"))
    data.to_csv(old_dir / "data_table.csv", index=False)
    (old_dir / "runtime_meta.json").write_text(
        json.dumps(
            {
                "time_col": "time",
                "time_unit": "MS",
                "strict": True,
                "history_end_time": str(pd.Timestamp(data["time"].iloc[-1])),
            }
        )
    )
    loaded = DeploymentRuntime.load(str(old_dir))
    assert loaded.phase == "legacy"
    assert "sf_naive" in loaded.models
    rep = loaded.predict(horizon=2)
    assert len(rep) == 2


# ── 缓存隔离 ────────────────────────────────────────────────


def test_fit_full_cache_independent_from_compare(eval_vault, tmp_path):
    """fit_full 缓存 (name.full.pkl) 与 compare 缓存 (name.pkl) 互不干扰。"""
    cache_dir = tmp_path / "cache"
    task = ForecastTask(
        data=_make_data(),
        target="cases",
        time_col="time",
        freq="MS",
        horizon=3,
        lookback=6,
        split=TimeSplit(train_ratio=0.7, val_ratio=0.15),
    )
    task.compare(["sf_naive"], cache_dir=str(cache_dir))
    task.fit_full(["sf_naive"], cache_dir=str(cache_dir))
    files = sorted(p.name for p in cache_dir.glob("*.pkl"))
    assert "sf_naive.full.pkl" in files
    assert "sf_naive.pkl" in files
