"""evaluate_risk 校准式预警评估（Youden cutoff）与 risk_cutoffs 生命周期。

新语义（v0.9）：
- 事件标签（业务侧）= 风险策略作用于测试段 y_true（基准统计取训练段）；
- 模型侧校准 = 在测试段 y_pred 上扫阈值，取 Youden 最优点为该模型专属 cutoff；
- 只有 evaluate_risk(persist=True) 才写入 vault.risk_cutoffs；
  feed() / predict() / 模型重训均不改变已固化的 cutoff；
- predict() 对已校准策略输出 0/1（pred > 模型专属 cutoff），未校准模型显式 NaN。
"""

import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from EpiAI import ForecastTask
from EpiAI.dataset import TimeSplit
from EpiAI.inference import ModelVault

COLS = [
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


def _archive_vault() -> ModelVault:
    """手工构造 compare 档案：threshold@50 → 事件 = y_true > 50。

    y_true = [10, 20, 80, 90, 30, 40] → events [0,0,1,1,0,0]（2 事件）。
    - calib_perfect: y_pred 完全可分 → Youden 最优 cutoff=35（asc 扫描首个最优）
    - calib_weak:    同样可分但尺度不同 → cutoff=30（两模型阈值必须不同）
    - calib_constant: 常数预测 50 → youden=0（仍可给 cutoff，但 sens=0）
    - calib_noevent:  测试段无事件 → cutoff=NaN（不固化）
    """
    vault = ModelVault({}, pd.DataFrame(), None)
    vault.config = {
        "time_col": "time",
        "targets": ["cases"],
        "freq": "MS",
        "split": {"train_end": "2015-01-01", "val_end": None},
    }
    vault.data_table = pd.DataFrame(
        {
            "time": pd.date_range("2014-01-01", periods=12, freq="MS"),
            "cases": np.arange(1, 13, dtype=float),
        }
    )
    vault._sync_time_state()
    times = pd.date_range("2015-01-01", periods=6, freq="MS")
    y_true = [10, 20, 80, 90, 30, 40]
    vault.test_predictions = {
        "calib_perfect": pd.DataFrame(
            {"time": times, "y_true": y_true, "y_pred": [15, 25, 60, 95, 20, 35]}
        ),
        "calib_weak": pd.DataFrame(
            {"time": times, "y_true": y_true, "y_pred": [10, 15, 55, 100, 12, 30]}
        ),
        "calib_constant": pd.DataFrame({"time": times, "y_true": y_true, "y_pred": [50] * 6}),
        "calib_noevent": pd.DataFrame(
            {"time": times, "y_true": [1, 2, 3, 4, 5, 6], "y_pred": [2, 3, 4, 5, 6, 7]}
        ),
    }
    return vault


def _make_data(n=96, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2015-01-01", periods=n, freq="MS")
    trend = np.linspace(20, 60, n)
    season = 10 * np.sin(2 * np.pi * np.arange(n) / 12)
    noise = rng.normal(0, 2, n)
    cases = np.clip(trend + season + noise, 1, None)
    return pd.DataFrame({"time": t, "cases": cases})


def _sanitize(spec: str) -> str:
    return spec.replace("@", "_").replace(".", "_")


# ── 校准正确性 ──────────────────────────────────────────────


def test_evaluate_risk_youden_cutoff_per_model():
    """每模型按 Youden 校准出不同的专属 cutoff；指标在最优工作点上。"""
    v = _archive_vault()
    r = v.evaluate_risk(risk="threshold@50")

    assert set(COLS).issubset(r.columns)
    assert list(r["strategy"].unique()) == ["threshold_50"]

    p = r[r["model"] == "calib_perfect"].iloc[0]
    assert p["cutoff"] == pytest.approx(35)
    assert p["youden"] == pytest.approx(1.0)  # sens=1 spec=1
    assert p["sens"] == pytest.approx(1.0)
    assert p["spec"] == pytest.approx(1.0)
    assert p["auc"] == pytest.approx(1.0)
    assert p["hit_rate"] == pytest.approx(1.0)
    assert p["fa_rate"] == pytest.approx(0.0)
    assert p["precision"] == pytest.approx(1.0)
    assert p["recall"] == pytest.approx(1.0)
    assert p["f1"] == pytest.approx(1.0)
    assert p["n_events"] == 2 and p["n_alerts"] == 2
    assert (p["tp"], p["fp"], p["fn"], p["tn"]) == (2, 0, 0, 4)

    w = r[r["model"] == "calib_weak"].iloc[0]
    assert w["cutoff"] == pytest.approx(30)  # 与 perfect 不同 → 逐模型校准
    assert w["youden"] == pytest.approx(1.0)

    # 默认 persist=False：不写 risk_cutoffs
    assert v.risk_cutoffs == {}


def test_evaluate_risk_constant_and_noevent_models():
    """常数预测可校准但 youden=0；测试段无事件 → cutoff=NaN 且不固化。"""
    v = _archive_vault()
    r = v.evaluate_risk(risk="threshold@50", persist=True)

    c = r[r["model"] == "calib_constant"].iloc[0]
    assert c["cutoff"] == pytest.approx(50)
    assert c["youden"] == pytest.approx(0.0)
    assert c["sens"] == pytest.approx(0.0)  # 常数 50 > 50 恒假 → 从不报警
    assert c["spec"] == pytest.approx(1.0)

    ne = r[r["model"] == "calib_noevent"].iloc[0]
    assert np.isnan(ne["cutoff"]) and np.isnan(ne["youden"])
    assert ne["n_events"] == 0

    # 固化表：无事件模型不写入
    assert set(v.risk_cutoffs["threshold_50"]) == {"calib_perfect", "calib_weak", "calib_constant"}
    rec = v.risk_cutoffs["threshold_50"]["calib_perfect"]
    for key in (
        "cutoff",
        "youden",
        "sens",
        "spec",
        "auc",
        "event_method",
        "event_level",
        "event_threshold",
        "estimated_at",
    ):
        assert key in rec
    assert rec["event_method"] == "threshold"
    assert rec["event_level"] == pytest.approx(50)
    assert rec["event_threshold"] == pytest.approx(50)


def test_evaluate_risk_multistrategy_and_legacy_kwargs():
    """risk 支持多策略；method/level 旧签名等价于单个策略。"""
    v = _archive_vault()
    r = v.evaluate_risk(risk=["threshold@50", "threshold@80"])
    assert list(r["strategy"].unique()) == ["threshold_50", "threshold_80"]

    r2 = _archive_vault().evaluate_risk(method="threshold", level=50)
    assert list(r2["strategy"].unique()) == ["threshold_50"]
    np.testing.assert_allclose(
        np.asarray(r2["cutoff"]),
        np.asarray(r[r["strategy"] == "threshold_50"]["cutoff"]),
        equal_nan=True,
    )


def test_evaluate_risk_bad_spec_raises():
    v = _archive_vault()
    with pytest.raises(ValueError, match="@level"):
        v.evaluate_risk(risk="quantile")
    with pytest.raises(ValueError, match="不支持的风险方法"):
        v.evaluate_risk(risk="foo@1.0")


# ── 冻结语义 / 生命周期 ────────────────────────────────────


def test_cutoff_frozen_until_explicit_persist():
    """feed / 非 persist 评估都不改动已固化 cutoff；显式 persist 才更新。"""
    v = _archive_vault()
    v.evaluate_risk(risk="threshold@50", persist=True)
    snap = copy.deepcopy(v.risk_cutoffs)

    # 非 persist 评估 → 不变
    v.evaluate_risk(risk="threshold@50")
    assert v.risk_cutoffs == snap

    # feed 追加数据 → 不变
    v.feed(pd.DataFrame({"time": [pd.Timestamp("2015-01-01")], "cases": [99.0]}))
    assert len(v.data_table) == 13
    assert v.risk_cutoffs == snap

    # 另一个策略 persist → 新增策略表，原表不动
    v.evaluate_risk(risk="threshold@80", persist=True)
    assert v.risk_cutoffs["threshold_50"] == snap["threshold_50"]
    assert "threshold_80" in v.risk_cutoffs

    # 显式重估同策略 → cutoff 以最新 persist 为准
    v.test_predictions["calib_perfect"] = pd.DataFrame(
        {
            "time": pd.date_range("2015-01-01", periods=6, freq="MS"),
            "y_true": [10, 20, 80, 90, 30, 40],
            "y_pred": [15, 25, 60, 95, 20, 55],  # 高分点 35 → 55
        }
    )
    v.evaluate_risk(risk="threshold@50", persist=True)
    assert v.risk_cutoffs["threshold_50"]["calib_perfect"]["cutoff"] == pytest.approx(55)


def test_risk_cutoffs_save_load_roundtrip(tmp_path):
    """save/load 往返后 risk_cutoffs 完整保留（server 端直接用）。"""
    v = _archive_vault()
    v.evaluate_risk(risk=["threshold@50", "threshold@80"], persist=True)
    p = v.save(str(tmp_path / "vault"))
    assert (tmp_path / "vault" / "risk_cutoffs.json").exists()

    v2 = ModelVault.load(p)
    assert v2.risk_cutoffs == v.risk_cutoffs
    rec = v2.risk_cutoffs["threshold_80"]["calib_perfect"]
    assert np.isfinite(rec["cutoff"])


# ── 端到端：compare → 校准固化 → fit_full → predict 0/1 ─────


def test_compare_persist_fitfull_predict_binary(tmp_path):
    """真实链路：cutoff 固化后 predict 输出 0/1 报警列（pred > 模型专属 cutoff）。"""
    data = _make_data()
    task = ForecastTask(
        data=data,
        target="cases",
        time_col="time",
        freq="MS",
        horizon=3,
        lookback=6,
        split=TimeSplit(train_ratio=0.7, val_ratio=0.15),
    )
    vault = task.compare(["sf_naive", "linearreg"])

    # 用测试段真实值选一个不会退化的 threshold 级别
    yt = vault.test_predictions["linearreg"]["y_true"].values.astype(float)
    level = float(np.nanquantile(yt, 0.55))
    spec = f"threshold@{level:g}"
    sname = _sanitize(spec)
    vault.evaluate_risk(risk=spec, persist=True)
    assert "linearreg" in vault.risk_cutoffs[sname]

    # fit_full 升级（运行区=全量权重）后 predict 带校准列
    vault.fit_full(["linearreg", "sf_naive"], cache_dir=str(tmp_path / "cache"))
    rep = vault.predict(horizon=3)
    col = f"linearreg_{sname}"
    assert col in rep.columns

    # 列值 == pred > cutoff（逐行核对，未校准模型才允许 NaN）
    cutoff = vault.risk_cutoffs[sname]["linearreg"]["cutoff"]
    rep_col = np.asarray(rep[col], dtype=float)
    assert np.all(np.isin(rep_col, [0.0, 1.0]))
    pred_arr = np.asarray(rep["linearreg"], dtype=float)
    np.testing.assert_allclose(rep_col, (pred_arr > cutoff).astype(float))

    # 移除某个模型的校准记录 → 该模型列显式 NaN（不静默套用统计阈值）
    del vault.risk_cutoffs[sname]["sf_naive"]
    rep2 = vault.predict(horizon=3)
    assert np.all(np.isnan(np.asarray(rep2[f"sf_naive_{sname}"], dtype=float)))

    # feed 不改变 cutoff：追加一行后预测列判定规则不变
    last = data["time"].iloc[-1]
    vault.feed(pd.DataFrame({"time": [last + pd.DateOffset(months=1)], "cases": [500.0]}))
    assert vault.risk_cutoffs[sname]["linearreg"]["cutoff"] == cutoff


def test_legacy_scorer_fallback_when_no_cutoff():
    """无校准档案时，attach_risk 的旧统计阈值判定原样保留（向后兼容）。"""
    data = _make_data(n=72)
    task = ForecastTask(
        data=data,
        target="cases",
        time_col="time",
        freq="MS",
        horizon=3,
        lookback=6,
        split=TimeSplit(train_ratio=0.7, val_ratio=0.15),
    )
    vault = task.compare(["linearreg"])
    vault.fit_full(["linearreg"])
    vault.attach_risk("quantile@0.90")
    rep = vault.predict(horizon=3)
    col = "linearreg_quantile_0_90"
    assert col in rep.columns
    assert np.all(np.isin(np.asarray(rep[col]), [0, 1]))  # 旧判定：int 0/1
    assert vault.risk_cutoffs == {}  # 未校准 → 无 cutoff 表
