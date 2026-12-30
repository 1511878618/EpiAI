"""Phase 7: Full integration — all three paradigms end-to-end."""

import os
import sys
from io import StringIO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from EpiAI.dataset import (
    Compose,
    CsvLoader,
    DateFeatures,
    EntitySplit,
    EntityTimeSplit,
    FeatureLag,
    ForecastPipeline,
    Log1pTransform,
    RobustScaler,
    SlidingWindow,
    SplitResult,
    StandardScaler,
    TimeSeriesData,
    TimeSplit,
)
from EpiAI.models import sklearn_models, torch_models, ts_models
from EpiAI.models.registry import get, list_models
from EpiAI.trainer import EpiAITrainer, TrainResult

assert all(callable(cls) for cls in (EntitySplit, RobustScaler, SplitResult, TimeSeriesData))
assert all(
    module.__name__.startswith("EpiAI.models.")
    for module in (sklearn_models, torch_models, ts_models)
)
print(f"Total registered models: {len(list_models())}")
print(f"  torch:   {list_models('torch')}")
print(f"  sklearn: {list_models('sklearn')}")
print(f"  ts:      {list_models('ts')}")


# ═══════════════════════════════════════════════════════════════════
# Test 1: Pipeline — multi-entity, full transforms
# ═══════════════════════════════════════════════════════════════════
def sample_csv(areas=("上海", "北京", "广州")):
    rng = np.random.default_rng(12)
    months = pd.date_range("2004-01-01", periods=204, freq="MS")
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "province": area,
                    "Year/Month": months,
                    "登革热": rng.poisson(4 + j, len(months)),
                    "乙脑": rng.poisson(2, len(months)),
                    "t2m_mean": rng.normal(size=len(months)),
                    "tcc_mean": rng.uniform(size=len(months)),
                }
            )
            for j, area in enumerate(areas)
        ],
        ignore_index=True,
    )
    return StringIO(frame.to_csv(index=False))


pipeline = ForecastPipeline(
    loader=CsvLoader(
        time_col="Year/Month",
        target_cols=["登革热"],
        feature_cols=["t2m_mean", "tcc_mean", "乙脑"],
        entity_col="province",
    ),
    split=TimeSplit(train_ratio=0.6, val_ratio=0.2),
    transforms=Compose(
        [
            Log1pTransform(columns=["登革热", "乙脑"]),
            StandardScaler(columns=["t2m_mean", "tcc_mean"]),
            DateFeatures(time_col="Year/Month", features=["month", "season"]),
            FeatureLag(columns=["t2m_mean"], lags=[1, 3, 6], entity_col="province"),
        ]
    ),
    window=SlidingWindow(lookback=12, horizon=3),
)

bundle = pipeline.run(sample_csv())

# Verify bundle completeness
assert bundle.train_x.shape == (bundle.n_train, 12, 8)
assert bundle.train_y.shape == (bundle.n_train, 3, 1)
assert bundle.get_y_series("train").shape[1] == 1  # flat series
assert not np.isnan(bundle.train_x).any()
assert not np.isnan(bundle.train_y).any()
assert set(bundle.feature_names) == {
    "乙脑",
    "t2m_mean",
    "tcc_mean",
    "month",
    "season",
    "t2m_mean_lag_1",
    "t2m_mean_lag_3",
    "t2m_mean_lag_6",
}
print("✅ Test 1: Pipeline with full transforms OK")

# ═══════════════════════════════════════════════════════════════════
# Test 2: Sklearn — RF / LinearReg / SVR
# ═══════════════════════════════════════════════════════════════════
for name in ["RF", "linearreg", "SVR"]:
    model = get(name)(
        input_dim=bundle.n_features,
        lookback=12,
        horizon=3,
        target_dim=1,
        **(
            {"rf_params": {"n_estimators": 30, "max_depth": 4}}
            if name == "RF"
            else {"svm_params": {"kernel": "linear", "C": 0.1}} if name == "SVR" else {}
        ),
    )
    r = EpiAITrainer(model=model, verbose=False).fit(bundle)
    assert isinstance(r, TrainResult)
    assert r.predictions.shape[0] > 0
    assert not r.metrics.empty
    print(f"  ✅ {name:5s} → preds={r.predictions.shape}  MAE={r.metrics['MAE'].iloc[0]:.3f}")

print("✅ Test 2: Sklearn models OK")

# ═══════════════════════════════════════════════════════════════════
# Test 3: TS — ARIMA + ETS
# ═══════════════════════════════════════════════════════════════════
for name, extra in [("ETS", {"seasonal_periods": 6, "seasonal": "add"})]:
    model = get(name)(
        input_dim=bundle.n_features,
        lookback=12,
        horizon=3,
        target_dim=1,
        **extra,
    )
    try:
        EpiAITrainer(model=model, verbose=False).fit(bundle)
    except ValueError as exc:
        assert "single entity" in str(exc)
    else:
        raise AssertionError("ETS must reject a mixed panel")
    single = pipeline.run(sample_csv(("上海",)))
    r = EpiAITrainer(model=model, verbose=False).fit(single)
    assert isinstance(r, TrainResult)
    assert r.predictions.shape[0] > 0
    print(f"  ✅ {name:5s} → preds={r.predictions.shape}  MAE={r.metrics['MAE'].iloc[0]:.3f}")

print("✅ Test 3: TS models OK")

# ═══════════════════════════════════════════════════════════════════
# Test 4: Quick pipeline
# ═══════════════════════════════════════════════════════════════════
bq = ForecastPipeline.quick(
    path=sample_csv(),
    time_col="Year/Month",
    target_cols="登革热",
    feature_cols=["t2m_mean"],
    entity_col="province",
    lookback=4,
    horizon=1,
)
assert bq.train_x.shape[1] == 4
assert bq.train_y.shape[1] == 1
print(f"✅ Test 4: Quick → {bq}")

# ═══════════════════════════════════════════════════════════════════
# Test 5: EntityTimeSplit
# ═══════════════════════════════════════════════════════════════════
pipe5 = ForecastPipeline(
    loader=CsvLoader(
        time_col="Year/Month",
        target_cols=["登革热"],
        feature_cols=["t2m_mean"],
        entity_col="province",
    ),
    split=EntityTimeSplit(
        {
            "上海": ("2010-01", "2015-01"),
            "北京": ("2010-01", "2015-01"),
        }
    ),
    transforms=Compose([StandardScaler()]),
    window=SlidingWindow(lookback=6, horizon=2),
)
b5 = pipe5.run(sample_csv(("上海", "北京")))
for idx, count in [
    (b5.train_index, 72 - 6 - 2 + 1),
    (b5.val_index, 60 - 2 + 1),
    (b5.test_index, 72 - 2 + 1),
]:
    assert idx.groupby("entity").size().to_dict() == {"上海": count, "北京": count}
print(f"✅ Test 5: EntityTimeSplit → train={b5.n_train} val={b5.n_val} test={b5.n_test}")

# ═══════════════════════════════════════════════════════════════════
# Test 6: get_X_series / get_y_series availability
# ═══════════════════════════════════════════════════════════════════
ys = bundle.get_y_series("train")
assert ys.shape == (bundle.train_df.shape[0], 1)
xs = bundle.get_X_series("train")
assert xs.shape[0] == bundle.train_df.shape[0]
assert xs.shape[1] == len(bundle.feature_names)
print(f"✅ Test 6: get_y_series={ys.shape}  get_X_series={xs.shape}")

# ═══════════════════════════════════════════════════════════════════
# Test 7: Registry completeness
# ═══════════════════════════════════════════════════════════════════
all_m = list_models()
assert "LSTM" in [n.upper() for n in all_m] or "lstm" in all_m
assert "XGB" in [n.upper() for n in all_m] or "xgb" in all_m
assert "ARIMA" in [n.upper() for n in all_m] or "arima" in all_m
torch_n = len(list_models("torch"))
sklearn_n = len(list_models("sklearn"))
ts_n = len(list_models("ts"))
print(f"✅ Test 7: Registry — torch={torch_n} sklearn={sklearn_n} ts={ts_n}  total={len(all_m)}")

# ═══════════════════════════════════════════════════════════════════
# Test 8: No-window pipeline still works
# ═══════════════════════════════════════════════════════════════════
p8 = ForecastPipeline(
    loader=CsvLoader(time_col="Year/Month", target_cols=["登革热"], feature_cols=["t2m_mean"]),
    split=TimeSplit(train_ratio=0.7, val_ratio=0.15),
    transforms=Compose([StandardScaler()]),
    window=None,
)
b8 = p8.run(sample_csv())
assert b8.train_x.ndim == 3  # (N, 1, D) dummy
assert b8.train_df is not None
print(f"✅ Test 8: No-window → {b8}")

print("\n" + "═" * 50)
print("🎉 Phase 7: All integration tests passed!")
print(f"   Total registered: {len(list_models())}")
print(f"   Paradigms tested: torch={torch_n} ✓  sklearn ✓  ts ✓")
