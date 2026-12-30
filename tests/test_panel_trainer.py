"""Regression checks for panel history, scoring and deployed forecasts."""

import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from EpiAI import ForecastTask
from EpiAI.dataset import (
    DataFrameLoader,
    EntityTimeSplit,
    ForecastPipeline,
    SlidingWindow,
    StandardScaler,
    TimeSplit,
)
from EpiAI.inference import InferencePipeline, ModelVault
from EpiAI.trainer import EpiAITrainer


class Trend:
    """An exact forecaster on the synthetic data. A city switch is unmistakable."""

    def __init__(self, ahead=0):
        self.ahead = ahead
        self.calls = 0

    def paradigm(self):
        return "sklearn"

    def fit(self, x, y, **kwargs):
        self.horizon = y.shape[1]
        assert (np.diff(x, axis=1) == 1).all()
        assert (y[:, :1] == x[:, -1:] + self.ahead + 1).all()
        return self

    def predict(self, x):
        self.calls += 1
        assert (np.diff(x, axis=1) == 1).all()
        lead = np.arange(1, self.horizon + 1)[None, :, None]
        return x[:, -1:] + lead + self.ahead


class SingleTS:
    def paradigm(self):
        return "ts"

    def fit_sequence(self, y, x, **kwargs):
        assert y.ndim == 1
        self.last = y[-1]

    def predict_sequence(self, y, x, **kwargs):
        return self.last + np.arange(1, len(y) + 1)


DATES = pd.date_range("2015-01-01", periods=93, freq="MS")


def panel(cities=("001", "002", "NA")):
    data = pd.concat(
        [
            pd.DataFrame({"city": city, "month": DATES, "y": np.arange(len(DATES)) + 1000 * i})
            for i, city in enumerate(cities, 1)
        ],
        ignore_index=True,
    )
    return data.sample(frac=1, random_state=7).reset_index(drop=True)


def build(frame, *, split=None, ahead=0, stride=1):
    entity = "city" if "city" in frame else None
    return ForecastPipeline(
        loader=DataFrameLoader("month", ["y"], ["y"], entity, freq="MS"),
        split=split or TimeSplit(train_end=DATES[55], val_end=DATES[74]),
        window=SlidingWindow(12, 3, ahead=ahead, stride=stride),
    ).run(frame)


def test_first_step_scores_every_test_month_and_full_windows_match_by_key():
    bundle = build(panel())
    assert (len(bundle.train_x), len(bundle.val_x), len(bundle.test_x)) == (123, 51, 51)
    model = Trend()
    result = EpiAITrainer(model).fit(bundle)
    assert model.calls == 1
    assert result.predictions.shape == (57, 3, 1)
    assert result.metrics.loc[0, "n"] == 57
    assert result.metrics.loc[0, "MAE"] == 0
    idx = result.prediction_index
    assert idx["entity"].tolist() == bundle.test_df["city"].tolist()
    assert idx["first_target_time"].tolist() == bundle.test_df["month"].tolist()
    assert (idx["as_of"] + pd.offsets.MonthBegin() == idx["first_target_time"]).all()
    np.testing.assert_array_equal(result.actuals[:, 0], bundle.test_df["y"])
    keys = ["entity", "first_target_time"]
    positions = pd.MultiIndex.from_frame(idx[keys]).get_indexer(
        pd.MultiIndex.from_frame(bundle.test_index[keys])
    )
    assert len(positions) == 51 and (positions >= 0).all()
    np.testing.assert_array_equal(result.predictions[positions], bundle.test_y)


def test_unequal_boundaries_gap_and_stride():
    data = panel()
    split = EntityTimeSplit(
        {
            "001": (DATES[55], DATES[74]),
            "002": (DATES[60], DATES[82]),
            "NA": (DATES[68], DATES[-1]),
        }
    )
    bundle = build(data, split=split, ahead=2, stride=2)
    result = EpiAITrainer(Trend(ahead=2)).fit(bundle)
    assert result.metrics.loc[0, "MAE"] == 0
    idx = result.prediction_index
    assert idx.groupby("entity").size().to_dict() == {"001": 10, "002": 6, "NA": 1}
    assert (idx["as_of"] + pd.offsets.MonthBegin(3) == idx["first_target_time"]).all()


def test_one_observation_and_no_complete_test_window():
    data = panel(("A",)).drop(columns="city")
    bundle = build(data, split=TimeSplit(train_end=DATES[-2], val_end=DATES[-1]))
    for model in (Trend(), SingleTS()):
        result = EpiAITrainer(model).fit(bundle)
        assert result.predictions.shape[0] == 1
        assert result.metrics.loc[0, "MAE"] == 0
        assert result.prediction_index.loc[0, "first_target_time"] == DATES[-1]
        assert result.actuals[0, 0] == 1092


def test_ts_does_not_merge_regions_even_for_full_fit():
    trainer = EpiAITrainer(SingleTS())
    with pytest.raises(ValueError, match="single entity"):
        trainer.fit(build(panel()))
    with pytest.raises(ValueError, match="single entity"):
        trainer.fit_full(build(panel(), split=TimeSplit(train_ratio=1.0)))


def test_wrong_number_of_predictions_is_an_error():
    class Truncated(Trend):
        def predict(self, x):
            return super().predict(x)[:-1]

    with pytest.raises(ValueError, match="Expected predictions"):
        EpiAITrainer(Truncated()).fit(build(panel()))


def test_pipeline_per_entity_prediction_after_save(tmp_path):
    data = panel()
    bundle = build(data)
    result = EpiAITrainer(Trend()).fit(bundle)
    inferer = InferencePipeline.from_train_result_with_bundle(result, bundle)
    inferer = InferencePipeline.load(inferer.save(tmp_path / "model.zip"))
    with pytest.raises(ValueError, match="predict_by_entity"):
        inferer.predict(data)
    with pytest.raises(ValueError, match="city"):
        inferer.predict(data[["y"]])
    grouped = inferer.predict_by_entity(data)
    for i, city in enumerate(("001", "002", "NA"), 1):
        assert grouped[city].shape == (82, 3, 1)
        np.testing.assert_array_equal(grouped[city][-1, :, 0], i * 1000 + np.arange(93, 96))


def test_vault_reloads_boundaries_and_forecasts_from_local_end(tmp_path, monkeypatch):
    data = panel()
    data = data.loc[(data.city != "001") | (data.month < DATES[-2])]
    split = EntityTimeSplit(dict.fromkeys(data.city.unique(), (DATES[55], DATES[74])))
    task = ForecastTask(data, "y", time_col="month", entity_col="city", freq="MS", split=split)
    bundle = build(data, split=TimeSplit(train_ratio=1.0))
    result = EpiAITrainer(Trend()).fit_full(bundle)
    vault = ModelVault.from_results({"trend": result}, bundle)
    vault.set_task_archive(task, data)
    vault.phase = "full"
    vault.test_predictions["trend"] = data.iloc[:10].copy()

    # Exercise CSV-only environments, including codes with leading zeros and "NA".
    def no_parquet(*args, **kwargs):
        raise ImportError

    monkeypatch.setattr(pd.DataFrame, "to_parquet", no_parquet)
    loaded = ModelVault.load(vault.save(tmp_path / "vault"))
    assert loaded.config["split"] == vault.config["split"]
    assert loaded.config["split"]["type"] == "EntityTimeSplit"
    assert loaded.config["entity_col"] == "city"
    assert set(loaded.data_table.city) == {"001", "002", "NA"}
    assert loaded.test_predictions["trend"].city.tolist() == data.iloc[:10].city.tolist()
    with pytest.raises(ValueError, match="entity="):
        loaded.predict()
    with pytest.raises(ValueError, match="unknown"):
        loaded.predict(entity="unknown")
    for city, next_value, next_date in (
        ("001", 1091, DATES[-2]),
        ("002", 2093, DATES[-1] + pd.offsets.MonthBegin()),
    ):
        forecast = loaded.predict(horizon=2, entity=city)
        assert forecast.city.tolist() == [city, city]
        assert forecast.trend.tolist() == [next_value, next_value + 1]
        assert forecast.month.iloc[0] == next_date
    with pytest.raises(ValueError, match="feed"):
        loaded.feed(data)
    with pytest.raises(ValueError, match="evaluate_risk"):
        loaded.evaluate_risk()


def test_inference_reads_legacy_zip_without_entity_metadata(tmp_path):
    data = panel(("A",)).drop(columns="city")
    bundle = build(data)
    result = EpiAITrainer(Trend()).fit(bundle)
    inferer = InferencePipeline.from_train_result_with_bundle(result, bundle)
    with (
        ZipFile(inferer.save(tmp_path / "new.zip")) as src,
        ZipFile(tmp_path / "legacy.zip", "w") as dst,
    ):
        config = json.loads(src.read("config.json"))
        config.pop("entity_col")
        config.pop("time_col")
        dst.writestr("config.json", json.dumps(config))
        for member in ("model.pkl", "transforms.pkl"):
            dst.writestr(member, src.read(member))
    loaded = InferencePipeline.load(tmp_path / "legacy.zip")
    assert loaded.entity_col is None
    history = data.sort_values("month").tail(12)[["y"]]
    np.testing.assert_array_equal(loaded.predict(history)[0, :, 0], [1093, 1094, 1095])


@pytest.mark.parametrize("entity_col, n", [(None, 19), ("city", 57)])
def test_compare_rf_and_refit_from_archive(tmp_path, entity_col, n):
    """Exercise the registered model and public API with core dependencies only."""
    if entity_col:
        data = panel()
        split = EntityTimeSplit(dict.fromkeys(data.city.unique(), (DATES[55], DATES[74])))
    else:
        data = panel(("001",)).drop(columns="city")
        split = TimeSplit(train_end=DATES[55], val_end=DATES[74])
    task = ForecastTask(
        data,
        "y",
        time_col="month",
        entity_col=entity_col,
        freq="MS",
        split=split,
        transforms=[StandardScaler()],
    )
    vault = task.compare(["RF"], keep_eval_weights=True, skip_on_error=False)
    keys = ["month", "city"] if entity_col else ["month"]
    scores = vault.test_predictions["RF"].merge(data, on=keys, validate="one_to_one")
    assert len(scores) == vault.metrics.loc["RF", "n"] == n
    np.testing.assert_allclose(scores.y_true, scores.y, atol=1e-3)
    np.testing.assert_allclose(
        (scores.y_true - scores.y_pred).abs().mean(),
        vault.metrics.loc["RF", "MAE"],
        rtol=1e-5,
    )

    loaded = ModelVault.load(vault.save(tmp_path / "rf"))
    loaded.fit_full(["RF"], skip_on_error=False, verbose=False)
    future = loaded.predict(horizon=3, entity="001" if entity_col else None)
    assert len(future) == 3 and np.isfinite(future.RF).all()
    assert future.month.iloc[0] == DATES[-1] + pd.offsets.MonthBegin()
    if entity_col:
        assert future.city.tolist() == ["001"] * 3
