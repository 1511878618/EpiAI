"""Public panel workflow with an actual, small sklearn random forest."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from EpiAI import BacktestResult, ForecastTask

DATES = pd.date_range("2020-01-01", periods=36, freq="MS")
CITIES = ("001", "NA")
TARGETS = ["cases", "visits"]
INPUTS = [*TARGETS, "temp"]
KEY = ["entity", "as_of", "target_time", "step", "target"]
RF = {"n_estimators": 5, "random_state": 17, "n_jobs": 1}
PARAMS = {"RF": {"rf_params": RF}}


def _write_dataset(root, *, conflicting=False, report=True):
    """Return the original complete calendar for independent value checks."""
    frames, rows = [], []
    for j, name in enumerate(CITIES):
        t = np.arange(len(DATES))
        cases = 1000 * j + (t * 7) % 13 + t // 4
        frames.append(
            pd.DataFrame(
                {
                    "city_id": name,
                    "month": DATES,
                    "cases": cases,
                    "visits": 500 + 2 * cases,
                    "temp": 12 + t % 9,
                }
            )
        )
        train, test = (23, 29) if conflicting and j else (20, 26)
        rows.append(
            {
                "city_id": name,
                "start": DATES[0],
                "end": DATES[-1],
                "months": len(t),
                "train_months": train,
                "val_months": test - train,
                "test_months": len(t) - test,
                "val_start": DATES[train],
                "test_start": DATES[test],
                "status": "PASS",
            }
        )
    original = pd.concat(frames, ignore_index=True)
    file = root / "panel.csv"
    original.sample(frac=1, random_state=19).to_csv(file, index=False)
    if report:
        pd.DataFrame(rows).to_csv(root / "quality_report.csv", index=False)
    pd.DataFrame({"column": original.columns}).to_csv(root / "feature_dictionary.csv", index=False)
    card = {
        "file": file.name,
        "rows": len(original),
        "columns": len(original.columns),
        "entities": 2,
        "time_col": "month",
        "entity_col": "city_id",
        "targets": TARGETS,
        "input_columns": INPUTS,
        "freq": "MS",
        "window": {"lookback": 4, "horizon": 3},
        "split": {"train": 0.6, "val": 0.2},
        "provenance": {"panel_sha256": sha256(file.read_bytes()).hexdigest()},
    }
    (root / "dataset_card.json").write_text(json.dumps(card), encoding="utf-8")
    return original


@pytest.fixture
def task(tmp_path):
    _write_dataset(tmp_path)
    return ForecastTask.from_dataset(tmp_path)


def test_dataset_selection_and_integrity(tmp_path):
    _write_dataset(tmp_path, report=False)
    single = ForecastTask.from_dataset(tmp_path, entities=["001"], features=["cases"])
    assert single.entities == ["001"]
    assert single.target == TARGETS and single.features == ["cases"]
    assert single.series("001").month.tolist() == list(DATES)
    assert single.build_bundle().test_df.month.min() == DATES[28]
    with pytest.raises(ValueError, match="entities"):
        ForecastTask.from_dataset(tmp_path, entities=["nonexistent"])
    with pytest.raises(ValueError, match="input columns"):
        ForecastTask.from_dataset(tmp_path, features=["month"])
    with (tmp_path / "panel.csv").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        ForecastTask.from_dataset(tmp_path)


@pytest.mark.parametrize("coverage,origins,leads", [("complete", 8, 3), ("first_step", 10, 1)])
def test_calendar_coverage_and_seasonal_baseline(tmp_path, coverage, origins, leads):
    data = _write_dataset(tmp_path).set_index(["city_id", "month"])
    task = ForecastTask.from_dataset(tmp_path)
    cal = task.calendar(coverage=coverage, season=12)
    assert set(cal.entity) == set(CITIES)
    assert len(cal) == len(CITIES) * origins * leads * len(TARGETS)
    assert not cal.duplicated(KEY).any()
    assert cal.groupby("entity").as_of.nunique().eq(origins).all()
    assert cal.target_time.min() == DATES[26] and cal.target_time.max() == DATES[-1]
    for row in cal.itertuples():
        assert row.target_time == row.as_of + pd.offsets.MonthBegin(row.step)
        previous = row.target_time - pd.offsets.MonthBegin(12)
        assert previous <= row.as_of
        assert row.actual == data.at[(row.entity, row.target_time), row.target]
        assert row.baseline == data.at[(row.entity, previous), row.target]


def test_invalid_season_does_not_look_ahead(task):
    with pytest.raises(ValueError, match="season"):
        task.calendar(season=2)
    with pytest.raises(ValueError, match="history"):
        task.calendar(season=27)
    with pytest.raises(ValueError, match="coverage"):
        task.calendar(coverage="unknown")


def _reference_forecasts(task, mode):
    # A separate sklearn fit uses only observations before month 20.
    # Construct the lags directly rather than relying on the EpiAI windows.
    raw = {city: task.series(city) for city in CITIES}
    output = {}
    for city in CITIES:
        train_cities = CITIES if mode == "pooled" else [city]
        x, y = [], []
        for owner in train_cities:
            inputs = raw[owner][INPUTS].to_numpy(dtype="float32")
            targets = raw[owner][TARGETS].to_numpy(dtype="float32")
            for t in range(4, 20 - 3 + 1):
                x.append(inputs[t - 4 : t].ravel())
                y.append(targets[t : t + 3].ravel())
        forest = RandomForestRegressor(**RF).fit(x, y)
        inputs = raw[city][INPUTS].to_numpy(dtype="float32")
        for t in range(26, 36):
            pred = forest.predict([inputs[t - 4 : t].ravel()]).reshape(3, 2)
            for lead, vector in enumerate(pred, 1):
                for target, value in zip(TARGETS, vector, strict=True):
                    output[city, DATES[t - 1], lead, target] = value
    return output


@pytest.mark.parametrize("mode", ["pooled", "local"])
def test_rf_predictions_match_independently_constructed_windows(task, mode):
    ref = _reference_forecasts(task, mode)
    for coverage in ("complete", "first_step"):
        result = task.backtest(
            "RF", mode=mode, coverage=coverage, season=12, model_params=PARAMS, keep_models=True
        )
        assert isinstance(result, BacktestResult)
        assert len(result.predictors) == (1 if mode == "pooled" else 2)
        assert result.metadata["coverage"] == coverage
        actual = result.predictions
        cal = task.calendar(coverage=coverage, season=12)
        pd.testing.assert_frame_equal(actual[cal.columns], cal)
        assert set(actual["mode"]) == {mode} and set(actual.family) == {"ML"}
        expected = [ref[r.entity, r.as_of, r.step, r.target] for r in actual.itertuples()]
        np.testing.assert_allclose(actual.prediction, expected, rtol=1e-6)
        score = result.scores(by=["city_id", "target", "step"])
        assert score.n.sum() == len(actual)
        for row in score.itertuples():
            d = actual[
                (actual.entity == row.city_id)
                & (actual.target == row.target)
                & (actual.step == row.step)
            ]
            e = d.actual - d.prediction
            assert row.mae == pytest.approx(e.abs().mean())
            assert row.rmse == pytest.approx(np.sqrt((e**2).mean()))
            assert row.baseline_mae == pytest.approx((d.actual - d.baseline).abs().mean())
            assert row.gain == pytest.approx(row.baseline_mae - row.mae)


def test_incompatible_dates_block_pooled_training_but_allow_local(tmp_path):
    _write_dataset(tmp_path, conflicting=True)
    task = ForecastTask.from_dataset(tmp_path)
    with pytest.raises(ValueError, match="Overlapping"):
        task.backtest(["RF"], mode="pooled", model_params=PARAMS)
    result = task.backtest(["RF"], mode="local", model_params=PARAMS)
    assert result.predictions.groupby("entity").as_of.nunique().to_dict() == {"001": 8, "NA": 5}
    assert "baseline" not in result.predictions


def test_combining_modes_grouped_inputs_and_export_round_trip(task, tmp_path):
    settings = {
        "groups": {"001": TARGETS, "NA": INPUTS},
        "season": 12,
        "model_params": PARAMS,
        "standardize": True,
        "keep_models": True,
    }
    pooled = task.backtest("RF", **settings)
    local = task.backtest("RF", mode="local", **settings)
    combined = BacktestResult.combine([pooled, local])
    assert combined.metadata["schemes"] == len(combined.timing) == 4
    assert len(combined.predictors) == 6
    rows = combined.predictions
    assert len(rows) == 4 * 96
    # The two targets use different units, including after inverse scaling.
    assert (rows[rows.target == "visits"].prediction >= 499.99).all()
    assert (rows[(rows.target == "cases") & (rows.entity == "001")].prediction < 50).all()
    directory = combined.export(tmp_path / "result")
    loaded = BacktestResult.load(directory, signature=combined.metadata["signature"])
    assert not loaded.predictors and not loaded.histories
    assert set(loaded.predictions.entity) == set(CITIES)
    assert set(loaded.predictions.group) == {"001", "NA"}
    pd.testing.assert_frame_equal(loaded.predictions, rows, check_dtype=False, check_exact=True)
    pd.testing.assert_frame_equal(loaded.scores(), combined.scores(), check_dtype=False)
    with pytest.raises(ValueError, match="signature"):
        BacktestResult.load(directory, signature="wrong")
    for name in ("predictions.csv", "scores.csv", "timing.csv"):
        path = directory / name
        saved = path.read_bytes()
        path.write_bytes(saved + b"changed")
        with pytest.raises(ValueError, match="Checksum"):
            BacktestResult.load(directory)
        path.write_bytes(saved)


def test_result_rejects_mismatched_calendars_and_damaged_rows(task):
    run = task.backtest("RF", model_params=PARAMS, season=12)
    first = task.backtest("RF", model_params=PARAMS, season=12, coverage="first_step")
    with pytest.raises(ValueError, match="coverage"):
        BacktestResult.combine([run, first])
    with pytest.raises(ValueError, match="duplicate"):
        BacktestResult.combine([run, run])
    with pytest.raises(ValueError, match="match"):
        BacktestResult(run.predictions.iloc[1:], run.metadata)
    with pytest.raises(ValueError, match="Non-finite"):
        BacktestResult(run.predictions.assign(prediction=np.inf), run.metadata)
    with pytest.raises(ValueError, match="dates"):
        BacktestResult(run.predictions.assign(as_of=run.predictions.target_time), run.metadata)
    altered = run.predictions.assign(group="different", actual=run.predictions.actual + 1)
    with pytest.raises(ValueError, match="observations"):
        BacktestResult.combine([run, BacktestResult(altered, run.metadata)])


def test_load_compares_a_single_scheme_to_the_source(task, tmp_path):
    run = task.backtest("RF", model_params=PARAMS, season=12)
    run.export(tmp_path)
    BacktestResult.load(tmp_path, task=task)
    run.predictions.loc[0, "actual"] += 1
    run.export(tmp_path)
    with pytest.raises(ValueError, match="observations"):
        BacktestResult.load(tmp_path, task=task)
