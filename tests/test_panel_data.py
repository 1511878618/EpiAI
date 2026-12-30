"""Regression tests for keyed panels and chronological evaluation windows."""

from io import BytesIO, StringIO

import numpy as np
import pandas as pd
import pytest

from EpiAI.dataset import (
    CrossValidationSplit,
    CsvLoader,
    CustomIndexSplit,
    DataFrameLoader,
    EntitySplit,
    EntityTimeSplit,
    FeatureLag,
    ForecastPipeline,
    Log1pTransform,
    ParquetLoader,
    SelectColumns,
    SlidingWindow,
    StandardScaler,
    TimeSplit,
    load_data,
    validate_panel,
)


def panel(n=93, ids=("001", "NA", "021")):
    # Encoded offsets make cross-entity contamination visible in raw values.
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "region": code,
                    "month": pd.date_range("2013-04-01", periods=n, freq="MS"),
                    "cases": 100 * i + np.arange(n),
                    "other": 500 + np.arange(n),
                    "temp": 10 + np.arange(n),
                    "extra": -10,
                }
            )
            for i, code in enumerate(ids)
        ],
        ignore_index=True,
    ).sample(frac=1, random_state=17)


SCHEMA = {
    "time_col": "month",
    "entity_col": "region",
    "target_cols": "cases",
    "feature_cols": ["cases"],
}


def test_ratio_split_and_complete_vs_first_step_coverage():
    df = panel()
    original = df.copy()
    b = ForecastPipeline.quick(
        df,
        **SCHEMA,
        train_ratio=0.6,
        val_ratio=0.2,
        lookback=12,
        horizon=3,
        normalize=False,
        freq="MS",
    )
    pd.testing.assert_frame_equal(df, original)
    assert (b.n_train, b.n_val, b.n_test) == (123, 51, 51)
    assert b.freq == "MS"
    assert b.train_df.month.max() < b.val_df.month.min()
    assert b.val_df.month.max() < b.test_df.month.min()
    for split, expected in [("val", 55), ("test", 74)]:
        x, y, index = b.evaluation_windows("full", split)
        assert len(x) == len(y) == len(index) == 51
        assert index.groupby("entity").size().eq(17).all()
        for j, code in enumerate(["001", "NA", "021"]):
            pos = index.index[index.entity.eq(code)][0]
            first = 100 * j + expected
            np.testing.assert_array_equal(x[pos, :, 0], np.arange(first - 12, first))
            np.testing.assert_array_equal(y[pos, :, 0], np.arange(first, first + 3))
            assert index.at[pos, "as_of"] < index.at[pos, "first_target_time"]
            assert len(index.at[pos, "target_times"]) == 3

        x1, y1, i1 = b.evaluation_windows("first_step", split)
        flat = getattr(b, f"{split}_df")
        assert y1.shape == (57, 1, 1)
        np.testing.assert_array_equal(y1[:, 0, 0], flat.cases)
        np.testing.assert_array_equal(x1[:, -1, 0], flat.cases - 1)
        assert list(i1.entity) == list(flat.region)
        assert list(i1.first_target_time) == list(flat.month)


def test_ahead_stride_multiple_targets_and_no_validation():
    df = panel(20, ids=(101, 106))
    b = ForecastPipeline.quick(
        df,
        "month",
        ["cases", "other"],
        ["temp", "cases"],
        entity_col="region",
        lookback=3,
        horizon=2,
        ahead=2,
        stride=3,
        train_ratio=0.6,
        val_ratio=0,
        normalize=False,
    )
    assert (b.n_train, b.n_val, b.n_test) == (4, 0, 6)
    assert b.val_x.shape == (0, 3, 2)
    assert b.feature_names == ["temp", "cases"]
    assert b.test_index.entity.tolist() == [101] * 3 + [106] * 3
    np.testing.assert_array_equal(b.test_y[:, 0, 0], [12, 15, 18, 112, 115, 118])
    np.testing.assert_array_equal(b.test_x[0], [[17, 7], [18, 8], [19, 9]])
    np.testing.assert_array_equal(b.test_y[0], [[12, 512], [13, 513]])
    first = b.test_index.iloc[0]
    assert first.as_of == pd.Timestamp("2014-01-01")
    assert first.first_target_time == pd.Timestamp("2014-04-01")
    assert first.target_times[1] == pd.Timestamp("2014-05-01")


def test_short_splits_and_unbalanced_history_are_local():
    df = panel(12, ids=("old", "new", "late"))
    df = df[(df.region == "old") | df.cases.between(108, 111) | (df.cases >= 210)]
    b = ForecastPipeline(
        DataFrameLoader(**SCHEMA),
        TimeSplit(train_end="2013-11-01", val_end="2013-12-01"),
        window=SlidingWindow(lookback=3, horizon=2),
    ).run(df)
    assert b.val_x.shape == (0, 3, 1)
    assert b.val_y.shape == (0, 2, 1)
    assert b.evaluation_windows("first_step", "val")[1].ravel().tolist() == [7]
    assert b.test_index.entity.tolist() == ["old"] * 3
    np.testing.assert_array_equal(b.test_x[0, :, 0], [5, 6, 7])
    x, y, idx = b.evaluation_windows("first_step")
    assert set(y.ravel()) == {8, 9, 10, 11, 111}
    pos = idx.index[idx.entity.eq("new")][0]
    np.testing.assert_array_equal(x[pos, :, 0], [108, 109, 110])
    assert "late" not in set(idx.entity)


def test_per_entity_boundaries_and_held_out_entities():
    df = panel(14, ids=("a", "b"))
    b = ForecastPipeline(
        CsvLoader(**SCHEMA),
        EntityTimeSplit(
            {
                "a": ("2013-11-01", "2014-01-01"),
                "b": ("2013-12-01", "2014-02-01"),
            }
        ),
        window=SlidingWindow(4, 2),
    ).run(df)
    assert b.val_y[:, 0, 0].tolist() == [7, 108]
    assert b.test_y[:, 0, 0].tolist() == [9, 10, 11, 12, 110, 111, 112]
    other = ForecastPipeline(
        CsvLoader(**SCHEMA),
        EntitySplit(["a"], [], ["b"]),
        window=SlidingWindow(4, 2),
    ).run(df)
    assert other.n_test == 9
    np.testing.assert_array_equal(other.test_x[0, :, 0], [100, 101, 102, 103])
    assert other.test_y[0, 0, 0] == 104


def test_fold_boundaries_and_full_fit():
    data = load_data(panel(13), **SCHEMA)
    folds = list(CrossValidationSplit(n_splits=3, val_horizon=2).folds(data))
    assert [fold.n_train for fold in folds] == [21, 27, 33]
    for fold in folds:
        assert fold.n_val == 6
        assert data.df.iloc[fold.train_idx].month.max() < data.df.iloc[fold.val_idx].month.min()
    b = ForecastPipeline.quick(data.df, **SCHEMA, train_ratio=1, lookback=3, horizon=2)
    assert b.n_train == 27
    assert b.n_val == b.n_test == 0
    assert b.test_x is None
    assert b.evaluation_windows("first_step")[0].shape == (0, 3, 1)
    with pytest.raises(ValueError, match="repeated"):
        CustomIndexSplit([0, 1], [], [1, 2]).split(data)


def test_scalers_and_lags_are_trained_in_sequence_and_preserve_numeric_keys():
    df = panel(20, ids=(1, 2))
    scaler = StandardScaler()
    b = ForecastPipeline(
        CsvLoader(**SCHEMA),
        TimeSplit(train_ratio=0.6, val_ratio=0.2),
        transforms=[Log1pTransform(), FeatureLag(["cases"], [1]), scaler],
        window=SlidingWindow(3, 2),
    ).run(df)
    assert set(b.val_df.region) == {1, 2}
    assert "region" not in scaler.mean_.index
    assert b.feature_names == ["cases", "cases_lag_1"]
    assert b.n_val == b.n_test == 6
    expected = np.log1p(np.r_[1:12, 101:112]).mean()
    assert scaler.mean_.cases == pytest.approx(expected)
    inv = scaler.inverse(b.val_df)
    truth = b.data.df.loc[b.val_df.index, "cases"]
    np.testing.assert_allclose(np.expm1(inv.cases), truth)
    np.testing.assert_allclose(np.expm1(inv.cases_lag_1), np.expm1(inv.cases) - 1)
    np.testing.assert_allclose(
        b.get_y_series_inverse("test").ravel(), np.expm1(scaler.inverse(b.test_df).cases), rtol=1e-5
    )
    kept = ForecastPipeline(
        DataFrameLoader(**SCHEMA),
        TimeSplit(train_ratio=0.6, val_ratio=0.2),
        transforms=SelectColumns(keep=["cases"]),
        window=SlidingWindow(3, 2),
    ).run(df)
    assert kept.test_index.entity.tolist() == [1] * 3 + [2] * 3


def test_quick_accepts_legacy_csv_streams():
    df = panel(20)
    text = df.to_csv(index=False)
    expected = ForecastPipeline.quick(df, **SCHEMA, lookback=4, horizon=2)
    for stream in (StringIO(text), BytesIO(text.encode("utf-8"))):
        actual = ForecastPipeline.quick(stream, **SCHEMA, lookback=4, horizon=2)
        np.testing.assert_allclose(actual.test_x, expected.test_x)
        pd.testing.assert_frame_equal(actual.test_index, expected.test_index)


def test_frame_csv_and_parquet_are_interchangeable(tmp_path):
    df = panel(20)
    csv = tmp_path / "panel.csv"
    df.to_csv(csv, index=False)
    data = load_data(csv, **SCHEMA)
    assert data.entity_values == ["001", "021", "NA"]
    assert data.series("NA").cases.tolist() == list(range(100, 120))
    subset = data.select_entities(["001", "NA"])
    assert subset.n_entities == 2 and data.n_entities == 3
    with pytest.raises(ValueError, match="Unknown"):
        data.select_entities("missing")
    with pytest.raises(ValueError, match="distinct"):
        data.select_entities(["001", "001"])
    pytest.importorskip("pyarrow")
    parquet = tmp_path / "panel.parquet"
    df.to_parquet(parquet, index=False)
    from_parquet = ForecastPipeline.quick(parquet, **SCHEMA, lookback=4, horizon=2)
    direct = ForecastPipeline.quick(df, **SCHEMA, lookback=4, horizon=2)
    np.testing.assert_array_equal(from_parquet.test_x, direct.test_x)
    pd.testing.assert_frame_equal(from_parquet.test_index, direct.test_index)
    pipe = ForecastPipeline(
        ParquetLoader(**SCHEMA), TimeSplit(train_ratio=0.7), window=SlidingWindow(4, 2)
    )
    np.testing.assert_array_equal(pipe.run(df).val_x, pipe.run(parquet).val_x)
    assert pipe.run(subset).data.n_entities == 2


def test_validation_and_empty_features():
    df = panel(6)
    result = validate_panel(df, **SCHEMA, freq="MS")
    assert result.month.is_monotonic_increasing
    with pytest.raises(ValueError, match="Duplicate"):
        validate_panel(pd.concat([df, df.head(1)]), **SCHEMA)
    with pytest.raises(ValueError, match="Missing entity"):
        validate_panel(df.assign(region=" "), **SCHEMA)
    with pytest.raises(ValueError, match="frequency"):
        validate_panel(df[df.month != pd.Timestamp("2013-05-01")], **SCHEMA, freq="MS")
    with pytest.raises(ValueError, match="infinite"):
        validate_panel(df.assign(cases=np.inf), **SCHEMA)
    with pytest.raises(ValueError, match="not found"):
        validate_panel(df.drop(columns="region"), **SCHEMA)
    with pytest.raises(ValueError, match="cases"):
        DataFrameLoader(**SCHEMA).load(df.assign(cases="invalid"))
    numeric = DataFrameLoader(**SCHEMA).load(df.assign(cases=df.cases.astype(str)))
    assert pd.api.types.is_numeric_dtype(numeric.df.cases)
    b = ForecastPipeline.quick(df, "month", "cases", [], "region", 3, 2, 0.5, 0)
    assert b.train_x.shape == (0, 3, 0)
    assert b.test_x.shape == (6, 3, 0)
    assert (b.lookback, b.horizon, b.n_features) == (3, 2, 0)


def test_single_series_and_window_parameters():
    df = panel(20, ids=("a",)).drop(columns="region")
    b = ForecastPipeline.quick(
        df,
        "month",
        "cases",
        "cases",
        lookback=4,
        horizon=3,
        train_ratio=0.6,
        val_ratio=0.2,
        normalize=False,
    )
    assert (b.n_train, b.n_val, b.n_test) == (6, 2, 2)
    assert b.test_index.entity.isna().all()
    assert b.test_x[0, :, 0].tolist() == [12, 13, 14, 15]
    assert b.evaluation_windows("first_step")[1].ravel().tolist() == [16, 17, 18, 19]
    for kwargs in (
        {"lookback": 0, "horizon": 1},
        {"lookback": 1, "horizon": -1},
        {"lookback": 1, "horizon": 1, "ahead": -1},
        {"lookback": 1, "horizon": 2, "stride": 0},
    ):
        with pytest.raises(ValueError):
            SlidingWindow(**kwargs)


def test_missing_entity_in_split_map_or_invalid_boundary_is_rejected():
    data = DataFrameLoader(**SCHEMA).load(panel(20, ids=("a", "b")))
    cut = ("2014-03-01", "2014-06-01")
    with pytest.raises(ValueError, match="Missing split dates.*b"):
        EntityTimeSplit({"a": cut}).split(data)
    with pytest.raises(ValueError, match="boundary"):
        EntityTimeSplit({"a": cut, "b": (pd.NaT, cut[1])}).split(data)
    b = ForecastPipeline(
        DataFrameLoader(**SCHEMA), EntityTimeSplit({"a": cut}), window=SlidingWindow(4, 3, ahead=2)
    ).run(data.select_entities(["a"]))
    assert b.test_index.lead.tolist() == [(3, 4, 5)] * len(b.test_x)
    assert len(b.test_x) > 0
    assert b.evaluation_windows("first_step")[2].iloc[0].lead == (3,)
