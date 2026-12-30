"""Scientific plotting regressions on matched, deliberately uneven series."""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from EpiAI import _viz_eval as charts
from EpiAI._viz_data import from_frame
from EpiAI._viz_style import COLORS


@pytest.fixture
def frame():
    # Two entities, two steps, two groups, one fitting strategy. Entity 2 has
    # fewer observations to distinguish macro-averages from pooled means.
    records = []
    months = pd.date_range("2020-01", periods=6, freq="MS")
    for area, count, scale in [("001", 4, 1), ("101", 3, 2)]:
        for step in (1, 2):
            for i in range(count):
                y = [1, 10, 3, 4, 3][i + step - 1]
                for group, error in [("A", 2 * scale), ("B", step * scale + 1)]:
                    records.append(
                        [
                            area,
                            "rf",
                            group,
                            "pooled",
                            months[i],
                            months[i + step],
                            step,
                            y,
                            y - error,
                            y + 2 * scale,
                        ]
                    )
    return pd.DataFrame(
        records,
        columns=[
            "entity",
            "model",
            "group",
            "mode",
            "as_of",
            "target_time",
            "step",
            "actual",
            "prediction",
            "baseline",
        ],
    )


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_ranking_macro_and_baseline(frame):
    result = from_frame(frame)
    ax = charts.plot_ranking(result, metric="rmse", lang="en")
    # A has constant per-cell error of 2 and 4. B has 2, 3 and 3, 5.
    np.testing.assert_allclose([artist.get_offsets()[0, 0] for artist in ax.collections], [3, 3.25])
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [3, 3])
    assert len(charts.plot_ranking(frame, top_n=1).collections) == 1
    with pytest.raises(ValueError, match="top_n"):
        charts.plot_ranking(frame, top_n=0)
    with pytest.raises(ValueError, match="metric"):
        charts.plot_ranking(frame, metric="unknown")


def test_horizon_reuses_axes_preserves_data_and_style(frame):
    df = frame.copy()
    fig, ax = plt.subplots()
    original = matplotlib.rcParams.copy()
    result = charts.plot_horizon(df, group="B", ax=ax, title="", palette=["#884477"])
    assert ax is result and ax.get_title() == ""
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [3, 3])
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [2.5, 4])
    assert ax.lines[1].get_color() == "#884477"
    pd.testing.assert_frame_equal(frame, df)
    for key in ["font.size", "axes.prop_cycle", "font.family", "axes.grid", "text.color"]:
        assert original[key] == matplotlib.rcParams[key]


def test_paired_gain_by_horizon_scheme_and_month(frame):
    chart = charts.plot_feature_gain(frame.sample(frac=1, random_state=3))
    np.testing.assert_allclose([c.get_offsets()[0, 0] for c in chart.collections], [0.5, -1])
    np.testing.assert_allclose(
        chart.collections[0].get_facecolor()[0], matplotlib.colors.to_rgba(COLORS["green"])
    )
    np.testing.assert_allclose(
        chart.collections[1].get_facecolor()[0], matplotlib.colors.to_rgba(COLORS["red"])
    )
    unpaired = frame[frame.group == "B"].assign(mode="local")
    both = pd.concat([frame, unpaired], ignore_index=True)
    chart = charts.plot_feature_gain(both, by="scheme")
    assert len(chart.collections) == 1
    assert chart.collections[0].get_offsets()[0, 0] == pytest.approx(-0.25)
    chart = charts.plot_feature_gain(frame, by="month", entity="101", step=2)
    np.testing.assert_allclose([r.get_height() for r in chart.patches], [-1] * 3)
    with pytest.raises(ValueError, match="single"):
        charts.plot_feature_gain(frame, by="month")
    with pytest.raises(ValueError, match="reference"):
        charts.plot_feature_gain(frame, reference="missing")
    table = pd.concat([frame, frame.assign(model="xgb")])
    chart = charts.plot_feature_gain(table, by="step")
    np.testing.assert_allclose(chart.images[0].get_array(), [[0.5, -1], [0.5, -1]])


def test_mismatched_calendar_truth_and_duplicates(frame):
    with pytest.raises(ValueError, match="calendars"):
        charts.plot_feature_gain(frame.iloc[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        charts.plot_feature_gain(pd.concat([frame, frame]))
    frame.loc[0, "actual"] += 1
    with pytest.raises(ValueError, match="observations"):
        charts.plot_ranking(frame)


def test_diagnostics_with_multiple_targets_and_different_ids(frame):
    df = pd.concat([frame.assign(target="count"), frame.assign(target="other")])
    with pytest.raises(ValueError, match="target"):
        charts.plot_scatter(df)
    options = {"target": "count", "entity": "101", "group": "A", "step": 2, "lang": "en"}
    scatter = charts.plot_scatter(df, **options)
    assert scatter.get_xlim() == scatter.get_ylim()
    assert scatter.get_aspect() == 1
    np.testing.assert_allclose(scatter.collections[0].get_offsets()[:, 0], [10, 3, 4])
    residuals = charts.plot_residuals(df, **options)
    np.testing.assert_allclose(residuals.lines[1].get_ydata(), [-4, -4, -4])
    assert list(pd.DatetimeIndex(residuals.lines[1].get_xdata()).month) == [3, 4, 5]
    assert "101" in residuals.get_title()
    np.testing.assert_allclose(
        charts.plot_residuals(frame, group="A").lines[1].get_ydata(), [-2] * 4
    )


def test_peak_error_and_late_peak(frame):
    sample = frame[(frame.group == "A") & (frame.entity == "001") & (frame.step == 1)].copy()
    sample["prediction"] = [1.0, 3.0, 11.0, 2.0]
    err = charts.plot_peak_error(sample)
    assert err.collections[0].get_offsets()[0, 0] == -7
    lag = charts.plot_peak_error(sample, kind="timing")
    assert lag.collections[0].get_offsets()[0, 0] == 1
    none = charts.plot_peak_error(sample.assign(actual=0), lang="en")
    assert len(none.collections) == 0 and "No distinct" in none.texts[0].get_text()
    constant = charts.plot_peak_error(sample.assign(prediction=1.0), kind="timing")
    assert not constant.collections
