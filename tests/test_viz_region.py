"""Regression tests for loss plots, sparse score tables and geographic joins."""

import json
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from EpiAI._viz_data import from_frame
from EpiAI._viz_region import plot_heatmap, plot_learning_curve, plot_map
from EpiAI._viz_style import COLORS


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def panel():
    return pd.DataFrame(
        [
            {
                "model": name,
                "entity": code,
                "step": lead,
                "target_time": date,
                "actual": 1.0,
                "prediction": 1 + offset + region + lead,
                "baseline": 2.0,
            }
            for name, offset in [("a", 0), ("b", 10)]
            for code, region in [("001", 0), ("NA", 1)]
            for lead in (1, 2)
            for date in pd.date_range("2020-01-01", periods=3, freq="MS")
        ]
    )


def box(x):
    return [[x, 0], [x + 2, 0], [x + 2, 2], [x, 2], [x, 0]]


def shapes():
    def feature(code, kind, coords):
        return {
            "type": "Feature",
            "properties": {"code": code},
            "geometry": {"type": kind, "coordinates": coords},
        }

    hole = [[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5], [0.5, 0.5]]
    return {
        "type": "FeatureCollection",
        "features": [
            feature("001", "Polygon", [box(0), hole]),
            feature("NA", "MultiPolygon", [[box(3)], [box(6)]]),
            feature("unselected", "Polygon", [box(9)]),
        ],
    }


def test_heatmap_macro_score_and_rc_restore():
    frame = panel()
    # Each lead has one vote, even if one lead covers fewer months.
    frame = frame[(frame.step == 1) | (frame.target_time.dt.month == 2)]
    before = frame.copy()
    params = mpl.rcParams.copy()
    ax = plot_heatmap(from_frame(frame), lang="en", unit="cases")
    np.testing.assert_allclose(ax.images[0].get_array(), [[1.5, 11.5], [2.5, 12.5]])
    assert [v.get_text() for v in ax.get_yticklabels()] == ["001", "NA"]
    assert ax.figure.axes[1].get_ylabel() == "MAE (cases)"
    assert to_hex(ax.images[0].cmap(1.0)).upper() == COLORS["blue"]
    pd.testing.assert_frame_equal(before, frame)
    for field in ("font.family", "axes.grid", "axes.prop_cycle", "font.size"):
        assert mpl.rcParams[field] == params[field]


def test_sparse_aggregates_missing_not_zero():
    frame = panel()
    frame = frame[~((frame.entity == "001") & (frame.model == "a"))]
    ax = plot_heatmap(frame, annotate=True)
    assert np.ma.getmaskarray(ax.images[0].get_array()).sum() == 1
    assert "—" in [v.get_text() for v in ax.texts]
    flat = plot_heatmap(frame, metric="r")
    assert np.ma.getmaskarray(flat.images[0].get_array()).all()


def test_heatmap_leads_and_scheme_ambiguity():
    table = panel()
    with pytest.raises(ValueError, match="one scheme"):
        plot_heatmap(table, columns="step")
    _, (a, b) = plt.subplots(1, 2)
    assert plot_heatmap(table, columns="step", entity="001", ax=a) is a
    np.testing.assert_allclose(a.images[0].get_array(), [[1, 2], [11, 12]])
    plot_heatmap(table, columns="step", rows="entity", models=["a"], ax=b)
    np.testing.assert_allclose(b.images[0].get_array(), [[1, 2], [2, 3]])
    with pytest.raises(ValueError, match="one target"):
        plot_heatmap(pd.concat([table.assign(target=t) for t in ("x", "y")]))


def test_unchanged_training_input_gaps_and_earliest_validation_minimum():
    history = pd.DataFrame(
        {
            "epoch": [4, 5, 6, 7],
            "train_loss": [5.0, 2.0, 0.5, 0.1],
            "val_loss": [np.nan, 2.0, 1.0, 1.0],
        }
    )
    original = history.copy()
    ax = plot_learning_curve(SimpleNamespace(history=history), lang="en")
    np.testing.assert_allclose(ax.lines[1].get_ydata(), history.val_loss, equal_nan=True)
    np.testing.assert_allclose(ax.collections[0].get_offsets(), [[6, 1]])
    pd.testing.assert_frame_equal(history, original)
    single = plot_learning_curve({"train_loss": [3.0]}, lang="en")
    assert len(single.lines) == 1 and not single.collections
    with pytest.raises(ValueError, match="strictly increasing"):
        plot_learning_curve(history.assign(epoch=1))


def test_selected_backtest_history():
    result = from_frame(panel())
    a = ("model", "A", "pooled", None)
    b = ("model", "B", "pooled", None)
    result.histories.update({a: {"train_loss": [1, 2]}, b: {"train_loss": [3, 4]}})
    with pytest.raises(ValueError, match="one training history"):
        plot_learning_curve(result)
    assert plot_learning_curve(result, key=a).lines[0].get_ydata()[0] == 1
    assert plot_learning_curve(result, group="B").lines[0].get_ydata()[0] == 3


def test_geojson_holes_islands_and_no_data(tmp_path):
    path = tmp_path / "shapes.geojson"
    path.write_text(json.dumps(shapes()), encoding="utf-8")
    ax = plot_map(panel(), path, region_col="code", models="a", step=1, lang="en")
    assert len(ax.patches) == 4
    outer, inner = ax.patches[0].get_path().to_polygons()

    def signed_area(points):
        x, y = points.T
        return (x[:-1] * y[1:] - x[1:] * y[:-1]).sum()

    assert signed_area(outer) * signed_area(inner) < 0
    assert ax.patches[1].get_facecolor() == ax.patches[2].get_facecolor()
    assert to_hex(ax.patches[3].get_facecolor()) == "#e5e5e5"
    assert {"001", "NA"} <= {t.get_text() for t in ax.texts}
    ax.figure.canvas.draw()


def test_region_map_failures():
    geo = shapes()
    with pytest.raises(ValueError, match="one scheme"):
        plot_map(panel(), geo)
    with pytest.raises(ValueError, match="demo=True"):
        plot_map(panel(), dict(geo, epiai_demo=True), models="a", region_col="code")
    with pytest.raises(ValueError, match="Missing boundaries"):
        plot_map(
            panel().assign(entity=lambda x: "0" + x.entity), geo, models="a", region_col="code"
        )
    geo["features"][0]["properties"]["code"] = 1
    with pytest.raises(ValueError, match="non-text"):
        plot_map(panel(), geo, models="a", region_col="code")
    geo = shapes()
    geo["features"][0]["geometry"]["coordinates"][0].pop()
    with pytest.raises(ValueError, match="Invalid polygon"):
        plot_map(panel(), geo, models="a", region_col="code")


def test_common_last_date_and_unmapped_dots():
    frame = panel()
    frame = frame[~((frame.entity == "001") & (frame.target_time.dt.month == 3))]
    ax = plot_map(frame, metric="prediction", step=2, models="a", lang="en")
    assert "2020-02-01" in ax.get_title()
    assert any("without boundaries" in t.get_text() for t in ax.texts)
    np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 0], [4, 3])
    assert [v.get_text() for v in ax.get_yticklabels()] == ["NA", "001"]
