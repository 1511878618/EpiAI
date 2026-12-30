"""Public plotting API, using small in-memory tables and actual file exports."""

import json
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from EpiAI import BacktestResult, viz


@pytest.fixture(autouse=True)
def close_new_figures():
    before = set(plt.get_fignums())
    yield
    for number in set(plt.get_fignums()) - before:
        plt.close(number)


@pytest.fixture
def table():
    return pd.DataFrame(
        [
            {
                "entity": area,
                "model": "rf",
                "group": group,
                "step": step,
                "time": date,
                "actual": y + shift,
                "prediction": y + shift + step + error,
                "baseline": y + shift - 1,
            }
            for area, shift in [("001", 0), ("002", 20)]
            for group, error in [("A", 2), ("B", 0)]
            for step in (1, 2)
            for date, y in zip(
                pd.date_range("2022-01", periods=3, freq="MS"), [3, 10, 6], strict=True
            )
        ]
    )


def test_reference_palette_and_local_style():
    assert viz.COLORS == {
        "peach": "#ECAF8F",
        "blue_grey": "#9FB4D1",
        "light_blue": "#A1C7DC",
        "blue": "#21709E",
        "light_green": "#ABC98B",
        "green": "#39923F",
        "gold": "#E6BA66",
        "orange": "#E4791F",
        "light_red": "#E59291",
        "red": "#C82522",
        "light_purple": "#C0AECB",
        "purple": "#5E3C84",
        "pale_yellow": "#EDF299",
    }
    assert len(viz.PALETTE) == 13 and set(viz.PALETTE) == set(viz.COLORS.values())
    original = mpl.rcParams.copy()
    with viz.style_context("paper", "en") as zh:
        assert not zh
        assert tuple(mpl.rcParams["axes.prop_cycle"].by_key()["color"]) == viz.PALETTE
        size = mpl.rcParams["font.size"]
        with viz.style_context("presentation", "en", palette=["#123456"]):
            assert mpl.rcParams["font.size"] > size
            assert mpl.rcParams["axes.prop_cycle"].by_key()["color"] == ["#123456"]
        assert mpl.rcParams["font.size"] == size
    for key in ("axes.prop_cycle", "axes.grid", "font.size", "font.family", "svg.fonttype"):
        assert mpl.rcParams[key] == original[key]
    with pytest.raises(ValueError):
        viz.subplots(style="unknown")
    with pytest.raises(ValueError):
        viz.subplots(width=-1)
    with pytest.raises(ValueError):
        viz.subplots(palette=[])


def test_custom_axes_and_editable_save(table, tmp_path):
    fig, pair = viz.subplots(1, 2, style="report", lang="en", width="double")
    assert fig.get_figwidth() * 25.4 == pytest.approx(180)
    result = viz.from_frame(table)
    ax = result.plot_predictions(
        entity="002",
        step=2,
        group="A",
        baseline=False,
        ax=pair[0],
        palette={"rf": "#004488"},
        title="",
        lang="en",
    )
    assert ax is pair[0] and ax.get_title() == ""
    assert len(ax.lines) == 2 and ax.lines[1].get_color() == "#004488"
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [27, 34, 30])
    assert viz.plot_horizon(result, group="B", ax=pair[1], lang="en") is pair[1]
    assert [t.get_text() for t in viz.panel_labels(pair)] == ["a", "b"]
    with pytest.raises(ValueError):
        viz.panel_labels(pair, labels=["a"])
    paths = viz.savefig(fig, tmp_path / "paper" / "summary", dpi=72)
    pdf, svg, png = paths
    assert pdf.read_bytes().startswith(b"%PDF")
    assert "<text" in svg.read_text(encoding="utf-8")
    assert png.read_bytes().startswith(b"\x89PNG")
    one = tmp_path / "named.png"
    assert viz.savefig(ax, one, dpi=72) == [one] and one.is_file()
    with pytest.raises(ValueError):
        viz.savefig(ax, one, formats=["pdf"])
    with pytest.raises(ValueError):
        viz.savefig(fig, tmp_path / "bad.xyz")


def test_from_frame_custom_columns_calendar_and_categorical_subsets(table):
    renamed = table.rename(columns={"entity": "city", "actual": "count", "prediction": "estimate"})
    renamed["group"] = renamed.group.astype("category")
    before = renamed.copy()
    result = viz.from_frame(renamed, entity="city", actual="count", prediction="estimate")
    assert isinstance(result, BacktestResult)
    assert result.metadata["records_per_scheme"] == 12 and result.metadata["schemes"] == 2
    assert result.predictions.query("step == 2").as_of.min() == pd.Timestamp("2021-11-01")
    assert len(result.plot_ranking(lang="en").collections) == 2
    pd.testing.assert_frame_equal(renamed, before)
    irregular = pd.DataFrame(
        {"date": ["2020-01-09", "2020-01-13"], "y_true": [1, 2], "y_pred": [2, 3]}
    )
    with pytest.raises(ValueError, match="freq"):
        viz.from_frame(irregular)
    daily = viz.from_frame(irregular, freq="D")
    assert daily.predictions.as_of.tolist() == list(pd.to_datetime(["2020-01-08", "2020-01-12"]))


@pytest.mark.parametrize(
    "invalid",
    [
        {"time": 20220101},
        {"as_of": 20211201},
        {"as_of": "2022-01-01"},
        {"prediction": np.inf},
        {"actual": np.nan},
        {"step": 0},
        {"step": 1.5},
    ],
)
def test_reject_invalid_inputs(table, invalid):
    with pytest.raises(ValueError):
        viz.from_frame(table.assign(**invalid))


def test_validate_paired_keys_and_truth(table):
    with pytest.raises(ValueError, match="Duplicate"):
        viz.from_frame(pd.concat([table, table.iloc[:1]]))
    with pytest.raises(ValueError, match="calendars"):
        viz.from_frame(table.iloc[1:])
    for col in ("actual", "baseline"):
        changed = table.copy()
        changed.loc[0, col] += 1
        with pytest.raises(ValueError):
            viz.from_frame(changed)
    with pytest.raises(ValueError):
        viz.from_frame(table, prediction="absent")


def test_comparison_counts_only_selected_entity_and_lead(table):
    result = viz.from_frame(table.assign(lower=table.prediction - 1, upper=table.prediction + 1))
    ax = result.plot_comparison(entity="002", step=2, lang="en")
    assert len(ax.collections) == 2
    assert [line.get_color() for line in ax.lines[1:]] == [
        viz.COLORS["purple"],
        viz.COLORS["orange"],
        viz.COLORS["blue"],
    ]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [23, 30, 26])
    np.testing.assert_allclose(ax.lines[-1].get_ydata(), [25, 32, 28])
    for subset in (
        table[table.group == "A"],
        table[(table.entity == "001") == (table.group == "A")],
        table[(table.step == 1) == (table.group == "A")],
    ):
        with pytest.raises(ValueError, match="at least two"):
            viz.plot_comparison(subset)
    with pytest.raises(ValueError, match="calendars"):
        viz.plot_comparison(table.iloc[1:], entity="001")


def test_compatibility_wrapper_aligns_test_forecasts_by_date(table):
    part = table[(table.step == 1) & (table.group == "A")].drop(columns=["group", "model"])
    bundle = SimpleNamespace(
        time_col="time", entity_col="entity", target_names=["cases"], freq="MS"
    )
    vault = SimpleNamespace(test_predictions={"rf": part, "xgb": part.iloc[::-1]})
    ax = viz.plot_test_predictions(bundle, vault, entity="001", lang="en", baseline=False)
    assert ax.get_legend_handles_labels()[1] == ["Observed", "rf", "xgb"]
    for line in ax.lines[1:]:
        np.testing.assert_allclose(line.get_ydata(), [6, 13, 9])
    assert "target_time" not in part


def test_forecast_entities_intervals_and_failure_cleanup():
    hist = pd.DataFrame(
        {"time": ["2020-01-01", "2020-02-01"] * 2, "region_id": [1, 1, 2, 2], "cases": [1, 2, 7, 5]}
    )
    pred = pd.DataFrame(
        {
            "time": ["2020-03-01", "2020-04-01"] * 2,
            "region_id": [1, 1, 2, 2],
            "rf": [3, 1, 4, 5],
            "rf_risk": 0,
            "rf_lo": [2, 0, 3, 4],
            "rf_hi": [4, 2, 5, 6],
        }
    )
    ax = viz.plot_forecast(hist, pred.iloc[::-1], entity=2, lang="en")
    assert ax.get_legend_handles_labels()[1] == ["Observed", "rf"]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [7, 5])
    np.testing.assert_allclose(ax.lines[-1].get_ydata(), [5, 4, 5])
    assert len(ax.collections) == 1
    missing = pred.drop(columns="rf_hi")
    assert not viz.plot_forecast(hist, missing, entity=2, interval=False).collections
    before = plt.get_fignums()
    for invalid in (
        missing,
        pred.assign(rf_lo=99),
        pred.assign(rf_hi=np.inf),
        pred.assign(time=20200301),
        pred.assign(time=hist.time),
    ):
        with pytest.raises(ValueError):
            viz.plot_forecast(hist, invalid, entity=2)
        assert plt.get_fignums() == before
    with pytest.raises(ValueError):
        viz.plot_forecast(hist, pred)
    with pytest.raises(ValueError):
        viz.plot_forecast(hist.iloc[[0, 3]], pred.iloc[:2].drop(columns="region_id"))


@pytest.mark.parametrize("paired", [True, False])
def test_summary_panels_and_input_group_fallback(table, paired):
    result = viz.from_frame(table)
    fig = result.plot_evaluation(entity="002", step=2, group=None if paired else "A", lang="en")
    a, b, c = fig.axes
    for axis, letter in zip(fig.axes, "abc", strict=True):
        assert letter in [text.get_text() for text in axis.texts]
    np.testing.assert_allclose(a.lines[-1].get_ydata(), [25, 32, 28] if paired else [27, 34, 30])
    np.testing.assert_allclose(b.lines[-1].get_xdata(), [1, 2])
    assert c.get_title() == ("Feature gain" if paired else "Signed error")
    if not paired:
        np.testing.assert_allclose(c.lines[-1].get_ydata(), [4, 4, 4])


@pytest.mark.parametrize("preset", ["single", "comparison", "regional"])
def test_batch_exports_source_figures_and_manifest(table, tmp_path, preset):
    directory = tmp_path / preset
    expected = {"predictions", "evaluation", "horizon", "residuals", "scatter"}
    if preset == "single":
        # A second model in the unselected region has an incomplete calendar.
        data = pd.concat([table[table.group == "A"], table.iloc[:1].assign(model="other")])
    elif preset == "comparison":
        # Even if the fifth model is perfect it must not replace the first four lines.
        data = pd.concat(
            [
                table[table.group == "A"].assign(model=f"m{i}", prediction=table.actual + 4 - i)
                for i in range(5)
            ]
        )
        expected.update(["ranking", "peak"])
        with pytest.raises(ValueError, match="four"):
            viz.plot_evaluation(data)
    else:
        data = table
        expected.update(["ranking", "peak", "heatmap", "regions", "feature_gain"])
    plt.figure()
    before = plt.get_fignums()
    options = {
        "preset": preset,
        "entity": "002",
        "step": 2,
        "lang": "en",
        "formats": ["png"],
        "dpi": 72,
    }
    if preset == "single":
        out = viz.export_figures(data, directory, **options)
    else:
        out = viz.from_frame(data).export_figures(directory, **options)
    assert out == directory and plt.get_fignums() == before
    meta = json.loads((out / "figures.json").read_text(encoding="utf-8"))
    captions = (out / "captions.md").read_text(encoding="utf-8")
    assert meta["preset"] == preset and meta["step"] == 2 and meta["entity"] == "002"
    assert set(meta["figures"]) == expected
    assert ("feature_gain" in meta["skipped"]) == (preset != "regional")
    source = pd.read_csv(out / "source-data.csv", dtype={"entity": str})
    assert set(source.entity) == ({"002"} if preset == "single" else {"001", "002"})
    if preset == "comparison":
        assert [row["model"] for row in meta["line_schemes"]] == ["m0", "m1", "m2", "m3"]
        assert source.model.nunique() == 5
    for name, item in meta["figures"].items():
        assert item["files"] == [name + ".png"] and item["caption"] in captions
        assert (out / item["files"][0]).read_bytes().startswith(b"\x89PNG")
