"""Publication figures for forecasts and rolling evaluation.

All single plots return a matplotlib Axes. No implicit show, save or refit.
Use `savefig(ax, "figures/my_plot")` for an editable SVG, a PDF and a PNG.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from ._viz_data import SCHEME, check_pairs, from_frame, scheme_label, select
from ._viz_eval import (
    plot_feature_gain,
    plot_horizon,
    plot_peak_error,
    plot_ranking,
    plot_residuals,
    plot_scatter,
)
from ._viz_region import plot_heatmap, plot_learning_curve, plot_map
from ._viz_style import (
    COLORS,
    PALETTE,
    axes,
    color_cycle,
    label,
    language,
    line_styles,
    panel_labels,
    savefig,
    scheme_colors,
    style_context,
    subplots,
)

__all__ = [
    "plot_predictions",
    "plot_forecast",
    "plot_comparison",
    "plot_ranking",
    "plot_horizon",
    "plot_feature_gain",
    "plot_learning_curve",
    "plot_scatter",
    "plot_residuals",
    "plot_peak_error",
    "plot_heatmap",
    "plot_map",
    "plot_test_predictions",
    "plot_evaluation",
    "export_figures",
    "from_frame",
    "subplots",
    "panel_labels",
    "savefig",
    "style_context",
    "language",
    "COLORS",
    "PALETTE",
]


def _finish(ax, zh, title, unit, width):
    loc = mdates.AutoDateLocator(minticks=3, maxticks=5 if ax.figure.get_figwidth() < 5 else 8)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.set_title(title)
    ax.set_ylabel(
        label(zh, "报告病例数（例）", "Reported cases") if unit == "cases" else unit or ""
    )
    ax.margins(x=0.025, y=0.12)
    if ax.dataLim.ymin >= 0:
        ax.set_ylim(bottom=-0.02 * max(ax.dataLim.ymax, 1))
    n = len(ax.get_legend_handles_labels()[0])
    cols = max(1, min(n, int(ax.bbox.width / ax.figure.dpi / 1.85)))
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncols=cols,
        handlelength=2,
        columnspacing=1.1,
        frameon=False,
    )


def _band(ax, dates, frame, lower, upper, color):
    if lower not in frame and upper not in frame:
        return
    if lower not in frame or upper not in frame:
        raise ValueError(f"Provide both {lower} and {upper} or disable interval")
    lo, hi = frame[lower].to_numpy(float), frame[upper].to_numpy(float)
    if not np.isfinite([lo, hi]).all() or (lo > hi).any():
        raise ValueError("Invalid prediction interval bounds")
    ax.fill_between(dates, lo, hi, color=color, alpha=0.16, lw=0, zorder=1)


def plot_predictions(
    result,
    *,
    entity=None,
    step=1,
    target=None,
    group=None,
    models=None,
    mode=None,
    baseline=True,
    interval=True,
    unit="cases",
    ax=None,
    style="paper",
    lang="auto",
    width=None,
    title=None,
    palette=None,
    figsize=None,
    dpi=None,
):
    """Overlay observed and predicted values for one entity, target and lead.

    Pass a BacktestResult or long table. Bands require explicit lower/upper values.
    Observed values use black and a supplied seasonal baseline uses purple.
    """
    df = select(
        result, entity=entity, target=target, group=group, models=models, mode=mode, step=step
    )
    if entity is None:
        df = df[df.entity == df.entity.iloc[0]]
    if df.entity.nunique() != 1 or df.step.nunique() != 1:
        raise ValueError("Select one entity and one step for a time series plot")
    check_pairs(df)
    if df.duplicated(SCHEME + ["target_time"]).any():
        raise ValueError("Multiple origins for a date at this lead")
    df = df.sort_values("target_time", kind="stable")
    observed = df.drop_duplicates("target_time")
    colors = scheme_colors(df, palette)
    with axes(ax, style=style, lang=lang, width=width, figsize=figsize, dpi=dpi) as (ax, zh):
        ax.plot(
            observed.target_time,
            observed.actual,
            "o-",
            color="black",
            zorder=4,
            label=label(zh, "实测", "Observed"),
        )
        if baseline and "baseline" in df:
            ax.plot(
                observed.target_time,
                observed.baseline,
                "^--",
                color=COLORS["purple"],
                label=label(zh, "季节基线", "Seasonal baseline"),
                lw=1,
            )
        styles = line_styles(df)
        for key, part in df.groupby(SCHEME, sort=False, observed=True):
            col = colors[key]
            marker, ls = styles[key]
            ax.plot(
                part.target_time,
                part.prediction,
                marker=marker,
                ls=ls,
                mfc="white",
                color=col,
                mew=0.85,
                label=scheme_label(part.iloc[0]),
            )
            if interval:
                _band(ax, part.target_time, part, "lower", "upper", col)
        row = observed.iloc[0]
        info = [str(v) for v in (row.entity, row.target) if v not in ("series", "target")]
        info.append(label(zh, f"提前 {row.step} 步", f"Lead {row.step}"))
        _finish(ax, zh, " · ".join(info) if title is None else title, unit, width)
    return ax


def plot_comparison(result, *, models=None, **kwargs):
    """Compare at least two forecasts on the same dates, optionally across input groups."""
    keys = {k: kwargs[k] for k in ("target", "entity", "step", "group", "mode") if k in kwargs}
    keys.setdefault("step", 1)
    df = select(result, models=models, **keys)
    if keys.get("entity") is None:
        df = df.loc[df.entity == df.entity.iloc[0]]
    if len(df[SCHEME].drop_duplicates()) < 2:
        raise ValueError("Select at least two schemes or use plot_predictions")
    return plot_predictions(df, **kwargs)


def plot_test_predictions(
    bundle,
    vault,
    models=None,
    figsize=None,
    dpi=None,
    title=None,
    *,
    entity=None,
    target=None,
    ax=None,
    **kwargs,
):
    """Compatibility wrapper for ForecastTask.compare. Read indexed, original-scale pairs."""
    selected = [models] if isinstance(models, str) else list(models or vault.test_predictions)
    frames = []
    for name in selected:
        if name not in vault.test_predictions:
            raise ValueError(f"No test predictions for {name}")
        d = vault.test_predictions[name].copy()
        d["model"] = name
        d["target_time"] = pd.to_datetime(d[bundle.time_col])
        if bundle.entity_col:
            d["entity"] = d[bundle.entity_col]
        if "target" not in d:
            d["target"] = bundle.target_names[0]
        # Some statistical models do not retain an issue date. These records
        # are plotted by their target date, never by row position.
        if "as_of" in d and d.as_of.isna().any():
            d = d.drop(columns="as_of")
        frames.append(d)
    if not frames:
        raise ValueError("No test predictions available")
    data = pd.concat(frames, ignore_index=True)
    if "as_of" in data and data.as_of.isna().any():
        data = data.drop(columns="as_of")
    if "as_of" not in data:
        data["as_of"] = data.target_time - pd.tseries.frequencies.to_offset(bundle.freq or "D")
    return plot_predictions(
        data, entity=entity, target=target, figsize=figsize, dpi=dpi, title=title, ax=ax, **kwargs
    )


def plot_forecast(
    hist_df,
    pred_df,
    metrics_df=None,
    time_col="time",
    target_col="cases",
    top_n=5,
    figsize=None,
    dpi=None,
    model_cols=None,
    title=None,
    *,
    entity_col=None,
    entity=None,
    interval=True,
    unit="cases",
    ax=None,
    style="paper",
    lang="auto",
    width=None,
    palette=None,
):
    """Plot one sequence followed by future model columns and optional *_lo/*_hi bounds.

    Set entity_col when using panel data. No forecast interval is inferred from errors.
    """
    hist, pred = hist_df.copy(), pred_df.copy()
    identifiers = [entity_col] if entity_col else ["entity", "region_id", "province", "city"]
    shared = [k for k in identifiers if k in hist and k in pred]
    if entity_col and not shared:
        raise ValueError(f"Retain {entity_col} in both history and forecast")
    if shared:
        key = shared[0]
        if entity is None:
            if pred[key].nunique(dropna=False) != 1:
                raise ValueError("Select one entity explicitly")
            entity = pred[key].iloc[0]
        hist, pred = hist[hist[key] == entity], pred[pred[key] == entity]
    elif entity is not None:
        raise ValueError("Specify entity_col with entity")
    for frame in (hist, pred):
        for key in identifiers:
            if key in frame and (frame[key].isna().any() or frame[key].nunique() != 1):
                raise ValueError(f"Select a single entity in {key!r}")
    if "target" in pred and target_col != "target":
        pred = pred[pred.target == target_col]
    for df in (hist, pred):
        if time_col not in df or df.empty:
            raise ValueError(
                "Provide nonempty history and forecasts with matching dates and target"
            )
    hist, pred = hist.copy(), pred.copy()
    for df in (hist, pred):
        if pd.api.types.is_numeric_dtype(df[time_col]):
            raise ValueError("Use dates, not numeric indices")
        if isinstance(df[time_col].dtype, pd.PeriodDtype):
            df[time_col] = df[time_col].dt.to_timestamp()
        df[time_col] = pd.to_datetime(df[time_col])
        df.sort_values(time_col, inplace=True)
        if df[time_col].isna().any() or df[time_col].duplicated().any():
            raise ValueError("Dates must be valid and unique within the chosen series")
    last = hist[time_col].iloc[-1]
    if last >= pred[time_col].iloc[0]:
        raise ValueError("Forecast dates must follow the last observation")
    if model_cols is None:
        reserved = {time_col, *identifiers, "target", "as_of", "step"}
        model_cols = [
            c
            for c in pred
            if c not in reserved
            and not c.endswith(("_lo", "_hi", "_risk", "_zscore", "_quantile", "_alert"))
            and pd.api.types.is_numeric_dtype(pred[c])
        ][:top_n]
    if isinstance(model_cols, str):
        model_cols = [model_cols]
    if not model_cols or target_col not in hist or not set(model_cols) <= set(pred):
        raise ValueError("Specify target_col in history and model_cols in predictions")
    cycle = color_cycle(palette)
    with axes(ax, style=style, lang=lang, width=width, figsize=figsize, dpi=dpi) as (ax, zh):
        values = hist[target_col].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite history")
        ax.plot(hist[time_col], values, "o-", color="black", label=label(zh, "实测", "Observed"))
        ax.axvline(last, color="0.48", ls=":", lw=0.9)
        for i, name in enumerate(model_cols):
            col = cycle[i % len(cycle)]
            if isinstance(palette, dict):
                col = palette.get(name, col)
            estimate = pred[name].to_numpy(float)
            if not np.isfinite(estimate).all():
                raise ValueError(f"Non-finite predictions for {name}")
            text = name
            if metrics_df is not None and name in metrics_df.index and "PearsonR" in metrics_df:
                r = metrics_df.loc[name, "PearsonR"]
                if np.isfinite(r):
                    text += f" (r={r:.2f})"
            ax.plot(
                [last, *pred[time_col]],
                [values[-1], *estimate],
                "--s",
                markevery=list(range(1, len(pred) + 1)),
                color=col,
                label=text,
            )
            if interval:
                _band(ax, pred[time_col], pred, name + "_lo", name + "_hi", col)
        _finish(ax, zh, label(zh, "未来预测", "Forecast") if title is None else title, unit, width)
    return ax


def plot_evaluation(result, **kwargs):
    """Make a three-panel summary of predictions, lead errors and inputs or residuals."""
    from ._viz_export import plot_evaluation as build

    return build(result, **kwargs)


def export_figures(result, directory, **kwargs):
    """Export a preset of matching figures, captions, data and a settings manifest."""
    from ._viz_export import export_figures as export

    return export(result, directory, **kwargs)
