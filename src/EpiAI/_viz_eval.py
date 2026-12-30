"""Evaluation figures on the original scale, with matched rolling origins."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd

from ._viz_data import KEY, SCHEME, check_pairs, scheme_label, scores, select
from ._viz_style import COLORS, axes, color_cycle, label, line_styles, scheme_colors


def _table(result, entity, target, group, models, mode, step, *, single=False):
    df = select(
        result, entity=entity, target=target, group=group, models=models, mode=mode, step=step
    )
    if single:
        if entity is None:
            df = df[df.entity == df.entity.iloc[0]]
        if step is None:
            df = df[df.step == df.step.min()]
        if df.entity.nunique() != 1 or df.step.nunique() != 1:
            raise ValueError("Choose a single entity and step for this plot.")
        if df.duplicated(SCHEME + ["target_time"]).any():
            raise ValueError("Multiple origins target the same date and step.")
    check_pairs(df)
    return df


def _units(zh, unit):
    if unit == "cases":
        unit = label(zh, "例", "cases")
    return f" ({unit})" if unit else ""


def _title(ax, provided, default):
    ax.set_title(default if provided is None else provided)


def _scope(df, zh):
    area = str(df.entity.iloc[0])
    lead = int(df.step.iloc[0])
    prefix = "" if area == "series" else f"{area} · "
    return prefix + label(zh, f"第 {lead} 步", f"Lead {lead}")


def _annotate(ax, x, y, text, positive=True):
    ax.annotate(
        text,
        (x, y),
        xytext=(5 if positive else -5, 0),
        textcoords="offset points",
        ha="left" if positive else "right",
        va="center",
        fontsize="small",
    )


def _legend(ax, n):
    """Reserve space in points above the title, independent of panel height."""
    from matplotlib.transforms import offset_copy

    names = ax.get_legend_handles_labels()[1]
    if not names:
        return
    size = ax.title.get_fontsize()
    available = ax.get_position(original=True).width * ax.figure.get_figwidth() * 72
    label_width = size * (3 + 0.44 * max(map(len, names)))
    columns = max(1, min(n, 4, int(available / label_width)))
    offset = 2.4 * size if ax.get_title() else 0.6 * size
    trans = offset_copy(ax.transAxes, ax.figure, y=offset, units="points")
    ax.legend(
        frameon=False,
        fontsize="small",
        ncols=columns,
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        bbox_transform=trans,
        borderaxespad=0,
        columnspacing=1.1,
        handlelength=1.8,
    )


def _metric_table(df, metric, baseline, by_step):
    """Aggregate *within* each entity/step cell first, even for RMSE."""
    metric = str(metric).lower()
    if metric not in ("mae", "rmse", "smape"):
        raise ValueError("metric must be mae, rmse or smape.")
    by = SCHEME + (["step"] if by_step else [])
    table = (
        scores(df)
        .groupby(by, as_index=False, observed=True, sort=False)
        .agg(value=(metric, "mean"), n=("n", "sum"))
    )
    ref = None
    if baseline and "baseline" in df:
        # Exactly one copy per observation, independent of the number of models.
        observations = df.drop_duplicates(KEY).copy()
        observations["prediction"] = observations["baseline"]
        baseline_scores = scores(observations)
        ref = (
            baseline_scores.groupby("step")[metric].mean()
            if by_step
            else float(baseline_scores[metric].mean())
        )
    return table, ref, metric


def _metric_label(zh, metric, unit):
    return "sMAPE (%)" if metric == "smape" else metric.upper() + _units(zh, unit)


def plot_ranking(
    result,
    *,
    entity=None,
    target=None,
    group=None,
    models=None,
    mode=None,
    step=None,
    metric="mae",
    top_n=None,
    baseline=True,
    unit="cases",
    ax=None,
    style="paper",
    lang="auto",
    width=None,
    title=None,
    palette=None,
):
    """Rank schemes by mean cell error (equal weight per entity and step).

    The vertical line is the corresponding error of the persisted seasonal
    baseline. All schemes are shown unless a positive top_n is supplied.
    """
    df = _table(result, entity, target, group, models, mode, step)
    table, ref, metric = _metric_table(df, metric, baseline, False)
    table = table.sort_values("value", kind="stable")
    total = len(table)
    if top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, Integral) or top_n < 1:
            raise ValueError("top_n must be a positive integer.")
        table = table.head(top_n)
    colors = scheme_colors(df, palette)
    with axes(
        ax, style=style, lang=lang, width=width, figsize=(7, max(2.6, 1.45 + 0.27 * len(table)))
    ) as (ax, zh):
        if ref is not None:
            ax.axvline(ref, color=COLORS["purple"], lw=1, ls="--", zorder=1)
        names = []
        for y, row in enumerate(table.to_dict("records")):
            names.append(scheme_label(row))
            color = colors[tuple(row[c] for c in SCHEME)]
            ax.scatter(row["value"], y, color=color, s=26, zorder=3)
            _annotate(ax, row["value"], y, f"{row['value']:.2f}")
        ax.set_yticks(range(len(names)), labels=names)
        ax.set_ylim(len(names) - 0.45, -0.55)
        upper = max(float(table.value.max()), ref or 0) or 1
        ax.set_xlim(-upper * 0.025, upper * 1.28)
        ax.grid(axis="x", color=COLORS["blue_grey"], alpha=0.23, linewidth=0.45)
        xlabel = _metric_label(zh, metric, unit)
        if ref is not None:
            xlabel += (
                "   ·   "
                + label(zh, "虚线为季节基线", "Dashed line = seasonal baseline")
                + f" ({ref:.2f})"
            )
        ax.set_xlabel(xlabel)
        n = int(table.n.iloc[0])
        caption = label(
            zh, f"模型排名 · 每个方案 {n} 条预测", f"Model ranking · n = {n} per scheme"
        )
        if total > len(table):
            caption += f"  ({len(table)}/{total})"
        _title(ax, title, caption)
        return ax


def plot_horizon(
    result,
    *,
    entity=None,
    target=None,
    group=None,
    models=None,
    mode=None,
    step=None,
    metric="mae",
    baseline=True,
    unit="cases",
    ax=None,
    style="paper",
    lang="auto",
    width=None,
    title=None,
    palette=None,
):
    """Plot error by forecast step. Each entity carries equal weight per step."""
    df = _table(result, entity, target, group, models, mode, step)
    table, ref, metric = _metric_table(df, metric, baseline, True)
    colors = scheme_colors(df, palette)
    with axes(ax, style=style, lang=lang, width=width, figsize=(7, 3.7)) as (ax, zh):
        if ref is not None:
            ax.plot(
                ref.index,
                ref,
                "^--",
                color=COLORS["purple"],
                ms=4,
                lw=1,
                label=label(zh, "季节基线", "Seasonal baseline"),
            )
        styles = line_styles(df)
        for key, g in table.groupby(SCHEME, sort=False, observed=True):
            g = g.sort_values("step")
            ax.plot(
                g.step,
                g.value,
                color=colors[key],
                lw=1.35,
                marker=styles[key][0],
                ls=styles[key][1],
                ms=4,
                label=scheme_label(g.iloc[0].to_dict()),
            )
        ax.set_xticks(sorted(table.step.unique()))
        if table.value.max() == 0 and (ref is None or ref.max() == 0):
            ax.set_ylim(-0.025, 1)
        else:
            ax.margins(y=0.12)
            ax.set_ylim(bottom=0)
        ax.set_xlabel(label(zh, "预测步长", "Forecast step"))
        ax.set_ylabel(_metric_label(zh, metric, unit))
        nlines = len(ax.lines)
        _title(ax, title, label(zh, "各步预测误差", "Error by forecast step"))
        _legend(ax, nlines)
        return ax


def _paired_gain(df, reference, group):
    """Match by family, estimator, fitting mode and exact forecast key."""
    ref = df[df.group == reference]
    compare = df[df.group != reference]
    if group is not None:
        groups = [group] if pd.api.types.is_scalar(group) else list(group)
        if any(g not in set(compare.group) for g in groups):
            raise ValueError("Select comparison groups distinct from the reference.")
        compare = compare[compare.group.isin(groups)]
    if ref.empty or compare.empty:
        raise ValueError("Choose a reference and at least one comparison group.")
    keys = [c for c in SCHEME if c != "group"] + KEY
    paired = compare.merge(
        ref[keys + ["prediction"]].rename(columns={"prediction": "ref_pred"}),
        on=keys,
        how="inner",
        validate="many_to_one",
    )
    if paired.empty:
        raise ValueError("No paired schemes share model, mode and reference group.")
    paired["gain"] = (paired.actual - paired.ref_pred).abs() - (
        paired.actual - paired.prediction
    ).abs()
    return paired


def _gain_matrix(ax, cells, zh, unit, positive, negative):
    from matplotlib.colors import LinearSegmentedColormap

    ids = cells[SCHEME].drop_duplicates()
    names = [scheme_label(row) for row in ids.to_dict("records")]
    tab = cells.pivot(index=SCHEME, columns="step", values="gain")
    tab = tab.reindex(pd.MultiIndex.from_frame(ids))
    limit = np.abs(tab.to_numpy()).max() or 1
    cmap = LinearSegmentedColormap.from_list("gain", [negative, "white", positive], N=257)
    ax.imshow(
        tab, cmap=cmap, aspect="auto", vmin=-limit, vmax=limit, interpolation="nearest", alpha=0.56
    )
    ax.grid(False)
    ax.set_xticks(range(tab.shape[1]), labels=tab.columns)
    ax.set_yticks(range(len(names)), labels=names)
    ax.set_xlabel(
        label(zh, "预测步长", "Forecast step")
        + "   ·   "
        + label(zh, "MAE 减少量", "MAE reduction")
        + _units(zh, unit)
    )
    for (i, j), v in np.ndenumerate(tab.to_numpy()):
        ax.text(j, i, f"{v:+.3f}", color="black", ha="center", va="center", fontsize="small")


def _gain_dots(ax, values, names, xlabel, positive, negative):
    ax.axvline(0, color="black", lw=0.75)
    for y, value in enumerate(values):
        color = positive if value > 0 else negative if value < 0 else "black"
        ax.plot([0, value], [y, y], color=color, lw=1.6, solid_capstyle="butt")
        ax.scatter(value, y, color=color, marker="o" if value >= 0 else "D", s=23, zorder=3)
        _annotate(ax, value, y, f"{value:+.3f}", value >= 0)
    ax.set_yticks(range(len(names)), labels=names)
    ax.set_ylim(len(names) - 0.45, -0.55)
    ax.margins(x=0.25)
    ax.set_xlabel(xlabel)


def plot_feature_gain(
    result,
    *,
    reference="A",
    group=None,
    entity=None,
    target=None,
    models=None,
    mode=None,
    step=None,
    by="auto",
    unit="cases",
    ax=None,
    style="paper",
    lang="auto",
    width=None,
    title=None,
    palette=None,
):
    """Paired MAE reduction relative to reference. Positive means improvement.

    Compare the same model and fit mode at identical origins. Unpaired models
    are omitted. by='auto' shows steps for one pair, schemes for multiple pairs.
    by='month' requires one pair, one entity and one forecast step.
    """
    if by not in ("auto", "step", "scheme", "month"):
        raise ValueError("by must be auto, step, scheme or month.")
    df = _table(result, entity, target, None, models, mode, step)
    paired = _paired_gain(df, reference, group)
    cells = paired.groupby(SCHEME + ["entity", "step"], as_index=False, observed=True).gain.mean()
    count = len(cells[SCHEME].drop_duplicates())
    if by == "auto":
        by = "step" if count == 1 else "scheme"
    if by == "month" and (count > 1 or cells.entity.nunique() > 1 or cells.step.nunique() > 1):
        raise ValueError("by='month' requires a single comparison, entity and step.")
    rows = count if by == "scheme" or count > 1 else cells.step.nunique()
    positive, negative = COLORS["green"], COLORS["red"]
    if palette is not None:
        colors = color_cycle(palette)
        if isinstance(palette, dict):
            positive, negative = palette.get("gain", positive), palette.get("loss", negative)
        elif len(colors) >= 2:
            positive, negative = colors[:2]
        else:
            raise ValueError("A gain palette needs two colors (improvement, deterioration).")
    with axes(
        ax, style=style, lang=lang, width=width, figsize=(7, max(3.1, rows * 0.29 + 1.25))
    ) as (ax, zh):
        if by == "month":
            paired = paired.sort_values("target_time")
            colors = [positive if value >= 0 else negative for value in paired.gain]
            ax.bar(paired.target_time, paired.gain, color=colors, width=21)
            ax.axhline(0, color="black", lw=0.75)
            _dates(ax)
            ax.set_ylabel(
                label(zh, "绝对误差减少量", "Absolute error reduction") + _units(zh, unit)
            )
        elif by == "step":
            table = cells.groupby(SCHEME + ["step"], as_index=False, observed=True).gain.mean()
            if count > 1:
                _gain_matrix(ax, table, zh, unit, positive, negative)
            else:
                table = table.sort_values("step")
                names = [label(zh, f"第 {s} 步", f"Step {s}") for s in table.step]
                _gain_dots(
                    ax,
                    table.gain,
                    names,
                    label(zh, "MAE 减少量", "MAE reduction") + _units(zh, unit),
                    positive,
                    negative,
                )
        else:
            table = (
                cells.groupby(SCHEME, as_index=False, observed=True)
                .gain.mean()
                .sort_values("gain", ascending=False)
            )
            names = [scheme_label(row) for row in table.to_dict("records")]
            _gain_dots(
                ax,
                table.gain,
                names,
                label(zh, "MAE 减少量", "MAE reduction") + _units(zh, unit),
                positive,
                negative,
            )
        base = (
            f"{paired.group.iloc[0]} vs {reference}"
            if count == 1
            else label(zh, f"与 {reference} 组相比", f"Compared with {reference}")
        )
        caption = base + label(zh, " · 正值表示改善", " · positive = improvement")
        _title(ax, title, caption)
        return ax


def _dates(ax):
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter

    locator = AutoDateLocator(minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))


def plot_scatter(
    result,
    *,
    entity=None,
    target=None,
    group=None,
    models=None,
    mode=None,
    step=None,
    unit="cases",
    ax=None,
    style="paper",
    lang="auto",
    width=None,
    title=None,
    palette=None,
):
    """Compare predicted and observed values on identical axes with a 1:1 line."""
    df = _table(result, entity, target, group, models, mode, step, single=True)
    colors = scheme_colors(df, palette)
    with axes(ax, style=style, lang=lang, width=width, figsize=(4.4, 4.5)) as (ax, zh):
        low, high = (
            df[["actual", "prediction"]].to_numpy().min(),
            df[["actual", "prediction"]].to_numpy().max(),
        )
        padding = (high - low or 1) * 0.075
        limits = (low - padding, high + padding)
        ax.plot(limits, limits, ls="--", lw=0.9, color="black", zorder=1)
        for i, (key, g) in enumerate(df.groupby(SCHEME, sort=False, observed=True)):
            ax.scatter(
                g.actual,
                g.prediction,
                color=colors[key],
                marker="osDvPX"[i % 6],
                s=17,
                alpha=0.75,
                linewidths=0,
                label=scheme_label(g.iloc[0].to_dict()),
            )
        ax.set_xlim(*limits)
        ax.set_ylim(*limits)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(label(zh, "实测值", "Observed") + _units(zh, unit))
        ax.set_ylabel(label(zh, "预测值", "Predicted") + _units(zh, unit))
        _title(ax, title, _scope(df, zh) + f" · n = {len(df.drop_duplicates(KEY))}")
        _legend(ax, len(colors))
        return ax


def plot_residuals(
    result,
    *,
    entity=None,
    target=None,
    group=None,
    models=None,
    mode=None,
    step=None,
    unit="cases",
    ax=None,
    style="paper",
    lang="auto",
    width=None,
    title=None,
    palette=None,
):
    """Plot prediction minus observation on each target date for a single series."""
    df = _table(result, entity, target, group, models, mode, step, single=True)
    colors = scheme_colors(df, palette)
    with axes(ax, style=style, lang=lang, width=width, figsize=(7, 3.6)) as (ax, zh):
        ax.axhline(0, color="black", linewidth=0.75)
        for i, (key, g) in enumerate(df.groupby(SCHEME, sort=False, observed=True)):
            g = g.sort_values("target_time")
            ax.plot(
                g.target_time,
                g.prediction - g.actual,
                color=colors[key],
                ms=3.6,
                lw=1.15,
                marker="osDvPX"[i % 6],
                label=scheme_label(g.iloc[0].to_dict()),
            )
        _dates(ax)
        ax.set_ylabel(label(zh, "预测值 − 实测值", "Forecast − observed") + _units(zh, unit))
        _title(ax, title, _scope(df, zh) + label(zh, " · 残差", " · Residuals"))
        _legend(ax, len(colors))
        return ax


def plot_peak_error(
    result,
    *,
    entity=None,
    target=None,
    group=None,
    models=None,
    mode=None,
    step=None,
    kind="error",
    unit="cases",
    ax=None,
    style="paper",
    lang="auto",
    width=None,
    title=None,
    palette=None,
):
    """Signed error at the observed peak, or timing offset of the predicted peak.

    Ties use the first peak in chronological order. Timing differences are in
    calendar months for monthly data and elapsed days otherwise.
    """
    if kind not in ("error", "timing"):
        raise ValueError("kind must be error or timing.")
    df = _table(result, entity, target, group, models, mode, step, single=True)
    df = df.sort_values("target_time", kind="stable").reset_index(drop=True)
    colors = scheme_colors(df, palette)
    with axes(
        ax, style=style, lang=lang, width=width, figsize=(7, max(2.7, 1.4 + 0.28 * len(colors)))
    ) as (ax, zh):
        if df.actual.max() <= 0 or df.actual.nunique() < 2:
            ax.text(
                0.5,
                0.5,
                label(zh, "该时段没有可区分的正峰值", "No distinct positive peak"),
                transform=ax.transAxes,
                ha="center",
                va="center",
            )
            ax.set_axis_off()
            _title(ax, title, _scope(df, zh))
            return ax
        peak = df.loc[df.actual.idxmax()]
        stamp = peak.target_time
        monthly = df.target_time.dt.is_month_start.all() or df.target_time.dt.is_month_end.all()
        ax.axvline(0, lw=0.8, color="black")
        names = []
        for key, g in df.groupby(SCHEME, sort=False, observed=True):
            y = len(names)
            names.append(scheme_label(g.iloc[0].to_dict()))
            if kind == "timing":
                if g.prediction.nunique() == 1:
                    _annotate(ax, 0, y, label(zh, "恒定预测", "Constant forecast"))
                    continue
                t = g.loc[g.prediction.idxmax(), "target_time"]
                value = (
                    (t.year - stamp.year) * 12 + t.month - stamp.month
                    if monthly
                    else (t - stamp).total_seconds() / 86400
                )
            else:
                value = float(g.loc[g.target_time == stamp, "prediction"].iloc[0] - peak.actual)
            ax.plot([0, value], [y, y], lw=1.45, color=colors[key])
            ax.scatter(value, y, s=21, color=colors[key], zorder=3)
            _annotate(
                ax, value, y, f"{value:+.2f}" if kind == "error" else f"{value:+g}", value >= 0
            )
        ax.set_yticks(range(len(names)), labels=names)
        ax.set_ylim(len(names) - 0.45, -0.55)
        ax.margins(x=0.28)
        if kind == "timing":
            units = label(zh, "月", "months") if monthly else label(zh, "天", "days")
            ax.set_xlabel(
                label(zh, "峰值时间差，正值表示滞后", "Peak timing offset, positive = late")
                + f" ({units})"
            )
        else:
            ax.set_xlabel(
                label(
                    zh,
                    "峰值月预测值 − 实测值" if monthly else "峰值时预测值 − 实测值",
                    "Forecast − observed at peak",
                )
                + _units(zh, unit)
            )
        date = stamp.strftime("%Y-%m" if monthly else "%Y-%m-%d")
        caption = label(
            zh, f"实测峰值 {peak.actual:g} · {date}", f"Observed peak {peak.actual:g} · {date}"
        )
        _title(ax, title, _scope(df, zh) + " · " + caption)
        return ax
