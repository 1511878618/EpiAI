"""Multi-panel summaries and reproducible exports for stored backtests."""

from __future__ import annotations

import json
from pathlib import Path

from ._viz_data import SCHEME, check_pairs, select
from ._viz_style import label, language, panel_labels, savefig, scheme_colors, style_context


def _paired(df, reference):
    return any(
        reference in g.group.values and g.group.nunique() > 1
        for _, g in df.groupby(["family", "model", "mode"], observed=True)
    )


def _subset(df, n):
    keys = df[SCHEME].drop_duplicates().head(n)
    return df.merge(keys, on=SCHEME, how="inner", sort=False, validate="many_to_one")


def plot_evaluation(
    result,
    *,
    entity=None,
    step=1,
    target=None,
    group=None,
    models=None,
    mode=None,
    reference="A",
    unit="cases",
    style="paper",
    lang="auto",
    width="double",
    palette=None,
    figsize=None,
    title=None,
):
    """Return a Figure for a selected entity and up to four matched schemes.

    The first panel shows one lead, the second all leads. The last shows
    paired feature gains if possible, otherwise residuals at the selected lead.
    """
    import matplotlib.pyplot as plt

    from . import viz
    from ._viz_style import _size

    df = select(result, entity=entity, target=target, group=group, models=models, mode=mode)
    if entity is None:
        df = df[df.entity == df.entity.iloc[0]]
    if df.entity.nunique() != 1:
        raise ValueError("Choose one entity for the summary")
    if len(df[SCHEME].drop_duplicates()) > 4:
        raise ValueError("Select up to four schemes using models, group and mode")
    check_pairs(df)
    if step not in df.step.values:
        raise ValueError(f"No data for step {step}")
    with style_context(style, lang) as zh:
        size = _size(figsize or (7.1, 5.9), width if figsize is None else None)
        narrow = size[0] < 6
        if narrow:
            size = (size[0], max(size[1], 9))
        fig = plt.figure(figsize=size, layout="constrained")
        grid = fig.add_gridspec(3, 1) if narrow else fig.add_gridspec(2, 2, height_ratios=[1.06, 1])
        a = fig.add_subplot(grid[0, :])
        b = fig.add_subplot(grid[1, 0])
        c = fig.add_subplot(grid[2, 0] if narrow else grid[1, 1])
        settings = {
            "style": style,
            "lang": lang,
            "palette": scheme_colors(df, palette),
            "unit": unit,
        }
        try:
            viz.plot_predictions(df, step=step, ax=a, **settings)
            viz.plot_horizon(df, ax=b, title=label(zh, "分步误差", "Error by lead"), **settings)
            if b.get_legend() is not None:
                b.get_legend().remove()
            if _paired(df, reference):
                viz.plot_feature_gain(
                    df,
                    reference=reference,
                    ax=c,
                    title=label(zh, "协变量增益", "Feature gain"),
                    **settings,
                )
            else:
                viz.plot_residuals(
                    df, step=step, ax=c, title=label(zh, "预测减实测", "Signed error"), **settings
                )
            panel_labels([a, b, c], x=-0.03, y=1.02)
            if title:
                fig.suptitle(title)
        except Exception:
            plt.close(fig)
            raise
    return fig


def export_figures(
    result,
    directory,
    *,
    preset="single",
    entity=None,
    target=None,
    models=None,
    group=None,
    mode=None,
    step=1,
    reference="A",
    style="paper",
    lang="auto",
    palette=None,
    unit="cases",
    width=None,
    boundary=None,
    region_col="region_id",
    demo=False,
    formats=("pdf", "svg", "png"),
    dpi=600,
):
    """Export graphs, source CSV and a manifest. Return the output directory.

    single: a single area's summary, trajectory and diagnostics.
    comparison: add all-scheme rankings and a peak comparison.
    regional: add regional heatmap and one selected scheme's spatial error.
    Limit line panels to the first four selected schemes, never by test score.
    """
    import matplotlib.pyplot as plt

    from . import viz

    if preset not in ("single", "comparison", "regional"):
        raise ValueError("preset must be single, comparison or regional")
    df = select(result, target=target, group=group, models=models, mode=mode)
    if entity is None:
        entity = df.entity.iloc[0]
    if not (df.entity.eq(entity) & df.step.eq(step)).any():
        raise ValueError("The requested entity or step is missing")
    if preset == "single":
        df = df[df.entity == entity]
    check_pairs(df)
    lines = _subset(df, 4)
    single = _subset(lines, 1)
    options = {"style": style, "lang": lang, "palette": palette, "width": width, "unit": unit}
    if width is None:
        options.pop("width")
    focus = {"entity": entity, "step": step}
    zh = language(lang) == "zh"
    meta = {
        "preset": preset,
        "style": style,
        "lang": language(lang),
        "entity": entity,
        "step": step,
        "target": df.target.iloc[0],
        "unit": unit,
        "reference": reference,
        "line_schemes": lines[SCHEME].drop_duplicates().to_dict("records"),
        "figures": {},
        "skipped": {},
    }
    period = [df.target_time.min().isoformat(), df.target_time.max().isoformat()]
    leads = sorted(map(int, df.step.unique()))
    count = len(df.drop_duplicates(SCHEME))
    meta.update(
        period=period,
        steps=leads,
        entities=int(df.entity.nunique()),
        schemes=count,
        pairs_per_scheme=len(df) // count,
        baseline="baseline" in df,
    )
    dates = " – ".join(period)
    captions = [
        label(
            zh,
            f"目标 {meta['target']}（{unit}），{meta['entities']} 个地区，{count} 种方案。"
            f"目标日期范围 {dates}，提前步数 {leads}，每种方案共 {len(df) // count} 条预测。"
            f"季节基线{'已提供' if meta['baseline'] else '未提供'}。单地曲线使用前 {min(count,4)} 个方案。",
            f"Target {meta['target']} ({unit}), {meta['entities']} regions, {count} schemes. "
            f"Target dates {dates}, leads {leads}, {len(df) // count} records per scheme. "
            f"Seasonal baseline {'available' if meta['baseline'] else 'unavailable'}. "
            f"Single-region curves show the first {min(count,4)} schemes.",
        ),
        "",
    ]
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    df.to_csv(root / "source-data.csv", index=False, encoding="utf-8-sig")

    def render(name, fun, data, desc, **params):
        before = set(plt.get_fignums())
        try:
            obj = fun(data, **options, **params)
            paths = savefig(obj, root / name, formats=formats, dpi=dpi)
            meta["figures"][name] = {"files": [p.name for p in paths], "caption": desc}
            captions.append(f"- {name} — {desc}")
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)

    prefix = label(zh, f"{entity}，第 {step} 步。", f"{entity}, lead {step}. ")
    render(
        "predictions",
        viz.plot_predictions,
        lines,
        prefix
        + label(zh, "按目标日期对齐的观测与预测。", "Observed and predicted by target date."),
        **focus,
    )
    render(
        "evaluation",
        viz.plot_evaluation,
        lines,
        prefix
        + label(
            zh,
            "预测、分步误差和输入对照或残差。",
            "Trajectories, MAE by lead and paired gains or errors.",
        ),
        **focus,
        reference=reference,
    )
    render(
        "horizon",
        viz.plot_horizon,
        lines,
        label(zh, "各提前期的 MAE，地区等权。", "MAE by lead, equal weight per region."),
    )
    render(
        "residuals",
        viz.plot_residuals,
        lines,
        prefix
        + label(
            zh,
            "预测减实测，负值表示低估。",
            "Predicted minus observed. Negative values indicate underprediction.",
        ),
        **focus,
    )
    render(
        "scatter",
        viz.plot_scatter,
        lines,
        prefix
        + label(
            zh,
            "观测值与预测值，虚线表示两者相等。",
            "Observed versus predicted with an identity line.",
        ),
        **focus,
    )
    if _paired(df, reference):
        render(
            "feature_gain",
            viz.plot_feature_gain,
            df,
            label(
                zh,
                f"与 {reference} 组配对，正值表示 MAE 减小。",
                f"Paired with {reference}. Positive values indicate lower MAE.",
            ),
            reference=reference,
        )
    else:
        meta["skipped"]["feature_gain"] = label(
            zh, "缺少同模型配对的输入组。", "No matched input groups."
        )
    if preset != "single":
        render(
            "ranking",
            viz.plot_ranking,
            df,
            label(zh, "地区与步长等权平均 MAE。", "Mean MAE, equal weight per entity and lead."),
        )
        render(
            "peak",
            viz.plot_peak_error,
            lines,
            prefix + label(zh, "观测峰值时的预测偏差。", "Signed error at the observed peak."),
            **focus,
        )
    if preset == "regional":
        render(
            "heatmap",
            viz.plot_heatmap,
            df,
            label(zh, f"第 {step} 步地区 MAE。", f"Region MAE at lead {step}."),
            step=step,
        )
        render(
            "regions",
            viz.plot_map,
            single,
            label(
                zh,
                f"第 {step} 步首个方案的地区 MAE。",
                f"Region MAE for the first selected scheme at lead {step}.",
            ),
            step=step,
            boundary=boundary,
            region_col=region_col,
            demo=demo,
        )
    (root / "captions.md").write_text("\n".join(captions) + "\n", encoding="utf-8")
    (root / "figures.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return root
