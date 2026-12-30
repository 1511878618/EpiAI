"""Regional and training diagnostics shared by EpiAI.viz and BacktestResult."""

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from ._viz_data import SCHEME, scheme_label, scores, select
from ._viz_style import COLORS, axes, color_cycle, label


def _history(source, key, model, group, mode, entity):
    if hasattr(source, "histories"):
        histories = source.histories
        keys = [
            k
            for k in histories
            if (key is None or k == key)
            and all(
                want is None or want == value
                for want, value in zip((model, group, mode, entity), k, strict=False)
            )
        ]
        if len(keys) != 1:
            raise ValueError(
                "Select one training history with key=(model, group, mode, entity). "
                f"Available keys: {list(histories)[:8]}. "
                "Only in-memory runs with recorded losses provide histories."
            )
        key = keys[0]
        source = histories[key]
    elif hasattr(source, "history"):
        source = source.history
    if not isinstance(source, (pd.DataFrame, Mapping)):
        raise ValueError(
            "No training losses. Pass a history table or a fitted model's TrainResult."
        )
    frame = pd.DataFrame(source).copy()
    if frame.empty or "train_loss" not in frame:
        raise ValueError("Training history must contain train_loss.")
    if "epoch" in frame:
        epochs = frame.epoch.to_numpy(dtype=float)
    elif frame.index.name == "epoch":
        epochs = frame.index.to_numpy(dtype=float)
    else:
        epochs = np.arange(1, len(frame) + 1)
    if not np.isfinite(epochs).all() or (np.diff(epochs) <= 0).any():
        raise ValueError("Epochs must be finite and strictly increasing.")
    losses = {}
    for column in ("train_loss", "val_loss"):
        if column not in frame:
            continue
        values = frame[column].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any() or (column == "train_loss" and np.isnan(values).all()):
            raise ValueError(f"Invalid values in {column}")
        if not np.isnan(values).all():
            losses[column] = values
    return key, epochs, losses


def plot_learning_curve(
    history,
    *,
    key=None,
    model=None,
    group=None,
    mode=None,
    entity=None,
    ax=None,
    style="paper",
    lang="auto",
    width=None,
    title=None,
    palette=None,
):
    """Plot training and available validation losses, marking the earliest minimum.

    Accept a TrainResult, a mapping or a DataFrame with train_loss, optional
    val_loss and epoch, or a live BacktestResult. Select a backtest history
    with key=(model, group, mode, entity), using None for a pooled entity.
    Missing validation points remain gaps. No validation curve is imputed.
    """
    from matplotlib.ticker import MaxNLocator

    key, epochs, losses = _history(history, key, model, group, mode, entity)
    cycle = color_cycle(palette)
    with axes(ax, style=style, lang=lang, width=width, figsize=(6, 3.2)) as (ax, zh):
        labels = [label(zh, "训练", "Training"), label(zh, "验证", "Validation")]
        for i, values in enumerate(losses.values()):
            ax.plot(
                epochs,
                values,
                ("-", "--")[i],
                color=cycle[i % len(cycle)],
                marker=("o", "s")[i] if len(epochs) < 40 else None,
                markersize=3,
                label=labels[i],
            )
        if "val_loss" in losses:
            v = losses["val_loss"]
            k = np.nanargmin(v)
            ax.scatter(
                epochs[k],
                v[k],
                s=43,
                marker="D",
                zorder=4,
                edgecolor="black",
                linewidth=0.65,
                facecolor=cycle[2 % len(cycle)] if palette else COLORS["gold"],
                label=label(zh, f"验证最优轮次 {epochs[k]:g}", f"Best validation at {epochs[k]:g}"),
            )
        if title is None:
            title = label(zh, "训练与验证损失" if len(losses) > 1 else "训练损失", "Loss by epoch")
            if key is not None:
                title += " · " + " / ".join(str(v) for v in key if v is not None)
        ax.set(title=title, xlabel=label(zh, "训练轮次", "Epoch"), ylabel=label(zh, "损失", "Loss"))
        if len(epochs) <= 6:
            ax.set_xticks(epochs)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        ax.legend(frameon=False)
        return ax


def _metric_label(metric, unit, zh):
    name = {
        "mae": "MAE",
        "rmse": "RMSE",
        "smape": "sMAPE",
        "r": "Pearson r",
        "baseline_mae": label(zh, "基线 MAE", "Baseline MAE"),
        "prediction": label(zh, "预测值", "Prediction"),
        "gain": label(zh, "MAE 减少量", "MAE reduction"),
        "gain_pct": label(zh, "MAE 降幅", "MAE reduction"),
    }
    if metric not in name:
        raise ValueError(f"Unknown metric {metric!r}. Choose from {list(name)}")
    if metric in ("smape", "gain_pct"):
        unit = "%"
    elif metric == "r":
        unit = None
    elif unit == "cases":
        unit = label(zh, "例", "cases")
    return name[metric] + (f" ({unit})" if unit else "")


def _scale(values, metric, palette):
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    finite = np.asarray(values)[np.isfinite(values)]
    limit = np.max(np.abs(finite)) if finite.size else 0
    if metric in ("gain", "gain_pct", "r") or (finite < 0).any():
        high = 1 if metric == "r" else (limit or 1)
        norm = Normalize(-high, high)
        ramp = [COLORS["red"], "#ffffff", COLORS["green"]]
    else:
        norm = Normalize(0, limit or 1)
        ramp = ["#f4f9fc", COLORS["light_blue"], COLORS["blue"]]
    if palette is not None:
        ramp = list(color_cycle(palette))
        if len(ramp) == 1:
            ramp.insert(0, "#ffffff")
    cmap = LinearSegmentedColormap.from_list("epiai_region", ramp)
    cmap.set_bad("#e5e5e5")
    return cmap, norm, limit


def _text_color(rgba):
    r, g, b = rgba[:3]
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.52 else "white"


def _colorbar(ax, artist, metric, limit, caption):
    bar = ax.figure.colorbar(artist, ax=ax, shrink=0.83, pad=0.035)
    bar.set_label(caption)
    if limit == 0 and metric != "r":
        bar.set_ticks([0])


def _require_one(df):
    schemes = df[SCHEME].drop_duplicates()
    if len(schemes) != 1:
        raise ValueError("Select one scheme with models=[...], group=... and mode=....")
    return scheme_label(schemes.iloc[0].to_dict())


def _regional_scores(df, metric):
    table = scores(df)
    if metric not in table or metric in SCHEME + ["entity", "step", "target", "n"]:
        raise ValueError(
            f"Unavailable metric {metric!r}. Check the metric name and seasonal baseline."
        )
    return table


def plot_heatmap(
    result,
    *,
    entity=None,
    target=None,
    group=None,
    models=None,
    mode=None,
    step=None,
    metric="mae",
    rows="auto",
    columns="scheme",
    annotate=None,
    unit=None,
    ax=None,
    style="paper",
    lang="auto",
    width=None,
    title=None,
    palette=None,
):
    """Show entity × scheme, entity × step, or scheme × step scores.

    With columns='step', a single selected entity gives scheme rows. For
    several entities select one scheme, or request rows='scheme' to average
    entities equally. With columns='scheme' each lead has equal weight.
    Empty cells are masked. Pass annotate=True for labels on dense grids.
    """
    df = select(
        result, entity=entity, target=target, group=group, models=models, mode=mode, step=step
    )
    if rows == "auto":
        rows = "scheme" if columns == "step" and df.entity.nunique() == 1 else "entity"
    if (rows, columns) not in (("entity", "scheme"), ("entity", "step"), ("scheme", "step")):
        raise ValueError("Use entity × scheme, entity × step or scheme × step.")
    metric = metric.lower()
    table = _regional_scores(df, metric)
    subtitle = ""
    if (rows, columns) == ("entity", "step"):
        subtitle = _require_one(df)
    else:
        keys = table[SCHEME].drop_duplicates().copy()
        keys["scheme"] = [scheme_label(row) for row in keys.to_dict("records")]
        if not keys.scheme.is_unique:
            keys["scheme"] = keys[SCHEME].astype(str).agg(" / ".join, axis=1)
        table = table.merge(keys, how="left", on=SCHEME, validate="many_to_one")
    mat = table.groupby([rows, columns], observed=True)[metric].mean().unstack()
    values = mat.to_numpy(dtype=float)
    cmap, norm, limit = _scale(values, metric, palette)
    nr, nc = values.shape
    if annotate is None:
        annotate = nr * nc <= 140 and nc <= 10
    with axes(
        ax,
        style=style,
        lang=lang,
        width=width,
        figsize=(max(5, nc * 0.62 + 2), max(2.5, nr * 0.25 + 1.45)),
    ) as (ax, zh):
        caption = _metric_label(metric, unit, zh)
        im = ax.imshow(
            np.ma.masked_invalid(values),
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
        )
        ax.grid(False)
        ax.set_yticks(range(nr), [str(v) for v in mat.index])
        rotate = columns == "scheme" and (nc > 4 or max(map(len, mat.columns)) > 10)
        ax.set_xticks(
            range(nc),
            [str(v) for v in mat.columns],
            rotation=40 if rotate else 0,
            ha="right" if rotate else "center",
        )
        if annotate:
            for pos, v in np.ndenumerate(values):
                ax.text(
                    pos[1],
                    pos[0],
                    f"{v:.2f}" if np.isfinite(v) else "—",
                    ha="center",
                    va="center",
                    color=_text_color(cmap(norm(v))),
                    fontsize="small",
                )
        if title is None:
            title = label(
                zh,
                "分地区比较" if rows == "entity" else "模型比较",
                "Regional comparison" if rows == "entity" else "Model comparison",
            )
            if subtitle:
                title += " · " + subtitle
            if step is not None:
                title += label(zh, f" · 第 {step} 步", f" · Step {step}")
        if columns == "step":
            ax.set_xlabel(label(zh, "预测步长", "Forecast step"))
        ax.set_title(title)
        _colorbar(ax, im, metric, limit, caption)
        return ax


def _ring(points, outer):
    """检查闭环。外环和内环采用相反的绕行方向，内环才会留空。"""
    xy = [(float(p[0]), float(p[1])) for p in points]
    if len(xy) < 4 or xy[0] != xy[-1] or not all(np.isfinite(v) for p in xy for v in p):
        raise ValueError("每个环至少需要四个有效坐标点，且首尾相同")
    area2 = sum(a * d - b * c for (a, b), (c, d) in zip(xy, xy[1:], strict=False))
    if not area2:
        raise ValueError("发现面积为零的环，请核对边界文件")
    return xy if (area2 > 0) == outer else xy[::-1]


def _label_position(rings):
    """横线与各环的交点依次配对，取最宽的一段，避免把标签放进洞中。"""
    ys = [p[1] for p in rings[0]]
    low, high = min(ys), max(ys)
    best = (0, None)
    for fraction in (0.5, 0.35, 0.65, 0.2, 0.8):
        y = low + fraction * (high - low)
        xs = sorted(
            x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            for ring in rings
            for (x1, y1), (x2, y2) in zip(ring, ring[1:], strict=False)
            if (y1 > y) != (y2 > y)
        )
        for left, right in zip(xs[::2], xs[1::2], strict=False):
            if right - left > best[0]:
                best = (right - left, ((left + right) / 2, y))
    return best


def _boundaries(boundary, region_col, demo):
    if isinstance(boundary, Mapping):
        data = boundary
    else:
        data = json.loads(Path(boundary).read_text(encoding="utf-8-sig"))
    if (
        not isinstance(data, Mapping)
        or data.get("type") != "FeatureCollection"
        or not isinstance(data.get("features"), list)
        or not data["features"]
    ):
        raise ValueError("Expected a non-empty GeoJSON FeatureCollection.")
    if data.get("epiai_demo") and not demo:
        raise ValueError("Synthetic boundaries require demo=True.")
    shapes = {}
    for feat in data["features"]:
        if (
            not isinstance(feat, Mapping)
            or feat.get("type") != "Feature"
            or not isinstance(feat.get("properties"), Mapping)
            or not isinstance(feat.get("geometry"), Mapping)
        ):
            raise ValueError("Each GeoJSON feature needs properties and a geometry.")
        code = feat["properties"].get(region_col)
        if not isinstance(code, str) or not code.strip() or code in shapes:
            raise ValueError(
                f"Missing, non-text or duplicate {region_col}: {code!r}. Preserve leading zeros."
            )
        geom = feat["geometry"]
        kind = geom.get("type")
        coords = geom.get("coordinates")
        if (
            kind not in ("Polygon", "MultiPolygon")
            or not isinstance(coords, (list, tuple))
            or not coords
        ):
            raise ValueError(f"{code}: expected a Polygon or MultiPolygon.")
        polygons = [coords] if kind == "Polygon" else coords
        shapes[code] = []
        for polygon in polygons:
            if not polygon:
                raise ValueError(f"Empty polygon for {code}")
            try:
                rings = [_ring(points, i == 0) for i, points in enumerate(polygon)]
            except (TypeError, ValueError, IndexError) as exc:
                raise ValueError(f"Invalid polygon for {code}: {exc}") from exc
            shapes[code].append(rings)
    return shapes


def _draw_shapes(ax, values, shapes, scale, annotate):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath

    for code, polygons in shapes.items():
        v = values.get(code, np.nan)
        color = scale.to_rgba(v) if np.isfinite(v) else scale.cmap.get_bad()
        position, width = None, 0
        for rings in polygons:
            shape = MplPath.make_compound_path(*(MplPath(r, closed=True) for r in rings))
            ax.add_patch(PathPatch(shape, facecolor=color, edgecolor="#5a5a5a", lw=0.55))
            if annotate and np.isfinite(v):
                w, point = _label_position(rings)
                if w > width:
                    position, width = point, w
        if position is not None:
            ax.text(
                *position,
                code,
                ha="center",
                va="center",
                fontsize="small",
                color=_text_color(color),
            )
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_axis_off()


def plot_map(
    result,
    boundary=None,
    *,
    entity=None,
    target=None,
    group=None,
    models=None,
    mode=None,
    step=None,
    metric="mae",
    region_col="region_id",
    demo=False,
    target_time=None,
    annotate=None,
    unit=None,
    ax=None,
    style="paper",
    lang="auto",
    width=None,
    title=None,
    palette=None,
):
    """Plot a GeoJSON choropleth, or regional dots when no boundary is available.

    Select one scheme. Metrics average available step scores equally. Set
    metric='prediction' to draw one step (first by default) for the latest
    common target date, or specify target_time. Dates and region codes match
    exactly. Pass a GeoJSON path or mapping with text identifiers in
    properties[region_col]. Unselected shapes are grey. Coordinates are drawn
    as supplied, without reprojection. Synthetic tiles require demo=True.
    """
    from matplotlib.cm import ScalarMappable

    df = select(
        result, entity=entity, target=target, group=group, models=models, mode=mode, step=step
    )
    name = _require_one(df)
    metric = metric.lower()
    if metric == "prediction":
        if step is not None and df.step.nunique() != 1:
            raise ValueError("Select one forecast step for a prediction map.")
        step = df.step.min()
        d = df.loc[df.step.eq(step)]
        if target_time is None:
            counts = d.groupby("target_time", observed=True).entity.nunique()
            common = counts[counts == df.entity.nunique()].index
            if common.empty:
                raise ValueError("No common target date. Select a target_time or fewer entities.")
            target_time = common.max()
        target_time = pd.Timestamp(target_time)
        chosen = d.loc[d.target_time.eq(target_time)]
        if chosen.empty or chosen.entity.duplicated().any():
            raise ValueError("Expected one prediction per entity for this step and target_time.")
        values = chosen.set_index("entity").prediction.reindex(df.entity.unique())
    else:
        if target_time is not None:
            raise ValueError("target_time applies only to metric='prediction'.")
        table = _regional_scores(df, metric)
        values = table.groupby("entity", observed=True)[metric].mean()
    values.index = values.index.astype(str)
    if not values.index.is_unique:
        raise ValueError("Entity identifiers must remain distinct when converted to text.")
    shapes = None
    if boundary is not None:
        shapes = _boundaries(boundary, region_col, demo)
        missing = set(values.index) - set(shapes)
        if missing:
            raise ValueError(f"Missing boundaries for {sorted(missing)[:10]}. Check text codes.")
    height = 4 if shapes else max(2.7, 1.3 + 0.25 * len(values))
    with axes(ax, style=style, lang=lang, width=width, figsize=(5.5, height)) as (ax, zh):
        caption = _metric_label(metric, unit, zh)
        if title is None:
            title = name
            if step is not None:
                title += label(zh, f" · 第 {step} 步", f" · Step {step}")
            if target_time is not None:
                title += f" · {target_time:%Y-%m-%d}"
        notes = []
        if shapes is None:
            notes.append(label(zh, "未提供边界，按地区列出", "Regional values without boundaries"))
            v = values.sort_values(ascending=False)
            ax.scatter(v, range(len(v)), color=color_cycle(palette)[0], s=24)
            ax.set_yticks(range(len(v)), v.index)
            ax.invert_yaxis()
            ax.set_xlabel(caption)
            for i in np.flatnonzero(v.isna()):
                ax.text(0.5, i, "—", transform=ax.get_yaxis_transform(), ha="center")
        else:
            cmap, norm, limit = _scale(values.to_numpy(dtype=float), metric, palette)
            scale = ScalarMappable(norm=norm, cmap=cmap)
            _draw_shapes(
                ax, values, shapes, scale, len(shapes) <= 15 if annotate is None else annotate
            )
            _colorbar(ax, scale, metric, limit, caption)
            if demo:
                notes.append(
                    label(zh, "合成方块，无地理含义", "Synthetic tiles, not geographic boundaries")
                )
            if len(shapes) > len(values) or values.isna().any():
                notes.append(label(zh, "灰色表示无数据", "Grey indicates no data"))
        if notes:
            ax.annotate(
                " · ".join(notes),
                (0.5, 0),
                xycoords="axes fraction",
                xytext=(0, -4 if shapes else -34),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize="small",
            )
        ax.set_title(title)
        return ax
