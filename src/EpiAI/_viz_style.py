"""Shared publication styles. Nothing changes matplotlib defaults on import."""

from __future__ import annotations

import string
import warnings
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager

COLORS = {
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
PALETTE = tuple(
    COLORS[name]
    for name in (
        "blue",
        "orange",
        "green",
        "purple",
        "red",
        "gold",
        "light_blue",
        "peach",
        "light_green",
        "light_purple",
        "blue_grey",
        "light_red",
        "pale_yellow",
    )
)
_STYLES = {"paper": (8, 9, 1.2), "presentation": (12, 14, 1.9), "report": (10, 11, 1.45)}
_WIDTHS = {"single": 90, "double": 180}


@lru_cache(maxsize=1)
def _fonts():
    names = {x.name for x in font_manager.fontManager.ttflist}
    cjk = next(
        (
            n
            for n in (
                "Microsoft YaHei",
                "PingFang SC",
                "Noto Sans CJK SC",
                "Source Han Sans SC",
                "WenQuanYi Zen Hei",
                "SimHei",
                "Noto Sans CJK JP",
                "Noto Sans SC",
                "Arial Unicode MS",
            )
            if n in names
        ),
        None,
    )
    return cjk, "DejaVu Sans"


def language(lang="auto"):
    """Return 'zh' when a supported CJK font is available, otherwise 'en'."""
    if lang not in {"auto", "zh", "en"}:
        raise ValueError("lang must be 'auto', 'zh' or 'en'")
    if lang == "zh" and not _fonts()[0]:
        warnings.warn("No supported Chinese font found. Using English labels.", stacklevel=2)
    return "zh" if lang != "en" and _fonts()[0] else "en"


def label(zh, chinese, english):
    return chinese if zh else english


def color_cycle(palette=None):
    """Resolve a sequence of colors or a model-to-color mapping."""
    if palette is None:
        return list(PALETTE)
    if isinstance(palette, dict):
        palette = list(palette.values())
    colors = [palette] if isinstance(palette, str) else list(palette)
    if not colors or not all(mpl.colors.is_color_like(c) for c in colors):
        raise ValueError("palette must provide valid matplotlib colors")
    return colors


def scheme_colors(df, palette=None):
    """Assign stable colors to comparable schemes, with explicit overrides."""
    from .results import SCHEME

    cycle = color_cycle(palette)
    keys = list(df[SCHEME].drop_duplicates().itertuples(index=False, name=None))
    models = list(dict.fromkeys(k[1] for k in keys))
    groups = list(dict.fromkeys(k[2] for k in keys))
    paired = len(models) == 1 and len(groups) > 1
    known = {
        "rf": "blue",
        "xgb": "orange",
        "lgbm": "green",
        "svr": "blue_grey",
        "lstm": "red",
        "tcn": "gold",
        "dlinear": "light_blue",
        "ets": "peach",
        "chronos_21m": "light_green",
        "moirai_14m": "light_purple",
    }
    if palette is None and "baseline" in df and len(keys) < len(cycle):
        cycle.remove(COLORS["purple"])
    mapping = {}
    for i, key in enumerate(keys):
        _, name, group, _ = key
        slot = i
        if palette is None:
            if paired or (
                group in ("A", "B", "C", "cases", "weather", "cases_only", "with_extra")
                and len(keys) == 1
            ):
                slot = {
                    "A": 1,
                    "cases": 1,
                    "cases_only": 1,
                    "B": 0,
                    "weather": 0,
                    "with_extra": 0,
                    "C": 2,
                }.get(group, i)
            elif len(models) > 1:
                role = known.get(str(name).lower())
                if role:
                    slot = cycle.index(COLORS[role])
        color = cycle[slot % len(cycle)]
        if palette is None and len(keys) <= len(cycle) and color in mapping.values():
            color = next(c for c in cycle if c not in mapping.values())
        if isinstance(palette, dict):
            color = palette.get(
                key, palette.get(name, palette.get(group, PALETTE[i % len(PALETTE)]))
            )
        mapping[key] = color
    return mapping


def line_styles(df):
    """Match markers and line styles across time series and lead-time panels."""
    from .results import SCHEME

    keys = list(df[SCHEME].drop_duplicates().itertuples(index=False, name=None))
    styles = [("s", "-"), ("D", "--"), ("v", "-."), ("P", ":")]
    role = {"A": 1, "cases": 1, "cases_only": 1, "B": 0, "weather": 0, "with_extra": 0, "C": 2}
    paired = len({k[1] for k in keys}) == 1 and len({k[2] for k in keys}) == len(keys)
    return {key: styles[role.get(key[2], i % 4) if paired else i % 4] for i, key in enumerate(keys)}


def _size(figsize, width):
    w, h = figsize or (180 / 25.4, 3.6)
    if width is not None:
        mm = _WIDTHS.get(width, width)
        if not isinstance(mm, (float, int)) or mm <= 0:
            raise ValueError("width must be 'single', 'double' or a positive width in mm")
        h = h * max(0.72, mm / 25.4 / w)
        w = mm / 25.4
    return w, h


@contextmanager
def style_context(style="paper", lang="auto", *, palette=None):
    """Apply one EpiAI style to a block of custom matplotlib code."""
    if style not in _STYLES:
        raise ValueError(f"Choose a style from {list(_STYLES)}")
    font, title, line = _STYLES[style]
    zh = language(lang) == "zh"
    cjk, latin = _fonts()
    family = [cjk, latin] if zh else [latin, cjk]
    opts = {
        "font.family": list(dict.fromkeys([x for x in family if x] + ["DejaVu Sans"])),
        "font.size": font,
        "axes.labelsize": font,
        "axes.titlesize": title,
        "axes.titleweight": "normal" if cjk else "bold",
        "axes.titlepad": 8,
        "legend.fontsize": font - 0.5,
        "xtick.labelsize": font - 0.5,
        "ytick.labelsize": font - 0.5,
        "axes.prop_cycle": mpl.cycler(color=color_cycle(palette)),
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "text.color": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.axisbelow": True,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.unicode_minus": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": COLORS["blue_grey"],
        "grid.alpha": 0.23,
        "grid.linewidth": 0.45,
        "legend.frameon": False,
        "lines.linewidth": line,
        "lines.markersize": font * 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    with mpl.rc_context(opts):
        yield zh


def subplots(*args, style="paper", lang="auto", width=None, palette=None, **kwargs):
    """Like pyplot.subplots with a local style and optional physical width in mm."""
    import matplotlib.pyplot as plt

    size = kwargs.pop("figsize", None)
    if size is None:
        rows = args[0] if args else kwargs.get("nrows", 1)
        size = (180 / 25.4, 3.6 * rows) if style != "presentation" else (10, 5 * rows)
    if not {"constrained_layout", "tight_layout", "layout"}.intersection(kwargs):
        kwargs["layout"] = "constrained"
    with style_context(style, lang, palette=palette):
        return plt.subplots(*args, figsize=_size(size, width), **kwargs)


@contextmanager
def axes(ax, *, style="paper", lang="auto", width=None, figsize=None, dpi=None):
    """Create or reuse an Axes and restore rcParams even on error."""
    import matplotlib.pyplot as plt

    with style_context(style, lang) as zh:
        owned = ax is None
        if owned:
            if style == "presentation" and width is None:
                width = 254
            _, ax = plt.subplots(figsize=_size(figsize, width), layout="constrained", dpi=dpi)
        else:
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_axisbelow(True)
            for artist in (
                ax.title,
                ax.xaxis.label,
                ax.yaxis.label,
                *ax.get_xticklabels(),
                *ax.get_yticklabels(),
            ):
                artist.set_fontfamily(mpl.rcParams["font.family"])
            ax.title.set_fontsize(mpl.rcParams["axes.titlesize"])
            ax.title.set_weight(mpl.rcParams["axes.titleweight"])
            for axis in (ax.xaxis, ax.yaxis):
                axis.label.set_fontsize(mpl.rcParams["axes.labelsize"])
            ax.tick_params(labelsize=mpl.rcParams["xtick.labelsize"])
        try:
            yield ax, zh
        except Exception:
            if owned:
                plt.close(ax.figure)
            raise


def panel_labels(axes, labels=None, *, x=-0.12, y=1.04):
    """Add a, b, c … to an array of Axes and return the text artists."""
    panels = np.asarray(axes, dtype=object).ravel()
    letters = string.ascii_lowercase[: len(panels)] if labels is None else list(labels)
    if len(letters) != len(panels):
        raise ValueError("Provide one label per panel")
    return [
        a.text(
            x,
            y,
            letter,
            transform=a.transAxes,
            weight="bold",
            fontfamily="DejaVu Sans",
            fontsize=11,
            ha="left",
            va="bottom",
            clip_on=False,
        )
        for a, letter in zip(panels, letters, strict=False)
    ]


def savefig(obj, path, *, formats=None, dpi=600, **kwargs):
    """Write one named file, or PDF, SVG and PNG for a path without a suffix.

    Returns a list of Paths. PDF fonts are embedded and SVG text stays editable.
    """
    from matplotlib.figure import Figure

    fig = obj if isinstance(obj, Figure) else obj.get_figure()
    path = Path(path)
    allowed = {"pdf", "svg", "png", "tif", "tiff", "jpg", "jpeg"}
    ext = path.suffix.lower().lstrip(".")
    if ext in allowed:
        if formats is not None:
            raise ValueError("Use a suffix or formats, not both")
        paths = [path]
    else:
        if formats is None:
            if ext:
                raise ValueError(f"Unsupported format {ext!r}")
            formats = ("pdf", "svg", "png")
        fmt = [formats] if isinstance(formats, str) else list(formats)
        if not fmt or not set(fmt).issubset(allowed):
            raise ValueError(f"Choose file formats from {sorted(allowed)}")
        paths = [path.parent / f"{path.name}.{suffix}" for suffix in dict.fromkeys(fmt)]
    path.parent.mkdir(parents=True, exist_ok=True)
    # Labels added outside subplots() inherit the caller's default family.
    # Repair only CJK text when its family lacks a CJK fallback.
    from matplotlib.text import Text

    cjk = _fonts()[0]
    if cjk:
        for text in fig.findobj(Text):
            if (
                any("\u3000" <= ch <= "\u9fff" for ch in text.get_text())
                and cjk not in text.get_fontfamily()
            ):
                text.set_fontfamily([cjk, "DejaVu Sans"])
    with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
        for dest in paths:
            fig.savefig(dest, dpi=dpi, **kwargs)
    return paths
