"""Turn the existing offline reader, atlas and example into linked Pages views.

Only touch the navigation, resource URLs and styles. In particular, never
round-trip notebook source or the reader's copy scripts through an HTML parser.
"""

from __future__ import annotations

import base64
import re
import struct
from hashlib import sha256
from html import escape
from pathlib import Path
from urllib.parse import quote


def nav_css() -> str:
    return Path(__file__).with_name("navigation.css").read_text(encoding="utf8")


_LEARN_CSS = """
@media screen{
  :root{--ink:#172d39;--muted:#526777;--teal:#006b60;--contrast:#044c45;
    --rule:#dde5e9;--inline:#eff5f7;--paper:#fff;--stripe:#f6f8fa;--tint:#e6f5f1;
    --faint:#f6f9fa;--surface:#112735;color-scheme:light}
  .js .ep-bar #print-page{display:inline-block}
  .shell{width:min(94%,1440px)}
  #contents{padding:0 15px 15px 0;scroll-margin:0}
  #contents .side-label{font-size:13px;margin:2px 8px 7px;letter-spacing:.02em}
  #contents a{font-size:14px;line-height:1.55;padding:6px 8px}
  #contents a b{flex-basis:34px}
  #contents .entries{padding:3px 0}
  #contents .entries .side-label{padding:0 0 4px}
  #contents .sec{margin-top:14px}
  .js .chapter-search{display:flex;align-items:center;gap:4px;position:sticky;top:0;
    background:var(--paper);padding:8px 10px;border-radius:6px;border:1px solid #cbd6dd;margin-bottom:9px}
  .chapter-search input{border:0;min-width:0;flex:1;font:inherit;font-size:14px;line-height:1.6;color:var(--ink)}
  .chapter-search kbd{font:13px/1.5 Consolas,monospace;padding:0 6px;background:var(--faint);
    border:1px solid var(--rule);border-radius:4px;color:var(--muted)}
  #no-chapter{font-size:14px}
  .js article+article{margin-top:0;padding-top:0;border:0;scroll-margin-top:0}
  .eyebrow{font-size:14px;font-weight:600;letter-spacing:.02em}
  .eyebrow::before{display:none}
  .ep-bar .ep-row{overflow:visible}
  h2{padding-top:1px}
  #outline a{line-height:1.55}
  #outline .side-label{font-size:14px;letter-spacing:.02em}
  .ep-downloads a{color:var(--teal);text-decoration:none}
  .ep-downloads a:hover{text-decoration:underline}
  #syllabus td a{font-weight:550}
  #syllabus table:has(a[href^="#lesson"]) td:first-child{min-width:12em;width:28%}
  #syllabus table:has(a[href^="#lesson"]) td:last-child{width:23%}
  .lesson-setup{background:#f6f9fa}
}
.chapter-search{display:none}
.filename small{display:block;color:var(--muted);font-size:13px;line-height:1.7;margin:8px 0 0;overflow-wrap:anywhere}
.filename small code{font-size:inherit;white-space:normal}
#no-chapter button{color:var(--teal);background:transparent;border:none;text-decoration:underline;cursor:pointer}
@media(max-width:600px){
  .js .ep-bar #print-page{display:none}
  .ep-downloads{gap:7px 15px}
  .filename small{font-size:12px}
}
@media(min-width:951px){
  .layout{grid-template-columns:228px minmax(0,1fr);padding-top:32px;
    column-gap:clamp(30px,3.5vw,56px)}
  #contents{display:flex;flex-direction:column;border-right:1px solid var(--rule);top:calc(var(--mast) + 1px);
    max-height:calc(100vh - var(--mast) - 1px);padding:28px 14px 12px 0}
  #contents .entries{min-height:0;overflow:auto;scrollbar-width:thin}
  #contents .chapter-search{flex:none}
}
@media(min-width:1231px){
  .layout{grid-template-columns:228px minmax(0,1fr) clamp(170px,14vw,212px)}
}
@media(max-width:950px){
  #contents{padding-right:0}
  #contents .entries{display:block}
  .shell{width:min(92%,860px)}
}
@media print{.js .chapter-search{display:none!important}}
.ep-bar .progress{height:2px;background:#21709e}
.filename{display:flex;align-items:center;flex-wrap:wrap;gap:6px 20px}
.filename code{overflow-wrap:anywhere}
.ep-downloads{display:flex;flex-wrap:wrap;gap:14px;font-size:13px}
.ep-downloads a:first-child{font-weight:650}
.ep-downloads a{white-space:nowrap}
"""

_GALLERY_CSS = """
html{scroll-padding-top:calc(var(--mast) + 52px)}
:root{--ink:#172d39;--text:#405564;--mute:#526777;--blue:#006b60;--line:#dce4e9;--wash:#f7f9fa}
.stripe{display:none}
.hero.wrap{padding:38px 0 25px;gap:5%;align-items:center}
.hero h1{font-size:clamp(30px,3vw,38px);font-weight:710;letter-spacing:-.025em}
.hero .eyebrow{letter-spacing:.02em}
h2{font-size:clamp(21px,2vw,25px)}
section.wrap{padding-block:36px}
.actions a{text-decoration:none;font-size:14px}
.actions .primary{background:#006b60;color:white;border-radius:7px}
.card{border-radius:7px}
.band{border-block:1px solid var(--line)}
.code{background:#112735}
.ep-bar .ep-local a{font-weight:500}
.ep-bar .ep-local a:hover{color:#006b60}

.ep-bar .ep-local{display:flex;justify-content:center;align-items:center;overflow:visible;
  height:36px;gap:26px;font-size:13px;background:#f3f8fa}
.heroart img,figure img{height:auto}
.head .up{flex:none}
.split>*,.hero>*,.head .meta{min-width:0}
@media(max-width:720px){
  .ep-bar .ep-local{gap:4vw;font-size:12px}
  .split{grid-template-columns:minmax(0,1fr)}
  .index{grid-template-columns:repeat(2,minmax(0,1fr))}
  .code .bar{flex-wrap:wrap}
  .head{align-items:flex-start}
}
"""

_REPORT_CSS = """
body{margin:0;background:white;color:#253f4c;line-height:1.85}
.ep-bar{box-sizing:border-box}
main{max-width:1000px;padding:clamp(23px,4vw,44px) 4vw;overflow-wrap:anywhere}
main header{background:#fff;border-bottom:1px solid #dce4e9;color:#172d39}
main header small{font-weight:600;font-size:14px;color:#006b60}
main header h1{font-size:clamp(30px,3vw,38px)}
main header p{margin:8px 0}
main img{height:auto}
main section h2{font-size:21px;line-height:1.5}
main td,main th{font-variant-numeric:tabular-nums}
main th{background:#ecf5f4}
main .ep-return a{color:#006b60}

main header{padding:0 0 24px}
main h1{line-height:1.36;margin:10px 0 20px}
main header p:last-child{margin-bottom:0}
main section{border-radius:10px;border:1px solid #dbe6e8;padding:clamp(12px,3vw,28px)}
main section h2{margin:0 0 1em}
main section p{margin:1em 0 0}
main section div{overflow-x:auto}
.ep-return{display:flex;flex-wrap:wrap;gap:12px 24px}
.ep-return a{color:#17668e;font-weight:600;text-underline-offset:4px}
@media print{main{padding:0}main header{background:#fff;color:#12353d}
  main section div{overflow:visible}td,th{font-size:9pt;padding:3px}}
"""


def navigation(page: str, local: str = "") -> str:
    links = [
        ("learn", {"home": "#courses", "learn": "#contents"}.get(page, "./#courses"), "课程目录"),
        ("models", "learn.html#models", "模型索引"),
        ("gallery", "#index" if page == "gallery" else "gallery.html", "科研图册"),
        ("report", "#report" if page == "report" else "report.html", "示例报告"),
    ]
    items = []
    for key, href, text in links:
        active = (
            ' aria-current="page"' if key == page or (key == "learn" and page == "home") else ""
        )
        items.append(f'<a href="{href}"{active}>{text}</a>')
    reader = page == "learn"
    tool = {
        "home": "",
        "learn": '<button id="print-page" class="ep-tool" type="button">打印</button>',
        "gallery": '<a class="ep-tool" href="#top">返回页首 ↑</a>',
        "report": '<a class="ep-tool" href="learn.html#lessonP07">学习 P07 →</a>',
    }[page]
    return f"""
<header class="ep-bar{" mast" if reader else ""}">
  <div class="ep-row">
    <a class="ep-home" href="./" aria-label="EpiAI 教程首页">
      <svg class="ep-logo" viewBox="0 0 42 42" stroke-width="3.6" stroke-linecap="round" aria-hidden="true">
        <rect width="42" height="42" rx="11" fill="#103f43"/>
        <path d="M9 30V17m7 13V11m7 19V20" stroke="#a7eed6"/>
        <path d="M30 27V13" stroke="#ffbd73" stroke-dasharray="1 6"/>
      </svg>EpiAI<span>官方实战教程</span>
    </a>
    <nav class="ep-links" aria-label="网站导航">
      {"".join(items)}
      <a href="{"#downloads" if page == "home" else "./#downloads"}">下载</a>
    </nav>
    <div class="ep-tools">
      {tool}
      <a class="github" href="https://github.com/1511878618/EpiAI">GitHub <span aria-hidden="true">↗</span></a>
    </div>
  </div>
  {local}
  {'<div class="progress" aria-hidden="true"></div>' if reader else ""}
</header>"""


def _learn(html: str, archive: str, rev: str) -> str:
    start = html.index('<header class="mast">')
    end = html.index("</header>", start) + len("</header>")
    # One chapter at a time online, full-book reading in the offline edition.
    layout = html.index('<div class="shell layout">', end)
    html = html[:start] + navigation("learn") + '<div id="cover"></div>' + html[layout:]
    html = html.replace("<body>", '<body data-reader="chapter">', 1)
    html = html.replace(
        '<div class="entries">',
        """<div class="chapter-search">
      <input type="search" id="find-chapter" placeholder="搜索课号、标题或模型" aria-label="搜索课号、标题或模型">
      <kbd>/</kbd></div><p id="no-chapter" hidden>未找到课程。试试 <button>自有数据</button> <button>模型</button></p>
      <div class="entries">""",
        1,
    )
    html = html.replace('<a href="#cover">离线阅读版</a>', '<a href="./#downloads">离线阅读版</a>')
    for name, target in [
        ("EpiAI-科研绘图图册.html", "gallery.html"),
        ("practice_report.html", "report.html"),
    ]:
        label = rf'<span data-course-file="{re.escape(name)}">([^<]*?)（教程目录内的 [^<]*）</span>'
        html = re.sub(label, rf'<a href="{target}">\1</a>', html)
        html = html.replace(f"<code>{name}</code>", f'<a href="{target}"><code>{name}</code></a>')
    html = html.replace(
        "<code>examples/practice_report.html</code>",
        '<a href="report.html"><code>examples/practice_report.html</code></a>',
    )

    charts = (
        "predictions",
        "forecast",
        "comparison",
        "ranking",
        "horizon",
        "feature_gain",
        "learning_curve",
        "scatter",
        "residuals",
        "peak_error",
        "heatmap",
        "map",
    )
    for i, chart in enumerate(charts, 1):
        html = html.replace(
            f"<code>plot_{chart}</code>",
            f'<a href="gallery.html#chart-{i:02d}"><code>plot_{chart}</code></a>',
        )
    # Figures used in the lesson, including those with no inline function name.
    for n, charts_used in {
        "00": [2],
        "03": [6],
        "04": [2, 9],
        "05": [5],
        "10": [1, 5],
        "11": [3, 6],
        "12": [7],
        "13": [5],
        "14": [3, 6, 10, 11],
        "D06": [1],
        "P02": [1],
        "P03": [8, 9],
        "P04": [7],
        "P05": [3],
        "P06": [4, 5, 10],
        "P07": [4, 6, 11, 12],
    }.items():
        start = html.index(f'<article id="lesson{n}">')
        end = html.index('<nav class="pager"', start)
        names = [
            "预测与实测",
            "未来预测",
            "多方案对照",
            "误差排名",
            "分步误差",
            "气象特征增益",
            "学习曲线",
            "实测与预测散点",
            "残差时间序列",
            "峰值偏差",
            "地区与步长热图",
            "地区分布",
        ]
        links = " · ".join(
            f'<a href="gallery.html#chart-{i:02d}">{names[i - 1]}</a>' for i in charts_used
        )
        extra = '<a href="report.html">查看完整示例报告 →</a>　' if n == "P07" else ""
        html = html[:end] + f'<p class="chart-links">{extra}相关图例　{links}</p>' + html[end:]
    # Give readers who land on the installation section a direct archive link.
    html = html.replace(
        "解压<strong>完整教程</strong>",
        f'<a href="{escape(archive)}" download>下载并解压完整教程</a>',
        1,
    )
    html = html.replace('href="#lessonD01">D01</a> 第 5 节', 'href="#lessonD01-s5">D01 第 5 节</a>')

    # Retain the author-provided filename when saving an individual notebook.
    def link(match: re.Match) -> str:
        name, lesson = match.groups()
        commit = "main" if rev == "local" else rev
        source = "https://github.com/1511878618/EpiAI/blob/" + commit + "/tutorial/course/"
        return (
            f'<div class="filename"><span class="ep-downloads">'
            f'<a href="{escape(archive)}" download>下载完整教程与数据</a>'
            f'<a href="notebooks/{lesson}.ipynb" download="{name}">仅下载本课 Notebook</a>'
            f'<a href="{source}{quote(name)}">查看源码 ↗</a></span>'
            f"<small>首次运行请解压完整教程，在 JupyterLab 中打开 <code>{name}</code></small></div>"
        )

    pattern = r'<div class="filename"><code>(([DP]?\d{2})-[^<"]+\.ipynb)</code></div>'
    html, count = re.subn(pattern, link, html)
    if count != 28:
        raise ValueError(f"Expected 28 notebook links, found {count}")
    return html


def _gallery(html: str) -> str:
    start = html.index("<header>")
    end = html.index("</header>", start) + len("</header>")
    local = html[html.index("<nav ", start) : html.index("</nav>", start) + len("</nav>")]
    local = local.replace("<nav ", '<nav class="ep-local" ', 1)

    def related(match):
        linked = re.sub(
            r"[DP]?\d{2}", lambda m: f'<a href="learn.html#lesson{m[0]}">{m[0]}</a>', match[1]
        )
        return f"<small>相关课程　{linked}</small>"

    body, count = re.subn(r"<small>相关课程　([^<]+)</small>", related, html[end:])
    if count != 12:
        raise ValueError("每幅图例需要提供相关课程")
    return html[:start] + navigation("gallery", local) + body


def _report(html: str) -> str:
    # The lightweight P07 template omits the optional head and body tags.
    html = html.replace("<main>", navigation("report") + '<main id="report">', 1)
    return html.replace(
        "</main>",
        """<nav class="ep-return" aria-label="相关教程">
<a href="learn.html#lessonP07">学习 P07，生成自己的报告 →</a>
<a href="gallery.html#export">查看组合与导出方法 →</a>
<a href="./#courses">全部课程</a>
</nav></main>""",
        1,
    )


def _images(html: str, assets: Path) -> str:
    """Share identical PNGs between pages and reserve image space before loading."""

    def image(match: re.Match) -> str:
        before, payload, after = match.groups()
        data = base64.b64decode(payload, validate=True)
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Invalid embedded PNG")
        width, height = struct.unpack(">II", data[16:24])
        path = assets / (sha256(data).hexdigest()[:20] + ".png")
        if not path.exists():
            path.write_bytes(data)
        size = "" if "width=" in before + after else f'width="{width}" height="{height}" '
        return f'<img {before}{size}src="assets/{path.name}"{after}>'

    return re.sub(r'<img ([^>]*?)src="data:image/png;base64,([^"]+)"([^>]*)>', image, html)


def render_pages(course: Path, out: Path, html: str, archive: str, rev: str) -> None:
    """Build linked online views, leaving the self-contained originals untouched."""
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    def write(name: str, source: str, css: str) -> None:
        page = _images(source, assets)
        page = page.replace("</style>", nav_css() + css + "</style>", 1)
        (out / name).write_text(page, encoding="utf-8")

    write("learn.html", _learn(html, archive, rev), _LEARN_CSS)
    atlas = (course / "EpiAI-科研绘图图册.html").read_text(encoding="utf-8")
    write("gallery.html", _gallery(atlas), _GALLERY_CSS)
    report = (course / "examples/practice_report.html").read_text(encoding="utf-8")
    write("report.html", _report(report), _REPORT_CSS)
