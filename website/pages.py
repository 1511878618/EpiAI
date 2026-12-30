"""Turn the existing offline reader, atlas and example into linked Pages views.

Only touch the navigation, resource URLs and styles. In particular, never
round-trip notebook source or the reader's copy scripts through an HTML parser.
"""
from __future__ import annotations

import base64
from hashlib import sha256
from pathlib import Path
import re
import struct


_NAV_CSS = """
:root{--mast:72px}
html{scroll-padding-top:calc(var(--mast) + 20px)}
.ep-bar{position:sticky;top:0;z-index:6;height:auto;background:#fff;color:#12353d;padding:0;
  border:0;border-bottom:1px solid #d9e5e4;
  font:15px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
.ep-bar .ep-row{display:grid;grid-template-columns:auto auto 1fr;align-items:center;
  column-gap:clamp(40px,6vw,92px);width:min(90%,1160px);height:var(--mast);margin:auto;overflow:visible}
.ep-bar a,.ep-bar button{color:#12353d;text-decoration:none;white-space:nowrap;font-weight:550}
.ep-bar a:hover,.ep-bar button:hover{color:#00695c;text-decoration:underline;text-underline-offset:6px}
.ep-bar a:focus-visible,.ep-bar button:focus-visible{outline:2px solid #21709e;outline-offset:2px}
.ep-bar .ep-home{display:flex;align-items:center;justify-self:start;gap:10px;
  color:#12353d;font-size:25px;font-weight:720;letter-spacing:-.9px}
.ep-home svg{width:35px;height:35px}
.ep-bar .ep-links{display:flex;align-items:center;gap:36px;
  overflow:visible;font-size:15px;height:100%}
.ep-links a{display:flex;align-items:center;height:100%}
.ep-links a[aria-current]{color:#146896;box-shadow:0 -3px #21709e inset}
.ep-row .ep-tool{justify-self:end;font-size:13px;background:#fff;color:#103f43;
  border:1px solid #cfdddf;border-radius:7px;padding:6px 14px;line-height:1.5}
@media(max-width:830px){
  .ep-bar .ep-row{column-gap:25px}
  .ep-bar .ep-links{gap:19px}
}
@media(max-width:640px){
  :root{--mast:94px}
  .ep-bar .ep-row{grid-template-columns:1fr auto;grid-template-rows:48px 46px;column-gap:0}
  .ep-bar .ep-home{font-size:22px}
  .ep-home svg{width:30px;height:30px}
  .ep-bar .ep-links{grid-column:1/-1;grid-row:2;gap:6px;justify-content:space-between;
    font-size:14px}
  .ep-row .ep-tool{grid-column:2;grid-row:1;padding:5px 10px}
}
@media(max-height:480px){.ep-bar{position:relative}html{scroll-padding-top:10px!important}}
@media print{.ep-bar,.ep-downloads,.ep-return{display:none!important}}
"""

_LEARN_CSS = """
.js .ep-bar #print-page{display:inline-block}
.ep-bar .progress{height:2px;background:#21709e}
.filename{display:flex;align-items:center;flex-wrap:wrap;gap:6px 20px}
.filename code{overflow-wrap:anywhere}
.ep-downloads{display:flex;flex-wrap:wrap;gap:14px;font-size:13px}
.ep-downloads a:first-child{font-weight:650}
.ep-downloads a{white-space:nowrap}
"""

_GALLERY_CSS = """
html{scroll-padding-top:calc(var(--mast) + 48px)}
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
main{max-width:1080px;padding:clamp(16px,4vw,48px) 4vw;overflow-wrap:anywhere}
main header{background:#123b45;border-radius:10px;padding:clamp(18px,4vw,40px)}
main h1{font-size:clamp(25px,4vw,36px)}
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


def _nav(page: str, local: str = "") -> str:
    links = [
        ("learn", "#contents" if page == "learn" else "learn.html#contents", "课程目录"),
        ("gallery", "#index" if page == "gallery" else "gallery.html", "科研图册"),
        ("report", "#report" if page == "report" else "report.html", "示例报告"),
    ]
    items = []
    for key, href, text in links:
        active = ' aria-current="page"' if key == page else ""
        items.append(f'<a href="{href}"{active}>{text}</a>')
    reader = page == "learn"
    tool = {
        "learn": '<button id="print-page" class="ep-tool" type="button">打印</button>',
        "gallery": '<a class="ep-tool" href="#top">返回页首 ↑</a>',
        "report": '<a class="ep-tool" href="learn.html#lessonP07">学习 P07 →</a>',
    }[page]
    return f"""
<header class="ep-bar{' mast' if reader else ''}">
  <div class="ep-row">
    <a class="ep-home" href="./" aria-label="EpiAI 教程首页">
      <svg viewBox="0 0 42 42" stroke-width="3.6" stroke-linecap="round" aria-hidden="true">
        <rect width="42" height="42" rx="11" fill="#103f43"/>
        <path d="M9 30V17m7 13V11m7 19V20" stroke="#a7eed6"/>
        <path d="M30 27V13" stroke="#ffbd73" stroke-dasharray="1 6"/>
      </svg>EpiAI
    </a>
    <nav class="ep-links" aria-label="网站导航">
      {''.join(items)}
      <a href="./#downloads">下载</a>
    </nav>
    {tool}
  </div>
  {local}
  {'<div class="progress" aria-hidden="true"></div>' if reader else ''}
</header>"""


def _learn(html: str) -> str:
    start = html.index('<header class="mast">')
    end = html.index("</header>", start) + len("</header>")
    html = html[:start] + _nav("learn") + html[end:]
    html = html.replace('<a href="#cover">离线阅读版</a>',
                        '<a href="./#downloads">离线阅读版</a>')
    html = html.replace("科研绘图图册（教程目录内的 EpiAI-科研绘图图册.html）",
                        '<a href="gallery.html">科研绘图图册</a>')
    html = html.replace("多地区回测示例报告（教程目录内的 practice_report.html）",
                        '<a href="report.html">多地区回测示例报告</a>')
    # Retain the author-provided filename when saving an individual notebook.
    def link(match: re.Match) -> str:
        name, lesson = match.groups()
        return (
            f'<div class="filename"><code>{name}</code><span class="ep-downloads">'
            f'<a href="notebooks/{lesson}.ipynb" download="{name}">下载本课 Notebook</a>'
            '<a href="./#downloads">下载含数据的完整教程</a></span></div>'
        )

    pattern = r'<div class="filename"><code>(([DP]?\d{2})-[^<"]+\.ipynb)</code></div>'
    html, count = re.subn(pattern, link, html)
    if count != 28:
        raise ValueError(f"Expected 28 notebook links, found {count}")
    return html


def _gallery(html: str) -> str:
    start = html.index("<header>")
    end = html.index("</header>", start) + len("</header>")
    local = html[html.index("<nav ", start):html.index("</nav>", start) + len("</nav>")]
    local = local.replace("<nav ", '<nav class="ep-local" ', 1)
    return html[:start] + _nav("gallery", local) + html[end:]


def _report(html: str) -> str:
    # The lightweight P07 template omits the optional head and body tags.
    html = html.replace("<main>", _nav("report") + '<main id="report">', 1)
    return html.replace("</main>", """<nav class="ep-return" aria-label="相关教程">
<a href="learn.html#lessonP07">学习 P07，生成自己的报告 →</a>
<a href="gallery.html#export">查看组合与导出方法 →</a>
<a href="./#courses">全部课程</a>
</nav></main>""", 1)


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


def render_pages(course: Path, out: Path, html: str) -> None:
    """Build linked online views, leaving the self-contained originals untouched."""
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    def write(name: str, source: str, css: str) -> None:
        page = _images(source, assets)
        page = page.replace("</style>", _NAV_CSS + css + "</style>", 1)
        (out / name).write_text(page, encoding="utf-8")

    write("learn.html", _learn(html), _LEARN_CSS)
    atlas = (course / "EpiAI-科研绘图图册.html").read_text(encoding="utf-8")
    write("gallery.html", _gallery(atlas), _GALLERY_CSS)
    report = (course / "examples/practice_report.html").read_text(encoding="utf-8")
    write("report.html", _report(report), _REPORT_CSS)
