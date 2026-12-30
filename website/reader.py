"""Offline Chinese EpiAI course. Run in the course root: python /path/to/reader.py.

The generator only reads completed notebooks. It neither executes cells nor fetches resources.
"""

from __future__ import annotations

import argparse
import base64
import re
import struct
from dataclasses import dataclass, field
from html import escape, unescape
from pathlib import Path
from urllib.parse import unquote, urlsplit

import nbformat
import routes
from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from model_index import render_catalog
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

TITLE = "EpiAI 官方实战教程"
SUBTITLE = "以虫媒传染病预测为例"
HTML = "EpiAI-教程.html"
APP = "08_serve.py"
TOPICS = {
    "00": (
        "快速入门",
        "安装 EpiAI，使用随附的上海市登革热月报完成首次预测。",
        1,
    ),
    "01": (
        "单城市预测基础",
        "校验月报、评估预测误差，并比较不同输入和模型。",
        4,
    ),
    "05": (
        "多地区训练与模型应用",
        "联合训练多个地区的模型，更新观测，评估预警阈值或部署预测服务。",
        4,
    ),
    "D01": (
        "多源时空数据构建",
        "将病例、气象和社会经济数据整理为地区月表，构建可直接用于训练与回测的数据集。",
        6,
    ),
    "09": (
        "模型专题与单城市回测",
        "根据输入变量和预测目标选择模型，在同一城市、同一测试期比较四类模型。",
        6,
    ),
    "P01": (
        "多地区预测与报告",
        "使用自建数据集或合成示例，在多个地区回测模型，比较预测误差并生成报告。",
        7,
    ),
}
# Users look up both the model family and individual implementations.
MODEL_TERMS = {
    "10": "统计 TS Serfling ETS ARIMA StatsForecast",
    "11": "机器学习 ML 线性回归 SVR 随机森林 RF XGBoost LightGBM",
    "12": "深度学习 DL LSTM TCN DLinear PyTorch",
    "13": "时间序列基础模型 TSFM Chronos Moirai",
    "P02": "统计 TS Serfling ETS ARIMA StatsForecast",
    "P03": "机器学习 ML 随机森林 RF XGBoost LightGBM",
    "P04": "深度学习 DL LSTM TCN DLinear PyTorch",
    "P05": "时间序列基础模型 TSFM Chronos Moirai",
}
CODE = HtmlFormatter(nowrap=True)
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
LANG = {
    "py": "Python",
    "python": "Python",
    "bash": "Bash",
    "shell": "Shell",
    "powershell": "PowerShell",
    "json": "JSON",
    "yaml": "YAML",
    "csv": "CSV",
    "text": "文本",
    "console": "终端",
    "sh": "Shell",
    "cmd": "命令行",
}


def snippet(src, lang="python", index=None):
    """Keep source intact, including whitespace, for copy and verification."""
    lang = lang.lower().strip().split()[0] if lang.strip() else "text"
    try:
        lexer = get_lexer_by_name(lang, stripnl=False, ensurenl=False)
        html = highlight(src, lexer, CODE)
        if not src.endswith("\n"):
            html = html.removesuffix("\n")
        if unescape(re.sub("<[^>]+>", "", html)) != src:
            html = escape(src)
    except ClassNotFound:
        html = escape(src)
    badge = f'<span class="counter">第 {index} 个单元</span>' if index else ""
    kind = "cell notebook" if index else "cell"
    return (
        f'<div class="{kind}"><div class="toolbar"><span>{escape(LANG.get(lang, lang))}</span>'
        f'{badge}<button type="button" class="copy" aria-live="polite">复制代码</button></div>'
        f'<pre class="src" tabindex="0"><code>{html}</code></pre></div>'
    )


md = MarkdownIt("commonmark", {"html": False}).enable("table")
md.renderer.rules["fence"] = lambda ts, i, *_: snippet(ts[i].content.rstrip("\n"), ts[i].info)
md.renderer.rules["code_block"] = lambda ts, i, *_: snippet(ts[i].content.rstrip("\n"), "text")


def output(out, context, image_index):
    if out.output_type == "error":
        raise ValueError(f"Notebook 运行错误，{out.ename} {out.evalue}")
    data = out.get("data", {})
    for mime in ("image/png", "image/jpeg"):
        if mime in data:
            payload = "".join(data[mime].split())
            raw = base64.b64decode(payload, validate=True)
            assert raw.startswith(b"\x89PNG\r\n\x1a\n" if mime.endswith("png") else b"\xff\xd8")
            alt = out.get("metadata", {}).get("alt", f"{context} · 图 {image_index}")
            size = ""
            if mime == "image/png":
                width, height = struct.unpack(">II", raw[16:24])
                size = f'width="{width}" height="{height}" '
            return (
                f'<figure><img {size}decoding="async" alt="{escape(str(alt))}" '
                f'src="data:{mime};base64,{payload}"></figure>'
            )
    if "text/html" in data:
        # Only use the tabular part of the Jupyter display, excluding custom scripts and styles.
        table = BeautifulSoup(data["text/html"], "html.parser").find("table")
        if table is not None:
            safe = {
                "table",
                "caption",
                "thead",
                "tbody",
                "tfoot",
                "tr",
                "td",
                "th",
                "strong",
                "b",
                "em",
                "br",
            }
            for tag in table.select("script,style"):
                tag.decompose()
            for tag in [table, *table.find_all(True)]:
                if tag.name not in safe:
                    tag.unwrap()
                else:
                    tag.attrs = {
                        k: v for k, v in tag.attrs.items() if k in ("rowspan", "colspan", "scope")
                    }
            return str(table)
    if "text/markdown" in data:
        return md.render(data["text/markdown"])
    txt = ANSI.sub("", out.get("text", data.get("text/plain", ""))).rstrip()
    return '<pre class="printed" tabindex="0">' + escape(txt) + "</pre>" if txt else ""


def slug(text):
    return re.sub(r"\s+", "-", re.sub(r"[^\w\s-]", "", text.lower()).strip())


@dataclass
class Chapter:
    key: str
    file: str
    title: str
    number: str = ""
    topic: str = ""
    summary: str = ""
    body: str = ""
    sections: list = field(default_factory=list)
    links: dict = field(default_factory=dict)
    sources: list = field(default_factory=list)
    image_count: int = 0

    @classmethod
    def from_book(cls, path, n):
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        body = []
        title = re.sub(r"^[DP]?\d{2}[\s\-_.、·]+", "", path.stem)
        item = cls(f"lesson{n}", path.name, title, n)
        context = title
        has_title = False
        for cell in nb.cells:
            if cell.cell_type == "markdown":
                source = cell.source
                if not has_title:
                    h = re.search(r"^#\s+([^\n]+)", source, flags=re.M)
                    if h:
                        has_title = True
                        item.title = re.sub(r"^[DP]?\d{2}[\s\-_.、·｜|:：]+", "", h[1].strip())
                        item.title = re.sub(r"[`*]", "", item.title).strip()
                        item.links[slug(h[1])] = item.key
                        item.links[slug(item.title)] = item.key
                        source = source[: h.start()] + source[h.end() :]
                rendered = md.render(source)
                headings = BeautifulSoup(rendered, "html.parser").select("h2,h3,h4")
                if headings:
                    context = headings[-1].get_text("", strip=True)
                body.append(rendered)
            elif cell.cell_type == "code" and cell.source.strip():
                if cell.execution_count is None:
                    raise ValueError(f"{path.name} 含未执行单元 {cell.source[:40]}")
                item.sources.append(cell.source)
                body.append(snippet(cell.source, "python", len(item.sources)))
                results = []
                for out in cell.get("outputs", []):
                    block = output(out, context, item.image_count + 1)
                    if block.startswith("<figure>"):
                        item.image_count += 1
                    if block:
                        results.append(block)
                if results:
                    body.append(
                        '<div class="output"><div class="result-label">运行结果</div>'
                        + "".join(results)
                        + "</div>"
                    )
        item.body = "\n".join(body)
        return item

    def prepare(self):
        soup = BeautifulSoup(self.body, "html.parser")
        if self.number:
            overview = soup.select_one("p + ul")
            labels = (
                [item.get_text(strip=True) for item in overview.select("li > strong:first-child")]
                if overview
                else []
            )
            if labels != ["运行内核", "输入数据", "预期结果"]:
                raise ValueError(f"{self.number} 缺少完整的运行说明")
            overview["class"] = "lesson-setup"
            overview.find_previous_sibling("p")["class"] = "lesson-intro"
            # Whitespace after a label is useful in Markdown, but indents a CSS column.
            for label in overview.select("li > strong:first-child"):
                text = label.next_sibling
                if isinstance(text, str):
                    text.replace_with(text.lstrip())
        for i, h in enumerate(soup.select("h1,h2,h3,h4,h5,h6"), start=1):
            if h.name == "h1":
                h.name = "h2"
            label = h.get_text(" ", strip=True)
            target = f"{self.key}-s{i}"
            token = slug(h.get_text("", strip=True))
            self.links.setdefault(token, target)
            self.links.setdefault(slug(label), target)
            self.links.setdefault(h.get_text("", strip=True), target)
            h["id"] = target
            if h.name in ("h2", "h3"):
                self.sections.append((h.name, target, label))
            a = soup.new_tag(
                "a", href="#" + target, attrs={"class": "anchor", "aria-label": "定位本节"}
            )
            a.string = "#"
            h.append(a)
        for table in soup.select("table"):
            table.wrap(soup.new_tag("div", attrs={"class": "table-wrap", "tabindex": "0"}))
        self.body = str(soup)

    def wire_links(self, mapping):
        soup = BeautifulSoup(self.body, "html.parser")
        for a in soup.select("a[href]"):
            url = urlsplit(a["href"])
            if url.scheme in ("http", "https", "mailto"):
                a["target"], a["rel"] = "_blank", "noopener noreferrer"
                continue
            fragment = unquote(url.fragment)
            if not url.path and re.fullmatch(r"lesson[DP]?\d\d(?:-s\d+)?", fragment):
                continue
            if url.path:
                path = unquote(url.path).replace("\\", "/").removeprefix("./")
                name = path.split("/")[-1]
                if path == "examples/model_catalog.csv":
                    a["href"] = "#models"
                    continue
                if name == HTML:
                    a["href"] = "#cover"
                    continue
                target = mapping.get(path)
                if target is None:
                    # Non-course file references remain legible when only the HTML is copied.
                    reference = soup.new_tag("span", attrs={"data-course-file": name})
                    reference.string = a.get_text() + "（教程目录内的 " + name + "）"
                    a.replace_with(reference)
                    continue
            else:
                target = self
            anchor = target.links.get(fragment) or target.links.get(slug(fragment))
            if fragment and fragment.startswith(target.key + "-s"):
                anchor = fragment
            a["href"] = "#" + (anchor or target.key)
        self.body = str(soup)

    def keywords(self):
        headings = " ".join(label for _, _, label in self.sections)
        terms = routes.EXTRA.get(self.number, "")
        return " ".join(
            [
                self.number,
                self.title,
                self.topic,
                self.summary,
                terms,
                MODEL_TERMS.get(self.number, ""),
                headings,
            ]
        )

    def section_links(self):
        return "".join(
            f'<a class="sub-{kind}" href="#{ref}">{escape(label)}</a>'
            for kind, ref, label in self.sections
        )

    def render(self, previous_chapter, next_chapter):
        meta = ""
        if self.number:
            intro = f"{self.topic}　/　第 {self.number} 课"
            meta = f'<div class="filename"><code>{escape(self.file)}</code></div>'
        else:
            intro = "学习指南" if self.key != "service" else "附录"
        contents = ""
        if self.sections:
            contents = (
                '<details class="small-outline"><summary>本页目录</summary><div class="subnav">'
                + self.section_links()
                + "</div></details>"
            )
        back = ""
        if previous_chapter:
            short = (
                "第 " + previous_chapter.number + " 课" if previous_chapter.number else "学习指南"
            )
            back = (
                f'<a class="next prev" href="#{previous_chapter.key}"><span>上一节 · {short}</span>'
                f"<strong>←　{escape(previous_chapter.title)}</strong></a>"
            )
        onward = ""
        if next_chapter:
            short = "第 " + next_chapter.number + " 课" if next_chapter.number else "附录"
            onward = (
                f'<a class="next" href="#{next_chapter.key}"><span>下一节 · {short}</span>'
                f"<strong>{escape(next_chapter.title)}　→</strong></a>"
            )
        return (
            f'<article id="{self.key}"><div class="eyebrow">{intro}</div>'
            f"<h1>{escape(self.title)}</h1>{meta}{routes.steps(self.number)}{contents}{self.body}"
            f"{routes.route_links(self.number or self.key)}"
            f'<nav class="pager" aria-label="相邻章节">{back}{onward}</nav></article>'
        )


def read_chapters(root):
    guide = (root / "README.md").read_text(encoding="utf-8-sig")
    guide = re.sub(r"^\s*#\s+[^\n]+\n?", "", guide, count=1)
    chapters = [Chapter("guide", "README.md", "开始学习", body=md.render(guide))]
    order = (
        [f"{i:02d}" for i in range(9)]
        + [f"D{i:02d}" for i in range(1, 7)]
        + [f"{i:02d}" for i in range(9, 15)]
    )
    order += [f"P{i:02d}" for i in range(1, 8)]
    topic = ""
    for number in order:
        files = list(root.glob(f"{number}-*.ipynb"))
        if len(files) != 1:
            raise ValueError(f"第 {number} 课文件数量为 {len(files)}")
        if number in TOPICS:
            topic = TOPICS[number][0]
        chapter = Chapter.from_book(files[0], number)
        chapter.topic = topic
        row = next(line for line in guide.splitlines() if line.startswith(f"| [{number}　"))
        chapter.summary = row.split("|")[2].strip()
        chapters.append(chapter)
    src = (root / APP).read_text(encoding="utf-8-sig")
    chapters.append(
        Chapter(
            "service",
            APP,
            "预测接口源码",
            body="<p>第 08 课配套的 <code>08_serve.py</code>。请在教程根目录按该课说明运行服务。</p>"
            '<details class="service-code"><summary>展开 08_serve.py</summary>'
            + snippet(src)
            + "</details>",
        )
    )
    for key, file, title in [
        ("raw", "data/raw/README.md", "原始数据说明"),
        ("boundaries", "examples/geo_demo/README.md", "分区图与地图边界"),
    ]:
        doc = (root / file).read_text(encoding="utf-8-sig")
        body = md.render(re.sub(r"^# [^\n]+", "", doc, count=1))
        chapters.append(Chapter(key, file, title, body=body))
    chapters.append(
        Chapter("models", "examples/model_catalog.csv", "模型能力对照表", body=render_catalog(root))
    )
    mapping = {c.file: c for c in chapters}
    for c in chapters:
        c.prepare()
    for c in chapters:
        c.wire_links(mapping)
        routes.enrich(c)
    guides = routes.split_guide(chapters[0], Chapter)
    start, catalog, *reference = guides
    lessons = [c for c in chapters if c.number]
    extra = [c for c in chapters[1:] if not c.number]
    return [start, *lessons, catalog, extra[-1], *reference, *extra[:-1]]


CSS = """
:root{
  --ink:#162f37;--muted:#50666e;--teal:#006658;--contrast:#004c44;--tint:#e1f4ef;
  --rule:#d5e1df;--faint:#f4f8f8;--paper:#fff;--stripe:#f6f9f9;--inline:#eaf3f2;
  --gold:#e7b777;--surface:#10262f;--sky:#17343e;--on-surface:#ecf7f7;
  --mast:58px;--gap:clamp(22px,3vw,54px);--width:1440px;
  color-scheme:light;
}
*{box-sizing:border-box}
html{scroll-padding-top:calc(var(--mast) + 20px);-webkit-text-size-adjust:100%}
body{margin:0;background:var(--paper);color:var(--ink);
font:16px/1.85 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
a{color:var(--teal);text-underline-offset:4px;text-decoration-thickness:1px}
a:hover{color:var(--contrast)}
a,button,summary{touch-action:manipulation}
button,summary{cursor:pointer}
button{font:inherit;border:0;color:inherit;background:none}
:focus-visible{outline:3px solid #27ad9c;outline-offset:3px}
.skip{position:absolute;top:-200px;left:1em;background:white;color:#123;padding:8px;z-index:10}
.skip:focus{top:0}
.shell{width:min(93%,var(--width));margin-inline:auto}
.mast{position:sticky;top:0;z-index:4;height:var(--mast);background:#0e2930;color:white}
.mast .shell{display:flex;align-items:center;gap:22px;height:100%}
.brand{display:flex;align-items:center;font-size:20px;letter-spacing:-.4px;font-weight:700;gap:10px}
.mast a{text-decoration:none;color:#f3ffff}.mast a:hover{color:#94f3dd}
.brand svg{width:29px;height:29px}.brand span{border-left:1px solid #547074;padding-left:14px;margin-left:4px;
letter-spacing:.08em;font-size:13px;font-weight:500;color:#d3e6e5}
.actions{display:flex;align-items:center;gap:18px;margin-left:auto;font-size:14px}
.actions button{color:#edf6f5;padding:0}.actions button:hover{color:#99efdf}
.actions .status{font-size:13px;color:#a8d9d3}
.progress{position:absolute;bottom:0;height:3px;width:100%;background:#65d7bf;transform:scaleX(0);transform-origin:0 50%}
.cover{background:#13383f;color:#fff;border-top:1px solid #244b50}
.cover-grid{display:grid;grid-template-columns:1.55fr 1fr;align-items:center;gap:var(--gap);
padding:clamp(30px,3.8vw,60px) clamp(0px,2vw,24px)}
.cover-title{font-size:clamp(30px,3.5vw,52px);line-height:1.18;letter-spacing:-.025em;font-weight:720}
.subtitle{font-size:clamp(20px,1.8vw,27px);line-height:1.5;margin-top:12px;color:#acf0e3}
.cover p{font-size:15px;color:#d5e6e5;margin:16px 0 22px;max-width:38em;line-height:1.8}
.cover .cta{display:flex;align-items:center;gap:22px;flex-wrap:wrap}
.cta a{font-weight:600;text-decoration:none;color:#d3f8f0;font-size:15px}
.cta a:first-child{padding:8px 18px;background:#a1f3dc;color:#103b39;border-radius:6px}
.cta a:first-child:hover{background:#cff9ee}.cta a:hover{text-decoration:underline}
.window{max-width:455px;width:100%;justify-self:end;padding:20px 8px 22px 2px}
.window-label{display:flex;justify-content:space-between;gap:10px;align-items:baseline;font-size:14px;color:#c1dedd}
.window-label small{font-size:12px;color:#a0c8c7}
.months{display:grid;grid-template-columns:repeat(15,1fr);gap:clamp(3px,.4vw,7px);margin:22px 0 13px}
.months span{display:block;height:46px;border-radius:3px;background:#5dd8c0}
.months span:nth-child(-n+4){opacity:.45}.months span:nth-child(n+5):nth-child(-n+8){opacity:.68}
.months span:nth-child(n+13){background:transparent;border:2px dashed var(--gold)}
.window-foot{display:grid;grid-template-columns:4fr 1fr;gap:8px;font-size:13px;color:#b4f8e8}
.window-foot span{border-top:1px solid #67ae9e;padding-top:6px}
.window-foot span:last-child{color:#ffcf91;border-color:#aa875a;text-align:right;white-space:nowrap}
.layout{display:grid;grid-template-columns:clamp(205px,17vw,246px) minmax(0,1fr) clamp(172px,14vw,215px);
gap:var(--gap);align-items:start;padding-block:42px}
main{min-width:0;overflow-wrap:anywhere}
.side{position:sticky;top:calc(var(--mast) + 22px);max-height:calc(100vh - var(--mast) - 38px);
overflow:auto;scrollbar-width:thin;scrollbar-color:var(--rule) transparent;padding:0 5px 10px 2px}
.side-label{letter-spacing:.12em;color:var(--muted);font-size:12px;font-weight:650;margin:1px 10px 12px}
#contents a,.subnav a{display:flex;align-items:baseline;line-height:1.55;text-decoration:none;
font-size:14px;color:var(--muted);padding:8px 10px;border-radius:5px;overflow-wrap:anywhere}
#contents .sec{margin-top:10px;border-top:1px solid var(--rule);padding-top:10px}
#contents a b{display:inline-block;flex:0 0 29px;color:var(--teal);font:600 13px/1.6 Consolas,monospace}
#contents a:hover,.subnav a:hover{background:var(--faint);color:var(--ink)}
#contents a[aria-current]{color:var(--contrast);background:var(--tint);font-weight:650}
#outline{display:none}.js #outline{display:block}
.subnav{padding:0 0 0 2px}
.subnav a{border-radius:0;border-left:2px solid var(--rule);padding:6px 12px;font-size:13px}
.subnav .sub-h3{font-size:12px;padding-left:22px}
.subnav a[aria-current]{border-color:var(--teal);color:var(--teal);font-weight:600}
[hidden]{display:none!important}
.top-link{display:inline-block;text-decoration:none;color:var(--muted);font-size:13px;margin:18px 0 0 12px}
article+article{margin-top:58px;padding-top:38px;border-top:1px solid var(--rule);scroll-margin-top:-36px}
.eyebrow{display:flex;align-items:center;font-size:13px;font-weight:650;letter-spacing:.1em;color:var(--teal);gap:8px;margin-bottom:6px}
.eyebrow::before{content:"";width:22px;height:2px;background:currentColor}
h1,h2,h3,h4{line-height:1.42;text-wrap:pretty;letter-spacing:-.01em}
h1{font-size:clamp(26px, 2.3vw, 35px);margin:0 0 16px}
h1,h2,h3,.entries a span,#outline a,.lesson-setup li{text-wrap:balance}
h2{font-size:clamp(20px,1.7vw,25px);margin:40px 0 15px}
h3{font-size:19px;margin:28px 0 12px}
h4{font-size:17px}
.filename{font-size:14px;margin:-5px 0 18px}
article .lesson-intro{font-size:16px;line-height:1.9;margin-bottom:18px}
article ul.lesson-setup{list-style:none;display:grid;grid-template-columns:.92fr 1.1fr 1.15fr;gap:0;
  margin:0 0 24px;padding:15px 0;background:var(--faint);border-block:1px solid var(--rule)}
article .lesson-setup li{margin:0;padding:0 15px;font-size:14px;line-height:1.7;overflow-wrap:anywhere}
article .lesson-setup li+li{border-left:1px solid var(--rule)}
article .lesson-setup strong{display:block;margin:0 0 3px;color:var(--teal);font-weight:650;font-size:13px}
@media(max-width:710px){
  article ul.lesson-setup{display:block;padding:5px 14px}
  article .lesson-setup li{padding:8px 0}
  article .lesson-setup li+li{border-left:0;border-top:1px solid var(--rule)}
}
@media print{article ul.lesson-setup{break-inside:avoid}}
.filename code{background:transparent!important;color:var(--muted)!important;padding:0!important}
.anchor{color:var(--teal);text-decoration:none;margin-left:.5em;font-weight:400;opacity:0}
:is(h2,h3,h4):hover .anchor,.anchor:focus-visible{opacity:1}
:target > .anchor{opacity:.65}
p{margin:14px 0}strong{font-weight:650}
li{margin:6px 0}ul,ol{padding-left:1.55em}li::marker{color:var(--teal)}
hr{border:0;border-top:1px solid var(--rule);margin:28px 0}
blockquote{margin:20px 0;padding:9px 18px;background:var(--tint);border-left:3px solid var(--teal);border-radius:0 6px 6px 0}
blockquote p{margin:4px 0}
code,pre,.counter{font-variant-ligatures:none;font-family:"Cascadia Code","SFMono-Regular",Consolas,"Liberation Mono",monospace}
:not(pre)>code{padding:2px 5px;background:var(--inline);font-size:.91em;color:var(--contrast);
border-radius:4px;overflow-wrap:anywhere}
pre{margin:0;white-space:pre;tab-size:4;overflow:auto;font:14px/1.65 "Cascadia Code","SFMono-Regular",Consolas,monospace}
.cell,.output,.table-wrap{position:relative;max-width:100%;margin:20px 0;border-radius:8px}
.cell{color:var(--on-surface);background:var(--surface);overflow:hidden}
.toolbar{display:flex;align-items:center;gap:10px;font-size:12px;font-weight:600;
color:#a2f1de;padding:8px 16px;border-bottom:1px solid #2a4b55}
.counter{font-weight:400;color:#bed0d7}
.copy,#print-page{display:none}.js .copy,.js #print-page{display:inline-block}
.copy{color:#f3f7f8;font-size:12px;background:#223f4b;font-weight:400;margin-left:auto;
border-radius:4px;border:1px solid #47636f;padding:1px 10px;line-height:1.9}
.copy:hover,.copy.copied{color:white;background:#14675e;border-color:#36b9a7}
.src{padding:15px 18px 19px;scrollbar-color:#66838b var(--surface)}
.src .c,.src .c1,.src .cm,.src .ch,.src .cs,.src .cp{color:#adc3c9;font-style:italic}
.src .kn,.src .k,.src .kc,.src .ow,.src .kr,.src .kd,.src .kp{color:#d3b8fe;font-weight:600}
.src .nb,.src .nf,.src .nd,.src .nc,.src .fm,.src .bp,.src .nt{color:#7be1d2}
.src .mi,.src .mf,.src .mh,.src .mo,.src .m,.src .se,.src .si,.src .il{color:#ffbd9b}
.src .s,.src .s1,.src .s2,.src .sa,.src .sc,.src .sh,.src .sd,.src .sr,.src .sb,.src .sx{color:#f5d497}
.src .o,.src .nn,.src .nl,.src .na,.src .nv,.src .vc{color:#a4d8ff}
.src .err{color:inherit}
.output{margin-top:-10px;background:var(--faint);border:1px solid var(--rule);overflow:hidden}
.result-label{padding:8px 16px 4px;font-size:12px;font-weight:600;color:var(--teal);letter-spacing:.06em}
.printed{padding:8px 16px 14px;font-size:13px;line-height:1.65;white-space:pre-wrap;overflow-wrap:anywhere}
.printed+.printed{padding-top:0;margin-top:-8px}
figure{padding:10px 6px;margin:6px 0 0;background:#fff}
img{max-width:100%;height:auto;display:block;margin:auto}
.table-wrap{overflow:auto;border:1px solid var(--rule)}
table{border-collapse:collapse;width:100%;text-align:left;font-size:14px;line-height:1.65}
th,td{vertical-align:top;text-align:left;padding:10px 13px;border-bottom:1px solid var(--rule)}
tr:last-child td,tbody tr:last-child th{border-bottom:0}
thead th{font-weight:650;color:var(--contrast);background:var(--inline)}
tbody tr:nth-child(even){background:var(--stripe)}
article>.table-wrap th{white-space:nowrap}
article>.table-wrap td{min-width:8em}
.output .table-wrap{border-radius:0;border:0;border-top:1px solid var(--rule);margin:6px 0 0;background:var(--paper)}
.output :is(td,th){text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:13px}
.output :is(td,th):first-child{text-align:left}
.small-outline,.service-code{font-size:14px}
details summary{color:var(--teal);font-weight:600;margin:14px 0}
.next{display:flex;flex-wrap:wrap;gap:9px 18px;justify-content:space-between;padding:16px 19px;
align-items:center;background:var(--faint);border:1px solid var(--rule);border-radius:7px;
text-decoration:none;margin-top:32px}.next span{font-size:13px;color:var(--muted)}
.next:hover{background:var(--tint);border-color:var(--teal)}
.pager{display:flex;gap:12px}
.pager a{flex:1;display:grid;align-content:start;gap:3px}
.pager a:not(.prev){text-align:right;justify-content:end;margin-left:auto}
.pager strong{font-size:14px}
@media(max-width:650px){.pager{display:grid;margin-top:25px}.pager a.next{margin:0;width:100%}}
footer{border-top:1px solid var(--rule);padding:22px 0 32px;color:var(--muted);font-size:14px}
footer .shell{display:flex;align-items:center;justify-content:space-between}
@media(min-width:1231px){.js .small-outline{display:none}}
@media(max-width:1230px){
  .layout{grid-template-columns:205px minmax(0,1fr)}
  .js #outline{display:none}
}
@media(min-width:951px){.catalog-link{display:none}}
@media(max-width:950px){
  .window{display:none}.cover-grid{grid-template-columns:1fr;padding:30px 3px}
  .layout{display:block;padding-top:24px}
  #contents{max-height:none;position:static;margin-bottom:24px;border-bottom:1px solid var(--rule);padding-bottom:20px}
  #contents .entries{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px}
  #contents .sec{border:0;margin:0;padding:0}
  #contents a{padding:6px!important}
  .js #contents:not(:target){display:none}
}
@media(max-width:600px){
  :root{--mast:50px}.shell{width:91%}
  .brand{font-size:18px;gap:7px}.brand svg{width:24px}.brand span{font-size:12px;padding-left:10px}
  .actions{gap:12px}.actions .status,.js #print-page{display:none}
  .cover-title{font-size:27px}.subtitle{font-size:18px}.cover .cta{gap:16px}
  .cover p{font-size:14px}.cta a{font-size:14px}.cta a:first-child{padding:7px 12px}
  .toolbar{padding:7px 10px;gap:6px}.counter{font-size:11px}
  #contents .entries{grid-template-columns:1fr}
  h1{font-size:25px}h2{font-size:21px}
  pre,.printed{font-size:13px;padding:12px}
  article+article{margin-top:36px}
  th,td{padding:9px 11px}
  .next{display:grid;gap:2px}
}
@media(prefers-color-scheme:dark){
  :root{--ink:#e2eff0;--muted:#adc2c6;--teal:#80e0cc;--contrast:#a4f1e2;--tint:#173b3c;
  --rule:#2d474d;--faint:#152b33;--paper:#0e2027;--stripe:#152b33;--inline:#1c353d;
  --surface:#08191f;color-scheme:dark}
  .cell{border:1px solid var(--rule)}
}
@media print{
  @page{margin:15mm 13mm}
  :root{color-scheme:light;--ink:#162f37;--muted:#30474e;--teal:#005849;--contrast:#003832;
  --paper:#fff;--tint:#f5f9f9;--faint:white;--stripe:white;--inline:#f2f6f6;--rule:#b8cac8}
  body{font-size:10pt}
  .mast,.window,.cta,.skip,.side,.copy,.small-outline,.next,.anchor,footer,.js .copy,.js #outline,.actions{display:none!important}
  .cover,.cover .subtitle,.cover p{background:white;color:#182f39}
  .cover{border-top:0;border-bottom:1px solid var(--rule)}
  .cover-grid,.layout,.shell{display:block;width:100%;padding:8px 0;margin:0}
  .cover-title{font-size:24pt}
  article+article{break-before:page;margin:0;padding:0;border-top:0}
  h1,h2,h3,h4,.eyebrow,.toolbar,.result-label{break-after:avoid}
  h1{font-size:19pt}h2{font-size:15pt}h3{font-size:12pt}
  .cell,.output,.table-wrap,pre,.printed,.src{overflow:visible;max-width:none;background:white;color:#172d37}
  .cell{border:1px solid var(--rule)}
  .toolbar,.counter{color:#31585c}
  .src span{color:inherit!important}
  pre,.printed,.src{font-size:8.5pt;line-height:1.45;white-space:pre-wrap;overflow-wrap:anywhere;padding:8px 10px}
  table,.output :is(td,th){font-size:8pt;white-space:normal;overflow-wrap:anywhere}
  article>.table-wrap th{white-space:normal}article>.table-wrap td{min-width:0}
  td,th{padding:6px 4px}tr,figure{break-inside:avoid}
  img{max-height:210mm;object-fit:contain}
  a{color:#143a3c}
  details.service-code summary{display:none}
}
"""


SEARCH = Path(__file__).with_name("search.js").read_text(encoding="utf8")
JS = (
    SEARCH
    + """

(function(){
  const doc=document.documentElement;
  const menu=Array.from(document.querySelectorAll('#contents a[data-chapter]'));
  const articles=menu.map(a=>document.getElementById(a.dataset.chapter));
  const outlines=Array.from(document.querySelectorAll('#outline .subnav'));
  const sublinks=outlines.map(nav=>Array.from(nav.querySelectorAll('a')));
  const headings=sublinks.map(links=>links.map(a=>document.getElementById(a.hash.substring(1))));
  const progress=document.querySelector('.progress');
  const single=document.body.dataset.reader==='chapter';
  let chapter=-1, part=-1, pending=false, selected=0;

  function openChapter(){
    const target=document.getElementById(location.hash.slice(1));
    const article=target?.closest('article');
    if(article) selected=articles.indexOf(article);
    if(!location.hash) selected=0;
    articles.forEach((el,i)=>{el.hidden=i!==selected});
    const active=articles[selected];
    document.querySelectorAll('.ep-links a').forEach(link=>{
      if(link.hash === (active.id==='models' ? '#models' : '#contents')){
        link.setAttribute('aria-current','page');
      }else link.removeAttribute('aria-current');
    });
    document.title=active.querySelector('h1').textContent+' · EpiAI 官方实战教程';
    if(active.id==='service') document.querySelector('.service-code').open=true;
    const destination=article ? target : (location.hash==='#contents' ? target : active);
    // A jump to content that was hidden until hashchange needs a second layout pass.
    requestAnimationFrame(()=>{
      if(destination.id==='contents' && getComputedStyle(destination).position==='sticky'){
        document.getElementById('find-chapter').focus();
      }else{
        destination.scrollIntoView({block:'start'});
      }
      update();
    });
  }
  if(single){
    const search=document.getElementById('find-chapter');
    document.querySelectorAll('#no-chapter button').forEach(b=>b.onclick=()=>{
      search.value=b.textContent;
      search.dispatchEvent(new Event('input'));
      search.focus();
    });
    const labels=document.querySelectorAll('#contents .entries .side-label');
    search.addEventListener('input', ()=>{
      const term=search.value.trim().toLowerCase();
      menu.forEach(link=>{
        link.parentElement.hidden=!matchesCourse(link,term);
      });
      labels.forEach(el=>el.hidden=!!term);
      if(term) document.querySelector('#contents .entries').scrollTop=0;
      document.getElementById('no-chapter').hidden=menu.some(link=>!link.parentElement.hidden);
    });
    function resetSearch(){
      search.value='';
      search.dispatchEvent(new Event('input'));
    }
    document.addEventListener('keydown', event=>{
      if(event.key==='/' && !event.target.closest('input,textarea,select') && !event.ctrlKey && !event.altKey && !event.metaKey){
        event.preventDefault();
        if(!search.getClientRects().length) location.hash='contents';
        requestAnimationFrame(()=>{search.focus();search.select()});
      }
    });
    search.addEventListener('keydown',event=>{
      if(event.key==='Escape') resetSearch();
      if(event.key==='Enter') menu.find(link=>!link.parentElement.hidden)?.click();
    });
    window.addEventListener('hashchange',()=>{resetSearch();openChapter()});
  }
  function indexAt(els,edge){
    let index=-1;
    els.forEach((el,i)=>{if(el.getBoundingClientRect().top<=edge) index=i});
    return index;
  }
  function showLink(link){
    if(!link) return;
    const side=link.closest('.side');
    if(getComputedStyle(side).position!=='sticky') return;
    const scope=single && side.id==='contents' ? link.closest('.entries') : side;
    const r=link.getBoundingClientRect(), frame=scope.getBoundingClientRect();
    if(r.bottom>frame.bottom-8 || r.top<frame.top+8) scope.scrollTop+=r.top-frame.top-scope.clientHeight/3;
  }
  function refresh(){
    pending=false;
    const edge=document.querySelector('.mast').getBoundingClientRect().bottom+74;
    const total=doc.scrollHeight-window.innerHeight;
    const y=Math.min(1,Math.max(0,window.scrollY/Math.max(1,total)));
    progress.style.transform='scaleX('+y+')';
    const current=single ? selected : y>.999 ? articles.length-1 : Math.max(0,indexAt(articles,edge));
    if(chapter!==current){
      menu.forEach((a,i)=>{
        if(i===current) a.setAttribute('aria-current','page'); else a.removeAttribute('aria-current');
        outlines[i].hidden=(i!==current);
      });
      document.getElementById('outline-title').hidden=(headings[current].length===0);
      chapter=current;
      part=-2;
      showLink(menu[current]);
    }
    const section=indexAt(headings[current],edge);
    if(section!==part){
      sublinks[current].forEach((a,i)=>{
        if(i===section) a.setAttribute('aria-current','location'); else a.removeAttribute('aria-current');
      });
      part=section;
      showLink(sublinks[current][section]);
    }
  }
  function update(){
    if(!pending){pending=true;window.requestAnimationFrame(refresh)}
  }
  ['scroll','resize','hashchange','load'].forEach(e=>window.addEventListener(e,update,{passive:true}));
  window.addEventListener('hashchange',()=>{
    if(location.hash==='#service') document.querySelector('.service-code').open=true;
  });
  document.querySelectorAll('.src').forEach(pre=>{
    const button=document.createElement('button');
    button.type='button';
    button.className='wrap-switch';
    button.textContent='换行';
    button.setAttribute('aria-pressed','false');
    button.onclick=()=>{
      const wrap=pre.classList.toggle('wrap-code');
      button.setAttribute('aria-pressed',String(wrap));
      button.textContent=wrap?'不换行':'换行';
    };
    pre.closest('.cell').querySelector('.copy').before(button);
  });
  document.querySelectorAll('.copy').forEach(button=>{
    button.addEventListener('click',async()=>{
      const code=button.closest('.cell').querySelector('pre.src code');
      try{
        await navigator.clipboard.writeText(code.textContent);
        button.textContent='已复制';
      }catch(error){
        const range=document.createRange();
        range.selectNodeContents(code);
        const selection=window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        button.textContent='已选中，请手动复制';
      }
      button.classList.add('copied');
      clearTimeout(button.resetTimer);
      button.resetTimer=setTimeout(()=>{button.textContent='复制代码';button.classList.remove('copied')},2600);
    });
  });
  document.getElementById('print-page').onclick=()=>window.print();
  const service=document.querySelector('.service-code');
  let wasOpen=false;
  window.addEventListener('beforeprint',()=>{wasOpen=service.open;service.open=true});
  window.addEventListener('afterprint',()=>{service.open=wasOpen});
  doc.classList.add('js');
  if(single) openChapter();
  if(location.hash==='#service') service.open=true;
  refresh();
})();
"""
)


def compose(chapters):
    guide = chapters[0]
    plots = "figures"
    install = next(
        (
            ref
            for _, ref, label in guide.sections
            if re.search("安装|Conda|环境准备|准备环境|配置环境|创建环境", label, re.I)
        ),
        "guide",
    )
    contents, outline, body = [], [], []
    for i, c in enumerate(chapters):
        if c.number:
            num, name = c.number, c.title
        else:
            num, name = ("序" if i == 0 else "·"), c.title
            if c.key == "syllabus":
                contents.append('<div class="side-label">参考资料</div>')
        if c.number in TOPICS:
            section = TOPICS[c.number][0]
            contents.append(f'<div class="side-label" style="margin-top:1.15em">{section}</div>')
        group = ' class="sec"' if c.key == "service" else ""
        contents.append(
            f'<div{group}><a href="#{c.key}" data-chapter="{c.key}" data-number="{c.number}" data-tags="{escape(c.keywords())}"><b>{num}</b>'
            f"<span>{escape(name)}</span></a></div>"
        )
        outline.append('<div class="subnav" hidden>' + c.section_links() + "</div>")
        body.append(
            c.render(
                chapters[i - 1] if i and c.number else None,
                chapters[i + 1] if i + 1 < len(chapters) and chapters[i + 1].number else None,
            )
        )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="description" content="在 Conda 环境中用 EpiAI 训练、评估并复用预测模型。随附示例、运行结果和图表。">
<title>{TITLE} · {SUBTITLE}</title>
<style>{CSS}{Path(__file__).with_name("reader.css").read_text(encoding="utf8")}</style>
</head>
<body>
<a class="skip" href="#guide">跳到正文</a>
<header class="mast">
<div class="shell">
  <a class="brand" href="#cover" aria-label="EpiAI 官方实战教程首页">
    <svg viewBox="0 0 32 32" fill="none" aria-hidden="true">
      <path d="M3 24V8M10 24V16M17 24V5" stroke="#74e5ce" stroke-width="3.5" stroke-linecap="round"/>
      <path d="M21 8L28 14V24" stroke="#ffc77a" stroke-width="3.5" stroke-linecap="round" stroke-dasharray="3 5"/>
    </svg>EpiAI<span>官方实战教程</span>
  </a>
  <div class="actions"><span class="status">离线阅读版</span>
    <a class="catalog-link" href="#contents">课程目录</a>
    <button id="print-page" type="button">打印</button>
  </div>
</div>
<div class="progress" aria-hidden="true"></div>
</header>
<section class="cover" id="cover">
<div class="shell cover-grid">
  <div>
    <div class="cover-title">{TITLE}</div>
    <div class="subtitle">{SUBTITLE}</div>
    <p>使用上海市登革热月报训练和评估预测模型，构建多地区时空面板，比较四类模型并生成回测报告。</p>
    <div class="cta"><a href="#{install}">配置 Conda</a><a href="#lesson00">基础入门 →</a><a href="#lessonD01">数据构建 →</a><a href="#lesson09">高级模型 →</a><a href="#lessonP01">自有数据实战 →</a><a href="#{plots}">科研绘图 →</a></div>
  </div>
  <div class="window" role="img" aria-label="示例输入连续十二个月的历史观测，输出随后三个月的预测">
    <div class="window-label"><strong>一次月度预测</strong><small>每格代表一个月</small></div>
    <div class="months" aria-hidden="true">{"<span></span>" * 15}</div>
    <div class="window-foot"><span>历史 12 个月</span><span>预测 3 个月</span></div>
  </div>
</div>
</section>
<div class="shell layout">
<nav class="side" id="contents" aria-label="课程目录">
  <div class="side-label">课程目录</div>
  <div class="entries">{"".join(contents)}</div>
</nav>
<main>{"".join(body)}</main>
<aside class="side" id="outline" aria-label="当前章节目录">
  <div class="side-label" id="outline-title">本页目录</div>
  {"".join(outline)}<a href="#cover" class="top-link">↑　回到页首</a>
</aside>
</div>
<footer><div class="shell"><span>{TITLE}</span><a href="#cover">回到页首 ↑</a></div></footer>
<script>{JS}</script>
</body>
</html>
"""


def verify(html, chapters, root):
    doc = BeautifulSoup(html, "html.parser")
    ids = [x["id"] for x in doc.select("[id]")]
    assert len(ids) == len(set(ids)), "重复的页内锚点"
    assert not doc.select("script[src],link[href],iframe,embed,video,object")
    for a in doc.select("a[href]"):
        href = a["href"]
        assert href.startswith(("https://", "http://", "mailto:")) or (
            href.startswith("#") and href[1:] in ids
        ), f"未解析的链接 {href}"
    assert (
        len(doc.select("#contents a[data-chapter]"))
        == len(chapters)
        == len(doc.select("#outline .subnav"))
    )
    assert len(doc.select("pre.src code")) == len(doc.select("button.copy"))
    images = doc.select("img")
    assert len(images) == sum(c.image_count for c in chapters)
    assert all(i.get("src", "").startswith("data:image/") and i.get("alt") for i in images)
    for c in chapters:
        article = doc.find("article", id=c.key)
        actual = [e.get_text() for e in article.select(".notebook pre.src code")]
        assert actual == c.sources, f"{c.file} 源码与离线阅读版不一致"
        assert len(article.select("img")) == c.image_count
    assert doc.select_one("#service pre.src code").get_text() == (root / APP).read_text(
        encoding="utf-8-sig"
    )
    print(
        f"离线版校验通过，28 课，{sum(len(c.sources) for c in chapters)} 个代码单元，"
        f"{len(images)} 张图，{len(doc.select('table'))} 张表，{len(ids)} 个锚点。"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path.cwd())
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    chapters = read_chapters(args.directory)
    html = compose(chapters)
    verify(html, chapters, args.directory)
    (args.out or args.directory / HTML).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
