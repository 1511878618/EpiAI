"""Generate only the public tutorial site. No training, secrets or network access."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import zipfile
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlsplit

import reader
from bs4 import BeautifulSoup
from pages import nav_css, navigation, render_pages

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COURSE = ROOT / "tutorial" / "course"
REPO = "https://github.com/1511878618/EpiAI"
ICON = '<svg aria-hidden="true"><use href="#arrow"/></svg>'
DOWN = ICON.replace("#arrow", "#down")


def chart(lead: int) -> str:
    with (COURSE / "examples/tsfm_backtest.csv").open(encoding="utf-8-sig") as f:
        data = sorted(
            (r["month"][:7], int(r["actual"]), float(r["prediction"]))
            for r in csv.DictReader(f)
            if r["inputs"] == "weather" and r["model"] == "moirai_14m" and int(r["step"]) == lead
        )
    assert len({row[0] for row in data}) == len(data) == 34
    points = [(round(32 + i * 466 / (len(data) - 1), 2), *r) for i, r in enumerate(data)]
    assert all(-0.1 <= y <= 25 for _, _, a, p in points for y in (a, p))
    values = escape(json.dumps(points, allow_nan=False, separators=(",", ":")))
    hide = "" if lead == 1 else " hidden"
    svg = [
        f'<svg class="plot" width="100%" viewBox="0 0 520 218" tabindex="0" '
        f'aria-label="提前 {lead} 个月，左右方向键查看每月数值" role="img" '
        f'data-values="{values}"{hide}>'
    ]
    for tick in range(0, 26, 5):
        y = 182 - tick * 6.8
        svg.append(
            f'<path d="M32 {y}H499" stroke="#dce6ea"/>'
            f'<text text-anchor="end" x="23" y="{y + 4}">{tick}</text>'
        )
    for i in (0, 11, 22, 33):
        x, date = points[i][:2]
        svg.append(
            f'<text text-anchor="middle" x="{x - 5 if i == 33 else x}" y="207">{date}</text>'
        )
    for col, color in [(2, "#21709E"), (3, "#E4791F")]:
        coords = [(p[0], round(182 - p[col] * 6.8, 2)) for p in points]
        path = "M" + " ".join(f"{x},{y}" for x, y in coords)
        if col == 2:
            svg.append(f'<path d="{path}V182H32Z" fill="{color}" opacity=".085"/>')
        dash = ' stroke-dasharray="5 4"' if col == 3 else ""
        svg.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.35" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash}/>'
        )
        for x, y in coords:
            if col == 2:
                svg.append(f'<circle cx="{x}" cy="{y}" r="2.9" fill="{color}"/>')
            else:
                svg.append(
                    f'<rect x="{x - 2.1:.2f}" y="{y - 2.1:.2f}" width="4.2" height="4.2" '
                    f'fill="white" stroke="{color}" stroke-width="1.6"/>'
                )
    svg.append('<path class="pointer" d="M0 12V185" visibility="hidden" stroke="#345766"/></svg>')
    return "".join(svg)


def lesson_list(chapters, offline):
    """Use the same titles, order and descriptions on the home and guide pages."""
    books = [chapter for chapter in chapters if chapter.number]
    guide = BeautifulSoup(offline, "html.parser").select_one("#syllabus")
    rows = guide.select("tbody tr:has(td:nth-child(3)) > td:first-child > a[href^='#lesson']")
    numbers = [entry["href"][1:] for entry in rows]
    if numbers != [chapter.key for chapter in books]:
        raise ValueError("README 课程链接的数量或顺序与 Notebook 不一致")
    labels = {}
    for entry, chapter in zip(rows, books, strict=True):
        title = " ".join(entry.get_text().split())
        if title != f"{chapter.number} {chapter.title}":
            raise ValueError(f"{chapter.number} 的 README 标题与 Notebook 不一致")
        cells = entry.find_parent("tr").find_all("td")
        if len(cells) != 3 or not cells[1].get_text().strip():
            raise ValueError(f"{chapter.number} 缺少课程简介或示例结果")
        labels[chapter.key] = cells[1].get_text().strip()

    filters = [
        f'<button data-group="all" aria-pressed="true">全部课程<span>{len(books)}</span></button>'
    ]
    lessons = []
    for start, (name, description, count) in reader.TOPICS.items():
        section = books[:count]
        del books[:count]
        if len(section) != count or section[0].number != start:
            raise ValueError(f"{name} 的课号或数量不正确")
        filters.append(
            f'<button data-group="{start}" aria-pressed="false">{name}<span>{count}</span></button>'
        )
        span = f"{start}–{section[-1].number}" if count > 1 else start
        lessons.append(
            f'<section class="topic" data-group="{start}">'
            f"<h3>{name}<small>{span}</small></h3>"
            f"<p>{description}</p>"
        )
        for c in section:
            lessons.append(
                f'<a href="learn.html#{c.key}" data-number="{c.number}" '
                f'data-tags="{escape(c.keywords())}"><b>{c.number}</b>'
                f"<span><strong>{escape(c.title)}</strong><small>{escape(labels[c.key])}</small></span>{ICON}</a>"
            )
        lessons.append("</section>")
    if books:
        raise ValueError("部分课程未归入主题")
    return "".join(filters), "".join(lessons)


def files_and_zip(out, version, wheel, offline):
    """Only distribute the reviewed manifest. Avoid notebooks' outputs on disk."""
    dest = out / "downloads"
    dest.mkdir()
    archive = dest / f"epiai-tutorials-{version}.zip"
    manifest = (HERE / "course-files.txt").read_text(encoding="utf-8").splitlines()
    assert len(set(manifest)) == len(manifest)
    assert wheel.name in {Path(f).name for f in manifest}
    assert sorted(COURSE.glob("*.ipynb")) == sorted(
        COURSE / f for f in manifest if f.endswith(".ipynb")
    )

    def write(z, name, data):
        item = zipfile.ZipInfo("Pipline/" + name, date_time=(2025, 1, 1, 0, 0, 0))
        item.external_attr = (0o40755 << 16 | 16) if name.endswith("/") else (0o100644 << 16)
        z.writestr(item, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=8)

    with zipfile.ZipFile(archive, "w") as z:
        for folder in ("models/", "outputs/", "data/processed/"):
            write(z, folder, b"")
        for name in manifest:
            f = COURSE / name
            assert f.resolve() == f and f.is_relative_to(COURSE) and ".." not in f.parts
            assert f.is_file() and not f.read_bytes().startswith(b"version https://git-lfs")
            write(z, name, f.read_bytes())
        write(z, reader.HTML, offline.encode())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(manifest) + 4
    shutil.copyfile(wheel, dest / wheel.name)
    (dest / "tutorials.html").write_text(offline, encoding="utf8", newline="\n")
    shutil.copyfile(COURSE / "EpiAI-科研绘图图册.html", dest / "gallery.html")
    shutil.copyfile(COURSE / "examples/practice_report.html", dest / "report.html")
    files = [
        (archive.name, "完整教程 · ZIP"),
        (wheel.name, f"EpiAI {version} · wheel"),
        ("tutorials.html", "28 课离线版"),
        ("gallery.html", "科研绘图图册"),
        ("report.html", "多地区示例报告"),
    ]
    ls, hashes = [], []
    for file, label in files:
        data = (dest / file).read_bytes()
        hashes.append(f"{hashlib.sha256(data).hexdigest()}  {file}\n")
        ls.append(
            f'<a href="downloads/{file}" download>{label}<small>{len(data) / 1e6:.2f} MB</small>{DOWN}</a>'
        )
    (dest / "SHA256SUMS.txt").write_text("".join(hashes), encoding="ascii", newline="\n")
    ls.append(
        '<a href="downloads/SHA256SUMS.txt">文件校验值 <small>SHA-256</small>' + ICON + "</a>"
    )
    return f"downloads/{archive.name}", "".join(ls)


def check(out):
    ids, links = {}, []
    for page in out.glob("*.html"):
        soup = BeautifulSoup(page.read_text(encoding="utf8"), "html.parser")
        anchors = [el["id"] for el in soup.select("[id]")]
        assert len(set(anchors)) == len(anchors), page
        ids[page] = set(anchors)
        if page.name == "learn.html":
            assert len(soup.select(".lesson-setup li:first-child a[href^='#guide-s']")) == 28
            assert len(soup.select(".ep-downloads a[download][href$='.zip']")) == 28
            assert soup.select_one('#data a[href="#raw"]')
            assert soup.select_one('#practice a[href="#boundaries"]')
            assert soup.select_one('#lessonD06 a[href="#lessonP01"]')
            assert soup.select_one('#lesson09 a[href="gallery.html#chart-06"]')
            assert soup.select_one('#ep-models tbody tr[data-model="rf"]')
            assert not re.search(r"\]\([^\n<]+\.ipynb\)", soup.get_text())
        if page.name == "gallery.html":
            assert len(soup.select('small:has(a[href^="learn.html#lesson"])')) == 12
        for el in soup.select("a[href],link[href],img[src],script[src],use[href]"):
            url = urlsplit(el.get("src") or el.get("href"))
            if url.scheme in {"data", "https", "http", "mailto"}:
                continue
            dest = (out / unquote(url.path)).resolve() if url.path else page
            if dest.is_dir():
                dest = dest / "index.html"
            assert dest.is_relative_to(out) and dest.is_file(), (page, url)
            if url.fragment:
                links.append((dest, unquote(url.fragment)))
    for dest, anchor in links:
        assert anchor in ids[dest], (dest, anchor)
    assert all(
        "lesson" + file.stem in ids[out / "learn.html"]
        for file in (out / "notebooks").glob("*.ipynb")
    )
    assert len(list((out / "notebooks").glob("*.ipynb"))) == 28
    print(f"Verified {len(ids)} pages, {len(links)} anchors and 28 notebooks")


def build(out, rev):
    assert re.fullmatch(r"[0-9a-f]{40}|local", rev)
    out.mkdir(parents=True, exist_ok=False)
    (out / "notebooks").mkdir()
    (wheel,) = (COURSE / "packages").glob("*.whl")
    version = wheel.name.split("-")[1]
    assert wheel.name in (COURSE / "requirements.txt").read_text(encoding="utf8")
    chapters = reader.read_chapters(COURSE)
    offline = reader.compose(chapters)
    reader.verify(offline, chapters, COURSE)
    for c in chapters:
        if c.number:
            shutil.copyfile(COURSE / c.file, out / "notebooks" / (c.number + ".ipynb"))
    archive, files = files_and_zip(out, version, wheel, offline)
    render_pages(COURSE, out, offline, archive, rev)
    filters, lessons = lesson_list(chapters, offline)
    gallery = BeautifulSoup((out / "gallery.html").read_text(encoding="utf8"), "html.parser")
    plates = []
    for n in (3, 6, 7, 11):
        tag = gallery.select_one(f"#chart-{n:02d} figure img")
        target = tag["src"]
        title = escape(tag["alt"])
        plates.append(
            f'<a href="gallery.html#chart-{n:02d}"><img src="{target}" alt="" loading="lazy">'
            f"<span>{title}{ICON}</span></a>"
        )
    buttons = "".join(
        f'<button aria-pressed="{str(i == 1).lower()}">提前 {i} 个月</button>' for i in range(1, 4)
    )
    home = (HERE / "index.html").read_text(encoding="utf8")
    fields = {
        "NAV": navigation("home"),
        "REPO": REPO,
        "V": version,
        "ZIP": archive,
        "FILTERS": filters,
        "LESSONS": lessons,
        "FILES": files,
        "LEADS": buttons,
        "CHARTS": "".join(chart(i) for i in range(1, 4)),
        "PLATES": "".join(plates),
        "REV": rev[:7],
        "REV_URL": REPO + ("/commit/" + rev if rev != "local" else ""),
    }
    for name, value in fields.items():
        home = home.replace("@@" + name + "@@", value)
    assert "@@" not in home
    (out / "index.html").write_text(home, encoding="utf8")
    (out / "version.json").write_text(
        json.dumps({"commit": rev, "version": version, "archive": archive}), encoding="utf8"
    )
    styles = (HERE / "site.css").read_text(encoding="utf8") + nav_css()
    (out / "site.css").write_text(styles, encoding="utf8")
    script = (HERE / "site.js").read_text(encoding="utf8")
    (out / "site.js").write_text(reader.SEARCH + "\n" + script, encoding="utf8")
    check(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="A new, empty output path")
    parser.add_argument("--rev", default=os.getenv("GITHUB_SHA", "local"))
    args = parser.parse_args()
    build(args.out.resolve(), args.rev)
