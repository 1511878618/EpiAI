"""Task routes and references shared by the online and offline readers."""

import re
from html import escape

from bs4 import BeautifulSoup

# Keep the original guide-sN links valid when readers open a saved section.
GUIDES = {
    "课程目录与内核选择": "syllabus",
    "接入自有数据": "data",
    "多地区回测与报告生成": "practice",
    "科研绘图与图像导出": "figures",
    "本地多地区预测服务": "api",
    "高级模型与 TSFM 环境": "kernels",
    "模型调用参数": "parameters",
    "常见问题与排查方法": "faq",
    "数据与结果的适用范围": "scope",
}
START = {"00": "生成预测", "02": "回测误差", "04": "比较模型"}
ROUTES = {
    "guide": [("lesson00", "运行首次预测"), ("data", "使用自己的数据"), ("faq", "排查安装问题")],
    "00": [("lesson02", "用历史数据评估误差"), ("lesson01", "改用自己的月报")],
    "01": [
        ("lesson02", "仅使用病例数"),
        ("lesson03", "加入气象变量"),
        ("lessonD01-s5", "选择多地区模板"),
    ],
    "02": [("lesson04", "继续比较模型"), ("lesson03", "先评估气象变量")],
    "04": [
        ("lesson09", "选择其他模型"),
        ("lesson05", "联合训练多个地区"),
        ("lesson06", "保存和更新模型"),
    ],
    "05": [("lesson08", "使用默认模型部署服务"), ("lessonP01", "比较多地区模型")],
    "08": [("service", "查看预测接口源码"), ("api", "启动本机服务")],
    "D01": [("lessonD06", "使用 T3 或 T4 生成数据集"), ("lessonD02", "从原始记录开始整理")],
    "D06": [("lessonP01", "加载数据并比较多类模型"), ("lesson05", "使用自建数据训练 XGBoost")],
    "09": [("models", "筛选模型能力"), ("lesson14", "使用上海示例比较四类模型")],
    "13": [("lesson14", "比较四类模型"), ("lessonP05", "复用权重预测多个地区")],
    "14": [("lessonP01", "改用多地区数据"), ("lessonD01-s5", "选择数据模板")],
    "P01": [
        (f"lessonP0{i}", name)
        for i, name in enumerate(("传统统计", "机器学习", "深度学习", "时间序列基础模型"), 2)
    ],
    "P02": [("lessonP03", "继续机器学习回测"), ("practice", "查看报告所需结果")],
    "P03": [("lessonP04", "继续深度学习回测"), ("figures", "导出图表")],
    "P04": [("lessonP06", "已完成 P02–P04，汇总评分"), ("lessonP05", "另加入预训练模型")],
    "P05": [("lessonP06", "汇总 P02–P05 的结果")],
    "P07": [
        ("lessonP01", "更换地区或数据集"),
        ("figures", "选择图表与导出格式"),
        ("boundaries", "替换地图边界"),
    ],
    "data": [("lesson01", "单城市月报"), ("lessonD01-s5", "多地区月表"), ("lessonD01", "原始资料")],
    "practice": [("lessonP01", "配置实验"), ("lessonP07", "导出报告")],
    "kernels": [("models", "查看模型能力表"), ("lesson09", "学习选型")],
    "faq": [("guide", "返回安装说明"), ("lesson00", "运行第 00 课")],
}
EXTRA = {
    "00": "首次使用 新手 快速入门 安装 环境 随机森林 RF 预测曲线 绘图 plot_forecast",
    "01": "自有数据 自己的数据 自建数据 单城市 月报 数据接入 CSV 缺失 缺月",
    "02": "快速入门 单城市 单变量 随机森林 RF 评估 MAE 平均绝对误差 时间切分",
    "03": "历史协变量 多变量 单目标 气温 气象 增益 plot_feature_gain",
    "04": "快速入门 误差评估 MAE 平均绝对误差 绘图 残差 可视化 backtest compare plot_residuals",
    "05": "模型保存 保存模型 联合训练 pooled XGBoost",
    "06": "模型保存 模型加载 ModelVault",
    "07": "误报 漏报 召回率 混淆矩阵",
    "08": "模型部署 API FastAPI",
    "D01": "自有数据 自己的数据 自建数据 数据接入 多地区 CSV 模板 T1 T2 T3 T4",
    "D02": "自有数据 月报 日报 缺失",
    "D05": "数据集 面板 数据合并",
    "D06": "多地区 自建数据 from_dataset",
    "09": "单变量 多变量 多目标 注册表 list_models 协变量",
    "11": "绘图 plot_feature_gain MAE 增益",
    "12": "绘图 学习曲线 训练损失 plot_learning_curve",
    "13": "多目标 TSFM 预训练权重",
    "14": "MAE 热图 比较模型 plot_heatmap",
    "P01": "自建数据 多地区 数据接入 实验配置 from_dataset",
    "P06": "MAE 平均绝对误差 模型排名 评分",
    "P07": "绘图 可视化 地图 热图 plot_heatmap plot_map 报告 批量导出",
}


def route_links(key):
    links = []
    for dest, label in ROUTES.get(key, []):
        code = dest.removeprefix("lesson").split("-")[0] if dest.startswith("lesson") else ""
        links.append(f'<a href="#{dest}">{code} {escape(label)} →</a>')
    if not links:
        return ""
    return '<nav class="routes" aria-label="相关任务">' + "".join(links) + "</nav>"


def steps(number):
    if number not in START:
        return ""
    items = []
    for n, name in START.items():
        current = ' aria-current="step"' if n == number else ""
        items.append(f'<a href="#lesson{n}"{current}>{n} {name}</a>')
    return '<nav class="steps" aria-label="快速入门">' + " → ".join(items) + "</nav>"


def split_guide(guide, chapter_type):
    """Separate the README into task pages without changing existing heading ids."""
    soup = BeautifulSoup(guide.body, "html.parser")
    by_id = {ref: label for _, ref, label in guide.sections}
    chunks = [guide]
    guide.body = ""
    parts = []
    for element in soup.contents:
        if element.name == "h2" and by_id[element["id"]] in GUIDES:
            chunks[-1].body = "".join(parts)
            name = by_id[element["id"]]
            chunks.append(chapter_type(GUIDES[name], "", name))
            parts = [f'<span class="old-anchor" id="{element["id"]}"></span>']
        else:
            parts.append(str(element))
    chunks[-1].body = "".join(parts)
    assert len(chunks) == len(GUIDES) + 1
    guide.body += (
        '<nav class="routes" aria-label="常用参考">'
        '<a href="#syllabus">课程与内核</a><a href="#kernels">高级环境</a>'
        '<a href="#models">模型能力</a><a href="#figures">科研绘图</a>'
        '<a href="#practice">多地区报告</a></nav>'
    )
    headings = guide.sections
    for part in chunks:
        part.sections = [
            h
            for h in headings
            if f'id="{h[1]}"' in part.body and f'class="old-anchor" id="{h[1]}"' not in part.body
        ]
    return chunks


def enrich(chapter):
    """Add context without touching code cells, printed output or existing links."""
    soup = BeautifulSoup(chapter.body, "html.parser")
    if chapter.number:
        kernel = soup.select_one(".lesson-setup li")
        label = kernel.strong
        name = kernel.get_text(strip=True).removeprefix(label.get_text())
        dest = "23" if "TSFM" in name else "22" if "Advanced" in name else "1"
        for sibling in list(label.next_siblings):
            sibling.extract()
        link = soup.new_tag("a", href="#guide-s" + dest, title="查看内核安装步骤")
        link.string = name
        kernel.append(link)
    for a in soup.select('a[href="#guide"]'):
        if a.get_text(strip=True) == "README":
            a["href"] = {"13": "#guide-s23", "08": "#api"}.get(chapter.number, "#guide-s1")
    for node in list(soup.find_all(string=re.compile(r"第\s*\d\d\s*课|[PD]0[1-7]"))):
        if node.find_parent(["a", "pre", "code", "script", "style", "h2", "h3", "h4"]):
            continue
        offset = 0
        for match in re.finditer(
            r"第\s*(0\d|1[0-4])\s*课|(?<![A-Za-z0-9_./])([DP]0[1-7])(?![A-Za-z0-9_./])", str(node)
        ):
            number = match[1] or match[2]
            if number in (chapter.number, "D07"):
                continue
            anchor = soup.new_tag("a", href="#lesson" + number)
            anchor.string = match[0]
            if offset < match.start():
                node.insert_before(str(node)[offset : match.start()])
            node.insert_before(anchor)
            offset = match.end()
        if offset:
            node.replace_with(str(node)[offset:])
    if chapter.number == "13":
        for a in soup.select('a[href="#guide-s21"]'):
            a["href"] = "#guide-s23"
    if chapter.number == "09":
        for td in soup.select("tr td:first-child"):
            text = td.get_text(strip=True)
            if re.match(r"^1[0-4]\s", text) and not td.find("a"):
                link = soup.new_tag("a", href="#lesson" + text[:2])
                link.string = text
                td.clear()
                td.append(link)
    if chapter.number == "D01":
        for table in soup.select("table"):
            if "后续课程" in table.get_text():
                table["class"] = "templates"
    chapter.body = str(soup)
