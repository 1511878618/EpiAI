"""把 P07 的图和评分表写进一个可离线阅读的 HTML 文件。"""

from base64 import b64encode
from html import escape

FAMILIES = {"Stat": "统计模型", "ML": "机器学习", "DL": "深度学习", "TSFM": "时间序列基础模型"}
MODES = {"local": "逐地区训练", "pooled": "联合训练", "zero_shot": "零样本预测"}
MODELS = {"ets": "ETS", "rf": "随机森林", "lstm": "LSTM", "chronos_21m": "Chronos"}
GROUPS = {"A": "仅历史病例", "B": "病例与历史气象", "C": "病例与全部所选协变量"}
TITLES = ["逐月预测", "步长与地区差异", "方案排名与输入对照", "高峰误差", "地区分布"]


def _summary(ranking):
    """按未舍入的分数比较，允许多个方案并列。"""
    minimum = ranking.mean_mae.min()
    best = ranking.loc[ranking.mean_mae == minimum]
    if len(best) == 1:
        row = best.iloc[0]
        model = MODELS.get(row.model, row.model)
        mode = MODES.get(row["mode"], row["mode"])
        subject = f"{model}（{row.group} 组，{mode}）的平均 MAE 最低"
    else:
        subject = f"共有 {len(best)} 种方案并列第一，平均 MAE"
    gain = best.iloc[0].mean_gain
    comparison = "与去年同期基线相同"
    if gain != 0:
        direction = "低" if gain > 0 else "高"
        amount = f"{abs(gain):.3f}" if abs(gain) >= 0.001 else "不足 0.001"
        comparison = f"比去年同期基线{direction} {amount} 例"
    better = (ranking.mean_gain > 0).sum()
    return (
        f"{subject}，为 {minimum:.3f} 例，{comparison}。"
        f"{len(ranking)} 种方案中，{better} 种的平均 MAE 低于基线。"
    )


def _ranking_table(ranking):
    columns = ["rank", "family", "model", "group", "mode", "mean_mae", "mean_rmse", "mean_gain"]
    table = ranking[columns].replace({"family": FAMILIES, "mode": MODES})
    table.columns = ["排名", "模型类别", "模型注册名", "输入组", "建模方式",
                     "平均 MAE", "平均 RMSE", "较基线的 MAE 改善量"]
    return table.to_html(index=False, border=0, escape=True, float_format="{:.3f}".format)


def _render(label, run, period, regions, records, groups, ranking, choices, area, step, figures):
    models = "、".join(MODELS.get(key, key) for key in choices)
    page = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>EpiAI · 多地区预测回测</title>
    <style>
    body{margin:0;background:#f1f5f4;color:#183a40;font:16px/1.75 system-ui,sans-serif}
    main{max-width:1000px;margin:auto;padding:4vw}header{background:#21709E;color:white;padding:28px}
    h1{line-height:1.3}h2{font-size:1.18em}section{margin:24px 0;background:white;padding:22px}
    img{display:block;width:100%;height:auto}div{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}
    td,th{padding:8px;text-align:right;white-space:nowrap;border-bottom:1px solid #d7e5e4}
    th{background:#A1C7DC}tr:nth-child(2n){background:#f6f9f8}small,li{overflow-wrap:anywhere}
    a{color:inherit;text-underline-offset:3px}section{scroll-margin-top:90px}
    @media print{body{background:white}section{break-inside:avoid}header{color:#173a40;background:white}main{padding:0}}
    </style><main><header>"""]
    page.append(f"<small>EpiAI · {label} · 实验 {escape(run)}</small><h1>多地区月度病例预测回测报告</h1>")
    page.append(f"<p>{escape(period)}　｜　{regions} 个地区　｜　{len(ranking)} 种方案　｜　{records:,} 条预测</p>")
    page.append(f'<p><strong>回测结果</strong>　{escape(_summary(ranking))} '
                '<a href="#ranking">查看全部方案</a></p></header>')
    page.append(
        "<h2>如何比较这些方案</h2>"
        "<p>每种方案由模型、输入组和建模方式共同确定。按地区、预测起点和步长对齐记录，"
        "先计算每个地区、每个步长的平均绝对误差（MAE），再等权平均。"
        "基线用去年同月的病例数预测当月。排名仅反映本次留出期的表现。</p>"
        "<p>统计模型在每个预测起点重新拟合。机器学习和深度学习模型在回测期间保持参数不变。"
    )
    if ranking.family.eq("TSFM").any():
        page.append("时间序列基础模型使用预训练权重进行零样本预测。")
    page.append(f"</p><p>逐月曲线选取地区 {escape(str(area))}，提前 {step} 个月预测，"
                f"比较 {escape(models)}。以下输入组来自 P01 的实验配置。</p><ul>")
    for name, columns in groups.items():
        description = GROUPS.get(name, "")
        page.append(f"<li>{escape(name)} 组（{description}）　<code>{escape(', '.join(columns))}</code></li>")
    page.append("</ul>")
    for title, caption, img in figures:
        page.append(f'<section><h2>{title}</h2><img src="data:image/png;base64,{img}" '
                    f'alt="{escape(title)}"><p>{escape(caption)}</p></section>')
    page.append(
        '<section id="ranking"><h2>全部方案</h2>'
        "<p>表中误差的单位为例。MAE 和均方根误差（RMSE）越小越好。"
        "改善量等于基线 MAE 减去方案 MAE，正值表示误差减小。"
        "排名按舍入前的平均 MAE 计算。</p>"
        '<div tabindex="0" role="region" aria-label="方案评分表">'
        + _ranking_table(ranking)
        + "</div><p>数据来源为同一实验的 P06 评分汇总表 <code>ranking.csv</code> "
        "和逐月预测表 <code>predictions.csv</code>。各表的校验值见 <code>P06/manifest.json</code>。</p>"
        "</section></main></html>"
    )
    return "".join(page)


def write_report(x, bt, ranking, choices, area, step, charts, out):
    label = "合成教学数据" if x.card["synthetic"] else "自建数据"
    period = bt.month.min().strftime("%Y-%m") + " 至 " + bt.month.max().strftime("%Y-%m")
    figures = []
    for key, caption in charts:
        image = b64encode((out / (key + ".png")).read_bytes()).decode("ascii")
        figures.append((TITLES[int(key[:2]) - 1], caption, image))
    html = _render(label, x.root.name, period, len(x.areas), len(bt), x.groups,
                   ranking, choices, area, step, figures)
    report = out / "report.html"
    report.write_text(html, encoding="utf-8")
    return report
