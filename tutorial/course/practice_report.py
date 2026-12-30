"""把 P07 的图和评分表写进一个可离线阅读的 HTML 文件。"""


def write_report(x, bt, ranking, choices, area, step, charts, out):
    from base64 import b64encode
    from html import escape
    label = "合成教学数据" if x.card["synthetic"] else "自建数据"
    models = "、".join(choices)
    period = bt.month.min().strftime("%Y-%m") + " 至 " + bt.month.max().strftime("%Y-%m")
    page = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>EpiAI · 多地区预测回测</title>
    <style>
    body{margin:0;background:#f1f5f4;color:#183a40;font:16px/1.75 system-ui,sans-serif}
    main{max-width:1000px;margin:auto;padding:4vw}header{background:#21709E;color:white;padding:28px}
    h1{line-height:1.3}h2{font-size:1.18em}section{margin:24px 0;background:white;padding:22px}
    img{display:block;width:100%;height:auto}div{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}
    td,th{padding:8px;text-align:right;white-space:nowrap;border-bottom:1px solid #d7e5e4}
    th{background:#A1C7DC}tr:nth-child(2n){background:#f6f9f8}small{overflow-wrap:anywhere}
    @media print{body{background:white}section{break-inside:avoid}header{color:#173a40;background:white}main{padding:0}}
    </style><main><header>"""]
    page.append(f"<small>EpiAI · {label} · {escape(x.root.name)}</small><h1>多地区月度病例预测回测</h1>")
    page.append(f"<p>{period}　｜　{len(x.areas)} 地区　｜　{len(ranking)} 种方案　｜　{len(bt):,} 条预测</p>")
    page.append(f"<p>示例地区 {escape(area)}，提前 {step} 个月。病例组曲线选取 {escape(models)}。</p></header>")
    page.append("<p>记录按地区、预测起点和步长配对。排名对每个地区和步长的 MAE 等权平均。"
                "A 组仅病例，B 组增加气象，C 组加入所选协变量。只列有相应输入的组。"
                "统计模型逐起点重估，ML 与 DL 固定权重，TSFM 使用预训练权重。结果仅描述本次历史留出。</p>")
    page.append("<ul>"+"".join(f"<li>{key} 组　{escape(', '.join(cols))}</li>"
                               for key,cols in x.groups.items())+"</ul>")
    titles = ["逐月预测","步长与地区差异","方案排名与输入对照","高峰误差","地区分布"]
    for key,caption in charts:
        img = b64encode((out/(key+".png")).read_bytes()).decode("ascii")
        title = titles[int(key[:2])-1]
        page.append(f'<section><h2>{title}</h2><img src="data:image/png;base64,{img}" alt="{title}"><p>{escape(caption)}</p></section>')
    table = ranking[["rank","family","model","group","mode","mean_mae","mean_rmse","mean_gain"]].copy()
    table.columns = ["排名","类别","模型","输入","方式","平均 MAE","平均 RMSE","比去年同期少错的例数"]
    page.append("<section><h2>全部方案</h2><div>"+table.round(3).to_html(index=False,border=0,escape=True)
                +"</div></section></main></html>")
    report = out/"report.html"
    report.write_text("".join(page),encoding="utf-8")
    return report
