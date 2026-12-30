# EpiAI 0.9 科研绘图指南

已有 `task.backtest()` 的结果时，调用 `result.plot_predictions(entity="001", step=1)` 就能查看预测。多数单图也可以通过 `viz.plot_predictions(result, ...)` 绘制。两种写法都返回 Matplotlib 的 `Axes`，可以继续加注释。组合图返回 `Figure`。在脚本里用 `plt.show()` 显示，或用 `viz.savefig` 保存。

## 1　准备一份能重复计算的回测结果

依次运行下列代码。示例使用 EpiAI 基础依赖，生成两个地区各 72 个月的模拟数据。A 组只看历史病例，B 组增加历史气温。两组随机森林在相同的起点预测未来三个月，参照值是去年同月的病例数。

```python
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from EpiAI import BacktestResult, ForecastTask, viz
from EpiAI.dataset import TimeSplit

rng = np.random.default_rng(42)
dates = pd.date_range("2018-01-01", periods=72, freq="MS")
wave = np.sin(2 * np.pi * np.arange(len(dates)) / 12)
panel = pd.concat([
    pd.DataFrame({
        "region": code, "time": dates,
        "cases": rng.poisson(level + 4 * wave),
        "temp": 18 + 8 * wave + rng.normal(size=len(dates)),
    })
    for code, level in [("001", 8), ("002", 14)]
], ignore_index=True)
task = ForecastTask(
    panel, target="cases", features=["cases", "temp"], entity_col="region",
    time_col="time", freq="MS", lookback=12, horizon=3,
    split=TimeSplit(train_ratio=0.6, val_ratio=0.2),
)
result = task.backtest(
    ["rf"], groups={"A": ["cases"], "B": ["cases", "temp"]}, mode="pooled",
    coverage="complete", season=12,
    model_params={"rf": {"rf_params": {"n_estimators": 30, "random_state": 42}}},
)
out = Path("epiai_figures")
ax = result.plot_predictions(entity="001", group="B", step=1)
viz.savefig(ax, out / "first.pdf")
plt.show()
```

横轴是目标月。`step=1` 表示提前一个月预测。`coverage="complete"` 让各步长共用具有完整三步真值的起点。改为 `first_step` 能保留更多末期的一步记录，两种口径的样本量可能不同。

## 2　按研究问题选图

下表的 `result` 来自上面的例子。`entity`、`target`、`models`、`group` 和 `mode` 分别筛选地区、目标、模型、输入组和训练方式。多目标数据请显式指定 `target`。默认按病例数标注的函数可以用 `unit="kg"` 等参数更换单位。

| 问题 | 调用 | 读图要点 |
| --- | --- | --- |
| 一地的历史预测准吗 | `result.plot_predictions(entity="001", group="B")` | 黑线为观测，紫色虚线为已有的季节基线 |
| 怎样展示未来三个月 | `viz.plot_forecast(hist, future)` | 截止线之后是未来预测，见第 3 节 |
| 两个方案在哪些月份不同 | `result.plot_comparison(entity="001", step=1)` | 可比较多个模型，或同一模型的不同输入 |
| 哪个方案整体误差小 | `result.plot_ranking(metric="mae")` | 先在各地区各步长内算误差，再等权平均 |
| 提前期与误差有什么关系 | `result.plot_horizon(metric="rmse")` | 同一步长内各地区等权，也可选 `mae` 或 `smape` |
| 加入气温有帮助吗 | `result.plot_feature_gain(reference="A")` | 同模型、同训练方式配对。A 组 MAE 减去 B 组 MAE，正值表示改善 |
| 训练到哪一轮较好 | `viz.plot_learning_curve(history)` | 需要训练日志，见第 3 节 |
| 高值是否常被低估 | `result.plot_scatter(entity="001", step=1)` | 落在等值线下方的点表示低估 |
| 连续几个月出现偏差 | `result.plot_residuals(entity="001", step=1)` | 残差为预测减实测，负值表示低估 |
| 峰值有多大偏差 | `result.plot_peak_error(entity="001", step=1)` | 默认比较实测峰月的偏差，`kind="timing"` 显示预测峰出现得早或晚 |
| 哪些地区的远期误差较高 | `result.plot_heatmap(group="B", columns="step")` | 每行一个地区，缺失格不补零 |
| 误差集中在哪里 | `result.plot_map(group="B", step=1)` | 未提供区域边界时，画各地区的点图 |

增益只比较有对应参照的方案。若要定位具体月份，可用 `result.plot_feature_gain(entity="001", step=1, by="month")`。高峰并列时取最早的一个。全零或恒定观测没有可区分的峰值。峰值时间差为正表示预测偏晚。

## 3　未来预测和训练过程需要各自的数据

先用去年同月的值做一次简单的未来推算。用自己的预测时，把 `seasonal` 换成模型输出列名。历史与未来日期不能重叠。多地区输入要在两张表中保留地区列，并指定 `entity_col` 和 `entity`。

```python
hist = task.series("001").tail(24)
future = pd.DataFrame({
    "time": pd.date_range(hist.time.iloc[-1] + pd.offsets.MonthBegin(), periods=3, freq="MS"),
    "seasonal": hist.cases.iloc[-12:-9].to_numpy(),
})
viz.plot_forecast(hist, future, model_cols=["seasonal"], style="presentation")
plt.show()
```

模型若提供预测区间，未来预测表中每个模型的上下界列名为 `模型名_lo` 和 `模型名_hi`。回测长表使用 `lower` 和 `upper`。只提供点预测时不会自动估计区间，图注需自行说明上下界的含义和覆盖水平。

以下损失曲线使用模拟日志。实际训练时可以直接传 `TrainResult`。若回测含多份训练记录，用 `list(result.histories)` 查看键，再用 `result.plot_learning_curve(key=...)` 选一份。随机森林没有逐轮神经网络损失。

```python
history = {"train_loss": [1.2, 0.9, 0.7, 0.5], "val_loss": [1.3, 1.0, 0.9, 1.1]}
viz.plot_learning_curve(history, style="report")
plt.show()
```

## 4　地图与模型比较矩阵

```python
result.plot_map(group="B", step=1, metric="prediction", unit="cases")
result.plot_heatmap(entity="001", rows="scheme", columns="step", unit="cases")
plt.show()
```

第一张图取各地区共同拥有的最近目标月。绘制分区图时，传入 `boundary="regions.geojson"` 和 `region_col="region_id"`。GeoJSON 应为 `FeatureCollection`，每个地区有唯一文本编码，几何类型为 `Polygon` 或 `MultiPolygon`。检查前导零和边界年份。未选区域显示灰色。图形直接使用原坐标，不执行投影或拓扑修复。合成示意边界须显式指定 `demo=True`。

## 5　组图、配色与导出

`paper` 适合论文，`presentation` 放大汇报字体，`report` 适合报告。`lang="auto"` 检查本机中文字体，缺少支持时使用英文。可指定 `"zh"` 或 `"en"`。`width="single"` 与 `"double"` 分别对应 90 mm 和 180 mm，也可传正数毫米值。按投稿要求复核最终尺寸。

```python
fig = result.plot_evaluation(entity="001", step=1, width="double", lang="en")
viz.savefig(fig, out / "summary", formats=["svg", "png"], dpi=300)
plt.show()

fig, panels = viz.subplots(1, 2, figsize=(8, 3.5), lang="en")
result.plot_scatter(entity="001", group="B", ax=panels[0], lang="en")
result.plot_residuals(entity="001", group="B", ax=panels[1], lang="en")
viz.panel_labels(panels)
viz.savefig(fig, out / "diagnostics.pdf")
plt.show()
```

自动组合图最多选四个方案，依次展示单地曲线、分步误差和协变量增益。没有匹配的参照组时，最后一幅改画残差。`viz.COLORS` 和 `viz.PALETTE` 提供默认 13 色。用 `palette=["#21709E", "#E4791F"]` 可覆盖颜色序列。自定义 Matplotlib 代码可放在 `with viz.style_context(style="paper", lang="en"):` 块中，退出后恢复全局设置。

## 6　换环境后直接出图

```python
result.export(out / "backtest")
saved = BacktestResult.load(out / "backtest", task=task)
saved.export_figures(
    out / "regional", preset="regional", entity="001", step=1,
    formats=["png"], dpi=150, lang="en",
)
```

`single` 导出单地诊断，`comparison` 加入排名和峰值图，`regional` 再加地区热图和首个方案的分区图或点图。批量曲线取筛选后的前四个方案，顺序来自结果表。用 `models`、`group` 和 `mode` 先缩小范围。批量出图还生成 `source-data.csv`、`captions.md` 和 `figures.json`。清单会记录缺少配对输入时跳过的图。省略 `formats` 时默认保存 PDF、SVG 和 PNG。批量导出不会重新训练，也不能从汇总得分还原训练日志。

已有其他工具生成的逐条预测时，可以通过 `viz.from_frame` 接入。下面演示如何指定原表中的列名。

```python
records = result.predictions.rename(columns={"entity": "area", "prediction": "estimate"})
other = viz.from_frame(records, entity="area", prediction="estimate")
assert len(other.predictions) == len(records)
```

准备数据时，一行对应一个方案、地区、预测起点、目标日期、预测步和目标变量。保留 `actual` 与 `prediction` 的原始单位。跨方案比较时，目标日期、真值与基线必须对齐。对不规则日期保留 `as_of`，不要用行号推算起点。


多于四个方案时，可用 `viz.subplots` 按模型或输入组分面，再把每个坐标轴传给 `plot_comparison(ax=...)`。这样可以保留相同的时间范围和纵轴刻度。批量导出的 `figures.json` 会记录时间范围、地区数、各步长、每个方案的样本量，以及实际用于曲线的方案。
