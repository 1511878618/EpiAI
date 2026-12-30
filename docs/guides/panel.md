# 多地区预测与滚动评估

三家门店各有 93 个月的记录。用过去 12 个月的销量和客流量预测未来 3 个月的销量。加入客流量能否降低误差？提前 3 个月预测时，模型能否胜过直接使用去年同月销量？

在 EpiAI 0.8 源码根目录，用已激活的 conda 环境运行 `python -m pip install -e ".[ts]"`。下列代码按顺序执行。标有“可选”的小节可以跳过。

## 1. 准备一张长表

一行代表一家门店的一个月。`store` 标识门店，`month` 是月初日期，`MS` 表示每月月初。用自己的数据时，检查每家门店是否有重复或缺失的月份，保留编号开头的零。

```python
from pathlib import Path
import numpy as np
import pandas as pd
from EpiAI import BacktestResult, ForecastTask, ModelVault
from EpiAI.dataset import TimeSplit

rng = np.random.default_rng(42)
dates = pd.date_range("2015-01-01", periods=93, freq="MS")
m = np.arange(len(dates))
frames = []
for i, store in enumerate(["001", "002", "003"]):
    visits = 120 + 20*i + 30*np.sin(2*np.pi*m/12) + rng.normal(0, 8, len(m))
    previous = np.r_[visits[0], visits[:-1]]
    sales = np.rint(0.6*previous + rng.normal(0, 4, len(m)))
    frames.append(pd.DataFrame(dict(store=store, month=dates, sales=sales, visits=visits)))
data = pd.concat(frames, ignore_index=True)

split = TimeSplit(train_end=dates[55], val_end=dates[74])
task = ForecastTask(
    data, target="sales", features=["sales", "visits"],
    time_col="month", entity_col="store", freq="MS",
    lookback=12, horizon=3, split=split,
)
print(task.series("001").head())
```

每店前 55 个月用于训练，接着 19 个月用于验证，最后 19 个月用于测试。`train_end` 是验证期首月，`val_end` 是测试期首月。做预测时只能使用预测起点及以前已取得的数据。

### 只有一条序列时

取出一家门店，省略 `entity_col` 即可。后续的 `calendar()` 和 `backtest()` 用法相同，结果中的 `entity` 为 `"series"`。

```python
single = ForecastTask(
    task.series("001").drop(columns="store"), target="sales",
    time_col="month", freq="MS", lookback=12, horizon=3, split=split,
)
assert len(single.calendar(coverage="first_step")) == 19
```

## 2. 先核对预测日期

`as_of` 是最后一个已知月份，`target_time` 是要预测的月份，`step` 表示提前几个月。每家门店独立取历史，因此测试首月就可以使用此前 12 个月的记录。

```python
plan = task.calendar(coverage="complete", season=12)
print(plan.head(3))
assert len(plan) == 153
assert len(task.calendar(coverage="first_step")) == 57
bundle = task.build_bundle()
assert (bundle.n_train, bundle.n_val, bundle.n_test) == (123, 51, 51)
```

| 评估方式 | 每店预测起点数 | 三店合计 |
| --- | ---: | ---: |
| `complete`，每个起点都能核对未来 3 个月 | 19 − 3 + 1 = 17 | 51 个窗口，153 条预测 |
| `first_step`，只核对下一个月 | 19 | 57 条预测 |

两种方式的第 1 步也覆盖不同的月份。比较模型时要固定评估方式。`season=12` 增加去年同月的销量作为参照。

## 3. 用相同日期比较四类模型

### 传统统计模型与机器学习

ETS 每次用单店截至预测起点的销量重新拟合。随机森林（RF）把三家门店的训练窗口放在一起拟合，每个窗口仍只含一家店的历史。改成 `mode="local"` 就会逐店训练。两组 RF 输入分别用来衡量只看销量、再加上客流量时的误差。

```python
options = dict(coverage="complete", season=12)
history = {"history": ["sales"]}
inputs = {**history, "with_visits": ["sales", "visits"]}

stat = task.backtest("ets", groups=history, **options)
ml = task.backtest("RF", mode="pooled", groups=inputs, **options)
runs = [stat, ml]
```

### 深度学习（可选）

安装 `python -m pip install -e ".[torch]"`。这里用多层感知机（MLP）演示短训练。标准化参数只从训练集估计，结果会还原到销量单位。

```python
dl = task.backtest(
    "MLP", groups=inputs, mode="pooled", standardize=True, seed=42,
    trainer_params={"device": "cpu", "optimizer_config": {"max_epochs": 5}},
    **options,
)
runs.append(dl)
```

### 时间序列基础模型 TSFM（可选）

安装 `python -m pip install -e ".[tsfm-chronos]"`。把路径换成已下载的完整 Chronos T5 Mini 权重目录。这个示例直接用每店最近 12 个月的销量推理，不训练模型。

```python
from EpiAI import get

chronos = get("chronos_21m")(model_path="weights/chronos-t5-mini", device="cpu")
chronos.load_weights()
tsfm = task.backtest(
    {"chronos_21m": chronos}, mode="zero_shot", groups=history, context=12, **options,
)
runs.append(tsfm)
```

四个例子都预测一个目标。RF 和 MLP 可以使用多个历史变量。统计模型的滚动评估目前只接受单一目标自身的历史，Chronos 示例同样使用单变量。统计模型和 TSFM 请直接传入原始数据，避免在任务上设置变换或开启 `standardize`。

如果分两个环境，先在安装了统计模型和 PyTorch 的环境里执行前面的示例，运行 `BacktestResult.combine(runs).export("store_example/trained")`。切换到 TSFM 环境，重跑第 1 节重建 `task`，执行统计模型示例里定义 `options`、`history` 和 `inputs` 的前三行。接着用 `runs = [BacktestResult.load("store_example/trained", task=task)]` 读回前三类结果，再运行 Chronos 示例和第 4 节。两个环境要使用同一工作目录。

## 4. 看误差、画图、保存结果

```python
result = BacktestResult.combine(runs)
scores = result.scores(by=["store", "step"])
print(scores.loc[scores.step == 3, ["store", "model", "group", "n", "mae", "gain"]])

out = result.export(Path("store_example") / "evaluation")
restored = BacktestResult.load(out, task=task)
ax = restored.plot_predictions(entity="001", step=3)
ax.figure.savefig(out / "store_001_step3.png", dpi=150)
```

先看同一家店、同一步长的 `mae`，它表示平均差了多少件。`gain` 等于去年同月基线的 MAE 减去模型 MAE，正值表示模型误差更小。

例如，示例数据的一次运行中，001 店提前 3 个月预测时，RF 只看销量平均差 3.98 件，加入客流量后平均差 3.72 件，比去年同月基线少差约 1.64 件。这只是这家店 17 个起点上的结果，其他门店和步长要分别查看。

`evaluation` 目录包含逐条预测、评分、运行耗时和校验清单。加载时传入 `task` 会核对原始数据和切分配置。合并结果还要求评估日期、观测值和基线设置一致。

## 5. 重训并预测未来

评估目录不包含模型权重。要保存可继续预测的 RF，使用 `compare()` 留下测试档案，再用 `fit_full()` 在全部观测上重训。这里 RF 使用任务的全部输入列。`compare()` 对窗口模型按第一步评分，因此本例会有 57 条测试预测。

```python
vault = task.compare(["RF"], skip_on_error=False)
assert len(vault.test_predictions["RF"]) == 57
vault.fit_full(["RF"], skip_on_error=False)
path = vault.save(Path("store_example") / "rf_vault")
loaded = ModelVault.load(path)
print(loaded.predict(entity="001", horizon=3))
```

模型档案含原始观测和序列化权重，只加载可信来源的档案。每次用 `entity` 选择一家门店，预测从这家店最后一次观测之后开始。若要对新表中的多个地区分别滑窗，使用 `loaded["RF"].predict_by_entity(data)`，返回值按门店编号分组。多地区档案暂不支持直接 `feed()` 或合并计算风险阈值。

## 6. 接入已有数据目录（可选）

下面把示例数据写成可分享的目录，再从目录创建任务。已有 `dataset_card.json` 和其中声明的 CSV 或 Parquet 文件时，只需将 `root` 指向自己的目录，调用最后的 `ForecastTask.from_dataset()`，并在 `features` 中写出完整输入列。

```python
import json

root = Path("store_example") / "dataset"
root.mkdir(parents=True, exist_ok=True)
data.to_csv(root / "panel.csv", index=False)
card = {
    "file": "panel.csv", "time_col": "month", "entity_col": "store", "freq": "MS",
    "targets": ["sales"], "input_columns": ["sales", "visits"],
    "window": {"lookback": 12, "horizon": 3},
}
(root / "dataset_card.json").write_text(json.dumps(card), encoding="utf-8")
pd.DataFrame({
    "store": task.entities, "val_start": dates[55], "test_start": dates[74], "status": "PASS",
}).to_csv(root / "quality_report.csv", index=False)

saved_task = ForecastTask.from_dataset(root, features=["sales", "visits"])
assert len(saved_task.calendar()) == 153
```

`quality_report.csv` 中每店一行，指定验证期和测试期的首月。若无此表，在数据卡中提供 `"split": {"train": 0.6, "val": 0.2}` 按时间比例切分。比例切分得到的月份数可能与示例不同。若各店的切分日期不同，且某店的训练或验证日期与其他店的后续阶段重叠，请用 `mode="local"` 或统一日期边界，避免用较晚的信息预测较早的月份。

用 `EntityTimeSplit` 时，切分表要覆盖传入的全部地区。若只需要部分地区，先用 `select_entities` 筛选。`SlidingWindow` 索引中的 `lead` 与 `target_times` 一一对应。例如 `ahead=2, horizon=3` 的实际提前期为第 3、4、5 步。
