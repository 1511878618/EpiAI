# EpiAI 官方实战教程 · 以虫媒传染病预测为例

**EpiAI 0.9.0 · 28 课 · Conda + JupyterLab**

本教程以上海市登革热月报为例，介绍如何用 EpiAI 训练预测模型、回测历史误差并绘制科研图表。完成单城市示例后，可将同一流程用于自建的多地区数据集。读者需熟悉 Conda 环境的基本操作，无需预先掌握时间序列模型。

- **首次使用**　配置基础环境，按 00 → 02 → 04 的顺序完成首次预测、历史回测和多模型比较。
- **接入自有数据**　单城市月报从第 01 课开始。已有多地区月表时，从 D01 第 5 节选择模板。使用病例日报、气象站或格点资料时，从 D01 第 1 节开始。整理好面板后，先在 D06 导出数据集，再用 P01 加载。
- **预览结果**　使用浏览器打开 [离线阅读版](EpiAI-教程.html)、[科研绘图图册](EpiAI-科研绘图图册.html) 或 [多地区回测示例报告](examples/practice_report.html)。示例报告使用合成数据。三份 HTML 文件均可离线阅读。

## 配置 Conda 环境并完成首次预测

解压**完整教程**并保留目录结构。若已使用旧版，请另选目录，避免覆盖已有模型和结果。在终端或 Anaconda Prompt 中进入 `Pipline`。从 GitHub 克隆仓库的读者请进入 `tutorial/course`。以下命令均在包含 `environment.yml`、`requirements.txt` 和 `packages/` 的教程根目录执行。

```bash
conda env create -f environment.yml
conda activate epiai-tutorial
python -m ipykernel install --sys-prefix --name epiai-tutorial --display-name "Python (EpiAI)"
python check_tutorial.py
python -m jupyterlab
```

1. 首条命令创建 Python 3.12 环境，从 `packages/` 安装本地构建的 EpiAI 0.9.0。首次安装依赖通常需要联网。环境只需创建一次。
2. 自检程序读取示例面板，并使用随机森林生成 3 个月的预测。看到“环境与数据检查通过”后，在 JupyterLab 左侧打开 [第 00 课](00-Conda安装与首次预测.ipynb)，右上角选 **Python (EpiAI)**。
3. 从首个代码单元开始按 **Shift + Enter** 逐个运行，或选择 **Run → Run All Cells**。预先显示的输出来自示例运行。执行后，核对 `outputs/00/forecast.csv` 是否有 2021 年 1 至 3 月的三行预测。示例月报截至 2020 年 12 月，预测起点由数据决定。

**再次启动**　回到教程目录，运行 `conda activate epiai-tutorial`，再运行 `python -m jupyterlab`。

**更新已有环境**　已有独立的 Python 3.12 Conda 环境可先激活，执行 `python -m pip install -r requirements.txt`，再从注册内核那一步继续。旧版用户也用这条命令更新本地包和依赖，包括读取 Excel 的 `openpyxl`。安装后重启内核。

### 在新 Notebook 中运行最小示例

在教程根目录新建 Notebook，选择 **Python (EpiAI)** 内核。`rf` 是随机森林的注册名。本例根据最近 12 个月的病例数预测随后 3 个月。省略 `features` 时，模型不会读取文件中的气象变量。

```python
from EpiAI import ForecastTask

task = ForecastTask(
    data="examples/Shanghai_登革热.csv",
    time_col="time", target="cases", freq="MS",
    lookback=12, horizon=3,
)
vault = task.fit_full(["rf"], skip_on_error=False)
print(vault.predict(horizon=3))
```

预测值是模型估计的月病例数，允许有小数。要评估预测误差，请按第 02 课的方法留出有实测记录的月份进行回测。

## 课程目录与内核选择

初次使用只需配置基础环境。运行高级篇和实战篇中的部分课程时，请参阅“高级模型与 TSFM 环境”。切换内核后，从首个代码单元重新运行。选择 **Kernel → Restart Kernel and Run All Cells** 可在独立状态下检查整课。

| Jupyter 内核 | 课程 |
|---|---|
| Python (EpiAI) | 00–08、D01–D06、P01、P06、P07 |
| Python (EpiAI Advanced) | 09–12、14、P02–P04 |
| Python (EpiAI TSFM) | 13、P05 |

### 基础篇 · 从一座城市到多地区预测

第 00 至 07 课均可独立运行。学习月报更新或预警评估时，建议先完成第 02 课，再进入第 06 或 07 课。练习本机 API 请按 01 → 05 → 08 的顺序操作，**先在第 05 课导出登革热模型**。

| 课程 | 主要操作 | 结果核对 |
|---|---|---|
| [00　首次预测](00-Conda安装与首次预测.ipynb) | 用 `ForecastTask` 和 `fit_full` 训练随机森林 | 未来三个月各有一行预测 |
| [01　准备数据](01-数据格式与自有数据接入.ipynb) | 检查缺失月份、空值和字段，生成接口请求示例 | 发现练习中缺失的 2004 年 2 月 |
| [02　单城市单变量](02-单城市单变量预测.ipynb) | 用 `TimeSplit` 切分月份，取历史窗口 | 144 个训练月得到 130 个样本 |
| [03　单城市多变量](03-单城市多变量预测.ipynb) | 固定模型，加入历史气温和降水 | 逐月检查误差增减 |
| [04　多模型比较与可视化](04-多模型比较与可视化.ipynb) | 用 `compare` 和 `EpiAI.viz` 比较随机森林、XGBoost 和去年同期 | 核对高峰月误差 |
| [05　多地区联合训练](05-多地区联合训练与回测.ipynb) | 按地区取窗口、联合训练、导出 `InferencePipeline` | 各省三步误差、模型重载结果 |
| [06　保存与更新](06-保存模型与更新数据.ipynb) | 练习 `ModelVault` 的 `save`、`load`、`feed` | 同月对照追加观测和重训后的预测 |
| [07　风险分级与预警](07-风险分级与预警.ipynb) | 用 `RiskScorer` 分级，`evaluate_risk` 校准阈值 | 留出 24 个月，核对命中、误报和漏报 |
| [08　API 部署与调用](08-API部署与调用.ipynb) | 发送 HTTP 请求并测试异常输入 | 核对接口与直接调用的预测，解释 HTTP 422 响应 |

### 数据篇 · 从多源文件生成地区月表

| 课程 | 输入和处理 | 合成示例核对项 |
|---|---|---|
| [D01　主键与模板](D01-从自己的文件出发，确定时空主键.ipynb) | 统一地区编码和月份，导入 Excel 并验证四套模板 | 3 个地区各 96 个月 |
| [D02　病例月表](D02-从日报构建病例月表.ipynb) | 区分缺报与零例，查重复，分病种汇总 | 各地月报合计与日报一致 |
| [D03　气象站与格点](D03-从气象站与格点到地区月表.ipynb) | 查站点覆盖，按面积权重汇总 NetCDF 格点 | 上海有 1 个月仅有 1 座站点的观测完整 |
| [D04　人口、经济与迁徙](D04-把人口、经济与迁徙数据对齐到月末.ipynb) | 按公布日匹配年度资料，汇总流入和流出 | 2020 年 3 月的人口和 GDP 来自不同统计年 |
| [D05　合并与历史特征](D05-把多源月表合在一起，再构建历史特征.ipynb) | 按地区和月份合并，算滞后与滚动均值 | 288 行核查记录，279 行建模数据 |
| [D06　保存数据集并回测](D06-交付标准数据集，接入%20EpiAI%20训练与回测.ipynb) | 加载四份标准文件，联合训练随机森林 | 123 个训练窗口，153 条预测和评估图 |

### 高级篇 · 四类模型的训练与评估

第 09 课介绍如何选择模型。第 10 至 13 课分别讲解传统统计、机器学习（ML）、深度学习（DL）和时间序列基础模型（TSFM）。第 14 课统一比较四类模型。若尚未下载预训练权重，可使用随附的上海预测记录完成比较。

| 课程 | 模型与操作 | 结果核对 |
|---|---|---|
| [09　按输入和目标选模型](09-模型全景与选型指南.ipynb) | 查注册名，区分输入列和预测目标 | 63 个注册名的能力表和分病种误差 |
| [10　传统统计模型](10-传统统计模型.ipynb) | Serfling、ETS、ARIMA、StatsForecast | 三个月预测、日历变量实验、滚动误差 |
| [11　机器学习模型](11-机器学习模型.ipynb) | 线性回归、SVR、RF、XGBoost、LightGBM | 气象变量对照、验证集调参、特征重要性 |
| [12　深度学习模型](12-深度学习模型.ipynb) | LSTM、TCN 训练，DLinear 双目标输出 | 损失曲线和各病种、各步长的 MAE |
| [13　时间序列基础模型](13-时间序列基础模型.ipynb) | Chronos、Moirai 零样本预测，已知未来变量 | 双目标示例，34 个起点和 408 条回测记录 |
| [14　四类模型统一回测](14-四类模型统一回测与比较.ipynb) | 统一信息截止日，检查高峰月误差 | 15 组配置、1,530 条预测、45 行评分和两张图 |

### 实战篇 · 自建面板的训练、评估与绘图

完成 P01 后，可在 P02 至 P05 中任选一类模型。生成综合报告时，请按“从面板到离线报告”的步骤运行。

| 课程 | 主要操作 |
|---|---|
| [P01　统一数据入口](P01-用%20EpiAI%20加载自建面板，确定共同的预测月份.ipynb) | 选择地区和特征。D05 示例在 3 个地区共有 51 个完整回测起点 |
| [P02　传统统计](P02-逐地区拟合传统统计模型.ipynb) | 逐地区拟合统计模型，与去年同期比较 |
| [P03　机器学习](P03-机器学习的两种训练方式与协变量对照.ipynb) | 比较逐地区训练与联合训练，评估协变量增益 |
| [P04　深度学习](P04-用自建面板联合训练%20LSTM、TCN%20和%20DLinear.ipynb) | 联合训练 LSTM、TCN 和 DLinear，按步长评估 |
| [P05　时间序列基础模型](P05-用自建面板做%20Chronos%20与%20Moirai%20零样本预测.ipynb) | 固定 Chronos、Moirai 权重，逐地区预测 |
| [P06　统一评估](P06-四类模型的统一回测与误差分析.ipynb) | 核对来源、共同起点和实测值，合并评分 |
| [P07　图表与报告](P07-从逐月预测到地区图表与离线报告.ipynb) | 生成地区曲线、热图、排名、高峰分析和 HTML 报告 |

## 接入自有数据

### 一座城市的月报

复制 `examples/Shanghai_cases.csv`，另存为 UTF-8 编码的 `examples/my_city.csv`。一份文件只放一个城市、一种疾病。每月一行，`time` 写成 `YYYY-MM`，`cases` 填当月报告数。零例填 0，缺报留空并回查。

1. 在 01 第 1 节和 02 中设 `SOURCE = Path("examples/my_city.csv")`。把 02 的 `TITLE` 改成自己的地区和疾病名。
2. 还有气象等协变量时，参考 `examples/Shanghai_登革热.csv`，在 03 用 `EXTRA` 列出自己的协变量名。
3. 02 至 04 默认留 24 个月验证、36 个月测试。训练一个样本还要 12 个输入月和 3 个目标月，合计至少 **75 个连续月份**。这时只够一个训练样本。资料较短时，先按 01 查缺月，再按实际情况调整切分。
4. 结果通常写入 `outputs/课号/`。重新运行会更新同名文件。比较两次实验时，用不同的 `OUT` 子目录。

### 已整理好的月表

先在基础环境运行 `python check_tutorial.py --data`，检查原始样例、Excel、NetCDF 和四个模板。再做 D01 第 5 节。

| 手头的数据 | 模板目录 | 清洗后的入口 |
|---|---|---|
| 一地月病例 | `templates/T1/` | 02 设 `SOURCE = Path("outputs/D01/T1.csv")` |
| 一地月病例和气象 | `templates/T2/` | 03 设 `SOURCE = Path("outputs/D01/T2.csv")` 和 `EXTRA = ["temperature", "precipitation"]` |
| 多地月病例 | `templates/T3/` | D06 设 `SOURCE = "T3"` |
| 多地月病例、气象和带公布日的人口 | `templates/T4/` | D06 设 `SOURCE = "T4"` |

每个模板附有输入 CSV、`expected.csv` 和说明，清洗代码见 `templates/prepare.py`。先运行样例，再把选中的模板复制到 `my_data/`，按原列名、单位替换输入文件。地区编码按文本保存，保留前导零。选定一个病种，核对地区与月份是否齐全，只保留必要的汇总字段。

以 T4 为例。把 `workshop.py` 中的 `SYNTHETIC` 设为 `False`，重启内核，在教程根目录的 Notebook 中运行下面的代码。`compare=False` 只关闭与示例答案的比对。再次运行 D01 默认示例会覆盖同名文件，所以请先跑示例，再处理自己的表。

```python
from templates.prepare import reproduce

panel = reproduce("T4", "my_data/T4", compare=False)
print(panel.shape)
print(panel.head())
```

接着在 D06 选择 T4，按实际来源和单位更新字段字典、数据说明。训练时只用选定的列。T1、T2 使用单城市课程的切分要求。T3、T4 在 D06 默认按约 60%、20%、20% 划分训练、验证和测试。

### 病例日报、气象站、格点和年度资料

1. 先按 D01 至 D06 跑通合成示例。输入字段见 [原始数据说明](data/raw/README.md)。D02、D03、D04 可以分开做，D05 需要三张月表。
2. 另存工作副本。修改 `workshop.py` 的 `START`、`END` 和 `SYNTHETIC`，用月初和月末划定研究期。替换 `data/raw/region_mapping.csv`，重启用过该模块的内核，按 D01 核对地区和日历。
3. D02 选病种、核对病例总数。D03 检查站点归属、坐标、时间编码和格点权重。D04 核对发布日期和应报迁徙路线。已有年度经济 CSV 可以跳过 Excel。缺少某类资料时，选简化模板或同步调整 D05 的合并和 D06 的字段定义，避免混入示例值。
4. 对照 `data/processed/` 下的 `merged_audit.csv` 和 `model_ready.csv`，确认各地开头因滞后特征去掉的月份。D06 设 `SOURCE = "D05"`，生成 `data/standard/my_dataset/`。参考文件在 `examples/data_build_reference/`。
5. 查看 `outputs/D06/` 下的 `backtest.csv`、`scores.csv` 和 `evaluation.png`，核对预测月份、分地区误差和图形。想继续训练 XGBoost，在 05 设 `USE_MY_PANEL = True` 并从头运行。模型和回测写入 `outputs/05_custom/`。

**先核对信息何时可用。** 示例在月末预测，假设当月病例、气象和迁徙都已报齐，年度资料按公布日取值。若有延迟或订正，回测要还原当时能看到的版本。只有最终修订表时，请注明这项限制。

## 从面板到离线报告

D06 导出四份文件。`my_panel.parquet` 是数据，`dataset_card.json` 记录读取和切分设置，`feature_dictionary.csv` 说明字段与单位，`quality_report.csv` 保留各地核查结果。P 系列直接读这个目录，无需修改 10 至 14 的上海样例。

### 运行多地区回测

下面的代码可在基础内核独立运行。先用随附参考目录，换成自己的数据时，把目录改为 `"data/standard/my_dataset"`。

```python
from EpiAI import ForecastTask

task = ForecastTask.from_dataset("examples/data_build_reference")
result = task.backtest(
    ["rf"], mode="pooled", coverage="complete", season=12, clip_min=0,
)
print(result.scores(by=["entity", "step"]))
result.plot_predictions(entity=task.entities[0], step=1)
result.export("outputs/my_backtest")
```

`pooled` 表示各地共享一个模型。`complete` 只保留能核对全部预测步的起点。`season=12` 以去年同月为参照，`clip_min=0` 将负预测按零例处理。查看 `result.predictions` 可以逐条核对实测值和预测值。

**为什么测试首月也能打分？** EpiAI 按地区切窗口，验证和测试可以往前取本地区已经观测到的历史。用 12 个月预测随后 3 个月，训练段至少要有 15 个月。只要历史足够，测试段有 19 个月就能取到 `19 - 3 + 1 = 17` 个完整起点。先用 `task.calendar()` 查日期，用 `task.build_bundle()` 检查样本数。已有 DataFrame、CSV 或 Parquet 时，也能直接交给 `ForecastTask`，多地区表用 `entity_col` 标明地区。

### 在 P01 中统一实验设置

| 设置 | 填写说明 |
|---|---|
| `DATASET` | 选 D06 输出目录 `data/standard/my_dataset`，或随附的 `examples/data_build_reference` |
| `REGIONS` | 默认全部地区。仅选一个地区时使用 `["440000"]` |
| `FEATURES` | `None` 沿用 D06 的协变量，`[]` 只用病例。手动选列时只列协变量，程序会加上 `cases` |
| `WEATHER` | 列出特征中属于历史气象的字段，例如 `["temperature", "precipitation"]` |
| `RUN` | 实验名默认 `"main"`。可用 1 至 48 个英文字母、数字、短横线或下划线。对照不同参数前换一个名字 |

A 组仅使用历史病例数。选中气象变量时，B 组在 A 组基础上加入历史气象。选中其他协变量时，C 组包含历史病例数与全部所选协变量。P 系列只预测每月的 `cases`，步长为 1 至 12 个月。多目标示例见 09、12、13。改窗口、预测步长或切分比例时，先回到 D06 更新配置和报告。

### 分别运行模型，再合并结果

1. 运行 P01，记下打印的实验目录。用高级内核运行 P02、P03、P04。三课顺序不限，切换内核后从第一格开始。
2. 有预训练权重就用 TSFM 内核运行 P05。没有权重可跳过，在 P06 设 **`INCLUDE_TSFM = False`**。这里仅汇总本次实验生成的记录。
3. P02 至 P05 都使用 `task.backtest()`，从返回结果调用 `scores()`、`plot_predictions()` 和 `export()`。统计模型逐地拟合，机器学习和深度学习可以使用窗口，TSFM 只更新输入历史，保持预训练权重不变。
4. 切回基础内核。P06 用 `BacktestResult.load()` 读回各组结果，再用 `BacktestResult.combine()` 合并。P07 选择地区和步长，导出 PDF、PNG、SVG 和 `report.html`。重新运行任一模型后，请依次重新运行 P06 和 P07。

在 `outputs/practice/` 下按 P01 打印的目录查找结果。各模型课保留 `predictions.csv`、`scores.csv` 等文件。P06 汇总地区和步长评分、排名、高峰月误差及协变量带来的变化。P07 最后一个代码单元显示报告路径。[分区图说明](examples/geo_demo/README.md) 介绍了如何替换边界。随附方块仅演示地区匹配。

`practice.py` 把本次选择记在 `outputs/practice/current.json`，方便换内核后接着做。每份教程目录一次只保留一套当前配置。相同设置重新运行会更新结果。换数据、设置或 EpiAI 版本后，请从 P01 重新运行。地区或测试月份不同的排名不宜直接比较。

分享前核对资料授权、地区标识和小样本信息，避免把包含原始数据的整个实验目录发出去。

## 科研绘图 · 选图、修改和保存

打开 [科研绘图图册](EpiAI-科研绘图图册.html) 可先看 12 类图的实际效果。每一页都能复制示例代码。用基础内核在教程根目录运行，先执行图册里的准备代码，再选图。第 7 张图直接读取 P04 留下的示例训练日志 `examples/lstm_loss.csv`，无需安装 PyTorch。

### 绘制预测曲线

运行上述多地区回测后，`result` 已保存预测值与实测值。修改颜色或标题时无需重新训练。以下示例选择第一个地区，`step=1` 表示提前 1 个月。

```python
import matplotlib.pyplot as plt
from EpiAI import viz

area = task.entities[0]
ax = result.plot_predictions(entity=area, step=1)
ax.set_ylim(bottom=0)
viz.savefig(ax, "outputs/figures/forecast.png", dpi=180)
plt.show()
```

单图返回 Matplotlib 的坐标轴。把文件名改为 `"outputs/figures/forecast"` 并省略 `dpi`，默认会写出 PDF、可编辑文字的 SVG 和 600 dpi PNG。需要 TIFF 时直接指定 `.tiff`。用 SVG 换电脑排版时，请确认字体可用。

### 按研究问题选择图形

| 研究问题 | 函数 | 相关课程 |
| --- | --- | --- |
| 预测值与实测值是否同步 | `result.plot_predictions()` | P02 |
| 未来几个月的预测值是多少 | `viz.plot_forecast(history, future)` | 00、04 |
| 同一批月份哪种方案更准 | `result.plot_comparison()` | 11、P04、P05 |
| 哪些方案的平均误差较小 | `result.plot_ranking()` | P07 |
| 误差如何随预测步长变化 | `result.plot_horizon()` | 05、13、P06 |
| 加入气象后 MAE 减少多少例 | `result.plot_feature_gain()` | 03、11、14 |
| 验证损失从哪一轮开始反弹 | `result.plot_learning_curve(key=key)` | 12、P04 |
| 实测值高时是否容易低估 | `result.plot_scatter()` | P03 |
| 哪些月份连续低估 | `result.plot_residuals()` | 04 |
| 高峰月的预测偏差和时间差是多少 | `result.plot_peak_error()` | P07 |
| 哪些地区或步长误差较大 | `result.plot_heatmap()` | 14、P07 |
| 误差怎样分布 | `result.plot_map(boundary=path)` | P07 |

各行列出的是函数入口。多模型对照至少需要两个方案，协变量增益需要可配对的输入组，学习曲线需要训练日志。地图每次选一个方案，没有边界文件可用 `result.plot_map()` 画地区点图。未来曲线只有在预测表提供上下界时才画区间。

### 生成组合图与批量导出

继续使用同一份 `result`。三联图依次展示预测曲线、分步误差和协变量增益。只有一组输入时，第三幅子图显示残差。使用 `export_figures` 可批量保存单图和组合图。

```python
fig = result.plot_evaluation(entity=area, step=1)
viz.savefig(fig, "outputs/figures/overview.pdf")
plt.show()

folder = result.export_figures(
    "outputs/figures/regions", preset="regional", entity=area,
    formats=["png"], dpi=180,
)
print(folder)
```

- `single` 做单地诊断，`comparison` 补充方案排名和高峰误差，`regional` 再补地区热图与地图或点图。批量曲线按结果表顺序取前四个方案，分区图取第一个。可以先用 `models`、`mode`、`group` 缩小范围。
- 默认 `style="paper"`。用于汇报时可选 `"presentation"`，用于报告可选 `"report"`。`width="single"` 和 `"double"` 分别为 90 和 180 毫米，`lang="en"` 使用英文标签。
- `viz.COLORS` 列出全部 13 个色值。实测值用黑色，季节基线用紫色。比较同一模型的输入时，橙色表示仅病例，蓝色表示加入气象。增益图中绿色表示误差减小，红色表示误差增大。自选颜色可传 `palette=["#21709E", "#E4791F"]`。
- 已有 CSV 时，按 P07 读入后用 `viz.from_frame(bt)` 接回上述函数。导出目录里的 `figures.json` 和 `captions.md` 记录作图范围与图注，`source-data.csv` 含逐条预测和实测数据。分享前请检查权限。

## 在本机调用多地区模型

第 05 课默认分别为登革热和乙脑训练 XGBoost 模型。仅测试接口时，保持 `USE_MY_PANEL = False`，设 `DISEASES = ["登革热"]`。想加做疟疾的 TCN 示例，先在基础环境运行 `python -m pip install "torch>=2.2,<3"`，重启内核后从头运行 05。用 CPU 即可。

在 `models/<疾病>/` 确认有 `model.zip`、`manifest.json` 和 `holdout.csv`。第 08 课读这里的模型。第 06 课的单城市档案另存于 `outputs/06/`，随档案保存了历史记录。只加载自己生成或来源可信的模型。

第 08 课可以先用测试客户端验证请求，无需启动服务。要在浏览器里试，另开终端进入教程目录。

```bash
conda activate epiai-tutorial
python check_tutorial.py --models
python 08_serve.py
```

打开 [本机接口文档](http://127.0.0.1:8000/docs)，先执行 `GET /health`，再向 `POST /predict` 提交 `examples/predict_request_登革热.json`。示例应返回 2021 年 1 至 3 月的结果。按 **Ctrl+C** 停止服务，模型更新后重启。实现见 [08_serve.py](08_serve.py)。

## 高级模型与 TSFM 环境

### 09–12、14 和 P02–P04

下面是 Windows 和 Linux x86-64 的 CPU 安装命令。另开终端，进入同一个教程目录。先装 CPU 版 PyTorch，可避免下载整套 GPU 运行库。

```bash
conda create -n epiai-advanced python=3.12 pip -y
conda activate epiai-advanced
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install -r requirements-advanced.txt
python -m pip check
python -m ipykernel install --user --name epiai-advanced --display-name "Python (EpiAI Advanced)"
python check_tutorial.py --advanced
python -m jupyterlab
```

`--user` 会为当前用户注册内核。已从基础环境启动 JupyterLab 时，可以跳过最后一行，刷新或重启 JupyterLab，在右上角选择 **Python (EpiAI Advanced)**。下次直接激活环境再启动即可。升级旧的高级环境时，在对应环境重新安装 `requirements-advanced.txt` 并重启内核。

[模型索引](examples/model_catalog.csv) 中 1 表示支持，0 表示不支持。`past_only_ok` 表示只提供历史气象就能使用这些协变量，`known_future` 表示能接收预测期已知变量，`multi_output` 表示可预测多个目标。注册表也列出了 Prophet、BSTS 等可选模型，可按需安装。

### 13 和 P05

Chronos T5 和 Moirai 1.0 的 PyTorch、NumPy、SciPy 依赖与高级环境不同。用另一个 Python 3.11 环境，原来的 JupyterLab 可以保持开启。

```bash
conda create -n epiai-tsfm python=3.11 pip -y
conda activate epiai-tsfm
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1
python -m pip install -r requirements-tsfm.txt
python -m pip check
python -m ipykernel install --user --name epiai-tsfm --display-name "Python (EpiAI TSFM)"
```

1. 打开 13，选 **Python (EpiAI TSFM)**。安装依赖时不会下载权重。本课和 P05 只用 `chronos_21m` 与 `moirai_14m`。TimesFM、TimeMoE 是另两个选读后端。
2. 先查看 [Chronos T5 Mini](https://huggingface.co/amazon/chronos-t5-mini) 和 [Moirai 1.0 Small](https://huggingface.co/Salesforce/moirai-1.0-R-small) 的使用条件，确认网络和磁盘空间足够。首次下载时，把 13 第 2 节的 `DOWNLOAD` 改为 `True`，获取两个指定版本。缓存齐全后设回 `False`。默认根目录为 `~/.cache/epiai/weights`，也可以在启动内核前设置 `EPIAI_WEIGHTS_DIR`。
3. 在 `outputs/13/` 核对 `backtest.csv`、`timing.csv`、`joint.csv`、`revisions.json` 和误差图。进入 14 前切回 **Python (EpiAI Advanced)**。

14 优先使用 13 生成的结果。没有本地结果时读取 `examples/tsfm_backtest.csv` 和 `examples/tsfm_timing.csv`，权重版本见 `examples/tsfm_revisions.json`。这些记录来自随附上海样例的 CPU 推理，只适用于同一份数据。

## 调用模型时常用的几个参数

- `compare()` 默认看提前一步的预测。要比较完整的三个步长，可用 `backtest(…, coverage="complete")`。`skip_on_error=False` 能让 `compare()` 在模型失败时显示具体原因。
- ARIMA 或 Prophet 拟合时若用了外生变量，预测时也要按训练列顺序提供未来各月的值。`vault.predict(horizon=3, X_future=...)` 可以接收按月排列的 DataFrame。
- `best("MAE")`、`best("RMSE")` 和 `best("MAPE")` 选误差较小的模型。R² 和 PearsonR 选较大值。多目标时可用 `target` 指定病种，`metrics_by_target` 按目标列出各项指标，`metrics` 对各目标等权汇总。
- DLinear 能同时预测多个目标。多目标的 `test_predictions` 和 `predict` 结果含 `target` 列。TSFM 可直接调用 `predict`，多起点回测则按 P05 传入已加载的模型。

## 常见问题与排查方法

| 现象 | 先做这一步 |
|---|---|
| 找不到 `environment.yml`、本地安装包或示例 CSV | 确认已全部解压，终端目录中能看到 README 和 `packages/` |
| 环境已存在，或创建时出现 `Pip failed` | 检查网络和磁盘。若基础环境已建好，激活后在教程目录执行 `python -m pip install -r requirements.txt` |
| 终端自检通过，Notebook 找不到 EpiAI 或新方法 | 核对右上角内核。在代码格运行 `import sys` 和 `print(sys.executable)`，与终端路径比较。升级后重启内核 |
| 图例使用英文 | 未检测到受支持的中文字体时会改用英文，不影响数值 |
| 出现 `_MockModule` 或 `Conv1d` 错误 | TCN 需要在当前内核安装 PyTorch，安装后重启 |
| 找不到 `sf_auto_arima`、`lgbm` 或 `torch` | 选高级内核，在对应环境运行 `python check_tutorial.py --advanced` |
| 13 或 P05 找不到权重 | 检查 TSFM 内核、缓存路径和版本。没有权重可用随附结果完成 14，P06 则关闭 TSFM |
| 14 的月份、实测值或行数不符 | 确认 13 使用原始上海样例。保留自己的实验结果后，在新解压目录重试 |
| P01 缺数据 | 完成 D06，或选参考面板。核对目录内四份文件是否齐全 |
| P06 提示指纹或日历不符 | 核对 P01 当前实验，按同一配置重新生成相关课的预测，保留原始 CSV |
| P07 地图编码不匹配 | 查前导零、区划版本和 GeoJSON 的 `properties.region_id`。没有边界时用地区点图 |
| 服务返回 503 或 `no_models` | 在 05 用默认模式导出模型，检查文件并重启服务 |
| 服务返回 422 | 按提示查行号、月份、字段和数值。登革热样例需要连续升序的 12 个月 |

## 数据与结果的适用范围

00 至 14 使用随附的历史样例。研究面板覆盖 31 个省级地区，从 2004 年 1 月到 2020 年 12 月，共 6,324 行、159 列。两个上海 CSV 取自全市汇总，未细分区县。原始研究表未随附，字段分组及来源指纹见 `data/standard/dataset_card.json`。

D01 至 D06 和四套模板用合成数据，地区名只供练习匹配。P 系列的示例结果也来自这份合成面板。软件版本或硬件不同，数值可能略有变化。建议先核对月份、样本数、数组形状和计算方法。

第 07 课的等级和阈值只用于演示，不能直接作为现实预警标准。历史回测给出的是留出期间的表现。用全部历史重新训练后，仍需后续观测检验。
