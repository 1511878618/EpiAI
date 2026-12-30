# EpiAI 官方实战教程 · 以虫媒传染病预测为例

**EpiAI 0.9.0 · 28 课 · Conda + JupyterLab**

本教程以上海市登革热月报为例，介绍如何使用 EpiAI 训练模型、评估预测误差和绘制结果。后续章节使用多地区数据，说明如何构建时空面板并比较不同模型。读者需熟悉 Conda 环境的基本操作，无需预先掌握时间序列模型。

- **快速入门**　首次使用 EpiAI 时，建议依次完成第 00、02 和 04 课，学习如何生成预测、评估历史误差和比较模型。
- **使用自有数据**　单城市月报参见第 01 课。多地区月表参见 D01 第 5 节。使用病例日报、站点观测或格点数据时，从 D01 第 1 节开始。完成数据整理后，在 D06 导出数据集，在 P01 中加载。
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

**更新已有环境**　如已创建独立的 Python 3.12 Conda 环境，请先激活环境，再执行 `python -m pip install -r requirements.txt` 更新本地包和依赖，包括读取 Excel 文件所需的 `openpyxl`。随后注册并重启 Jupyter 内核。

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

基础环境可运行第 00 至 08 课和 D01 至 D06。其他课程请根据下表选择内核。安装步骤见“高级模型与 TSFM 环境”。切换内核后，请从首个代码单元开始执行。选择 **Kernel → Restart Kernel and Run All Cells** 可在重启后依次运行全部单元。

| Jupyter 内核 | 课程 |
|---|---|
| Python (EpiAI) | 00–08、D01–D06、P01、P06、P07 |
| Python (EpiAI Advanced) | 09–12、14、P02–P04 |
| Python (EpiAI TSFM) | 13、P05 |

### 预测入门与模型部署

第 00 至 07 课均可独立运行。学习观测数据更新或预警评估前，建议先完成第 02 课。部署本地 API 时，可按第 01、05、08 课的顺序操作。第 08 课依赖第 05 课按默认配置导出的登革热模型。

| 课程 | 学习内容 | 示例结果 |
|---|---|---|
| [00　安装 EpiAI 并预测月度病例数](00-Conda安装与首次预测.ipynb) | 配置 Conda 环境，训练随机森林并绘制未来 3 个月的病例数预测曲线。 | 3 个月的预测表和曲线图 |
| [01　月度病例数据的导入与校验](01-数据格式与自有数据接入.ipynb) | 将病例表中的字段映射到 EpiAI 参数，检查缺失月份、重复记录和空值。 | 定位示例中缺失的 2004 年 2 月 |
| [02　单城市单变量预测与回测](02-单城市单变量预测.ipynb) | 按时间划分数据集，使用历史病例数训练随机森林，评估未来 3 个月的预测误差。 | 144 个训练月份生成 130 个样本 |
| [03　单城市预测中的气象协变量](03-单城市多变量预测.ipynb) | 固定模型参数和测试月份，比较加入历史气温和降水量前后的预测误差。 | 两组模型在相同月份的误差差值 |
| [04　多模型比较与预测误差可视化](04-多模型比较与可视化.ipynb) | 以去年同月的病例数为基线，比较随机森林与 XGBoost 在不同预测步长下的误差。 | 预测曲线、残差图和分步长误差 |
| [05　多地区联合训练与分地区回测](05-多地区联合训练与回测.ipynb) | 在各地区内构建时间窗口，合并样本训练共享模型，按地区和预测步长评估误差。 | 各地区的回测结果和可加载的模型 |
| [06　保存模型与更新观测数据](06-保存模型与更新数据.ipynb) | 使用 ModelVault 保存和加载模型，比较追加观测值与重新训练对预测结果的影响。 | 同一预测期的两组更新结果 |
| [07　风险分级与预警阈值评估](07-风险分级与预警.ipynb) | 使用历史预测校准预警阈值，在独立的测试期统计命中、误报和漏报次数。 | 覆盖 24 个测试月份的混淆矩阵 |
| [08　部署与调用本地预测 API](08-API部署与调用.ipynb) | 将第 05 课导出的模型部署为 HTTP 服务，验证接口返回的预测和错误响应。 | 正常请求的预测值与 HTTP 422 响应 |

### 多源时空数据构建

| 课程 | 学习内容 | 示例结果 |
|---|---|---|
| [D01　地区编码标准化与时空主键](D01-从自己的文件出发，确定时空主键.ipynb) | 统一不同来源的地区标识和月份，使用地区编码与月份的组合作为月表主键。 | 3 个地区各 96 个月的记录清单 |
| [D02　病例日报校验与月度汇总](D02-从日报构建病例月表.ipynb) | 筛选指定病种，检查重复记录与缺报，按地区汇总每月新增报告病例数。 | 各地区月报合计与日报合计一致 |
| [D03　站点观测与格点数据的区域汇总](D03-从气象站与格点到地区月表.ipynb) | 检查气象站的观测完整性，按面积权重汇总 NetCDF 格点数据，生成地区月表。 | 3 个地区各 96 个月的气象与空气质量记录 |
| [D04　社会经济与迁徙数据的时间对齐](D04-把人口、经济与迁徙数据对齐到月末.ipynb) | 按发布日期匹配人口和经济指标，按月汇总迁入与迁出，避免使用预测时尚未公布的数据。 | 各月可用的社会经济指标与迁徙量 |
| [D05　合并多源月表并构建滞后特征](D05-把多源月表合在一起，再构建历史特征.ipynb) | 按地区和月份合并多源数据，在各地区内计算滞后值和滚动均值，检查是否存在信息泄漏。 | 288 行核查记录和 279 行建模数据 |
| [D06　导出标准数据集并验证回测流程](D06-交付标准数据集，接入%20EpiAI%20训练与回测.ipynb) | 导出面板及其配套说明，使用 ForecastTask.from_dataset 加载数据并进行联合训练和回测。 | 默认示例生成 123 个训练窗口和 153 条预测 |

### 模型选型与单城市回测

第 09 课介绍如何选择模型。第 10 至 13 课分别讲解传统统计、机器学习（ML）、深度学习（DL）和时间序列基础模型（TSFM）。第 14 课统一比较四类模型。若尚未下载预训练权重，可使用随附的上海预测记录完成比较。

| 课程 | 学习内容 | 示例结果 |
|---|---|---|
| [09　按输入变量与预测目标选择模型](09-模型全景与选型指南.ipynb) | 查询模型注册表，区分协变量与预测目标，筛选支持相应输入和输出的模型。 | 模型能力表与分病种误差 |
| [10　传统统计模型的拟合与回测](10-传统统计模型.ipynb) | 拟合 Serfling、ETS 和 ARIMA，使用 StatsForecast 接口引入外生变量，并评估滚动预测误差。 | 3 个月的预测值与分步长回测误差 |
| [11　机器学习模型比较与超参数选择](11-机器学习模型.ipynb) | 在相同的测试月份比较五种回归模型，使用验证集选择随机森林的树深度。 | 两组输入的误差对照与树深度选择结果 |
| [12　深度学习模型训练与多目标预测](12-深度学习模型.ipynb) | 依据验证损失选择 LSTM 和 TCN 的训练轮次，使用 DLinear 同时预测两种疾病的病例数。 | 训练曲线、分步长误差与双目标预测 |
| [13　时间序列基础模型的零样本预测](13-时间序列基础模型.ipynb) | 使用 Chronos 和 Moirai 的预训练权重预测病例数，并通过 Moirai 示例说明协变量输入与双目标预测。 | 34 个预测起点，共 408 条回测记录 |
| [14　单城市四类模型的滚动回测](14-四类模型统一回测与比较.ipynb) | 统一预测起点、目标月份和评价指标，比较四类模型在不同步长和病例高峰月的误差。 | 15 组配置、1,530 条预测和 45 行评分 |

### 多地区预测与评估

完成 P01 后，可单独运行 P02 至 P05 中的任一课。生成综合报告时，先完成 P02 至 P04，再依次运行 P06 和 P07。若需纳入时间序列基础模型，请在 P06 之前完成 P05。

| 课程 | 学习内容 | 示例结果 |
|---|---|---|
| [P01　加载多地区面板并设置回测窗口](P01-用%20EpiAI%20加载自建面板，确定共同的预测月份.ipynb) | 读取 D06 导出的数据集或随附示例，选择地区和输入变量，核对各地区可评估的预测起点。 | 每个地区 17 个完整起点，共 153 条回测明细 |
| [P02　统计模型的分地区滚动回测](P02-逐地区拟合传统统计模型.ipynb) | 在每个预测起点分别拟合各地区的统计模型，比较四种模型与去年同月基线的预测误差。 | 分地区预测曲线和季节基线误差对照 |
| [P03　机器学习模型的输入与训练方式比较](P03-机器学习的两种训练方式与协变量对照.ipynb) | 评估四种模型加入气象变量前后的误差，再以随机森林为例比较分地区训练与联合训练。 | 协变量与训练方式的误差对照 |
| [P04　多地区深度学习模型的联合训练](P04-用自建面板联合训练%20LSTM、TCN%20和%20DLinear.ipynb) | 在相同样本上训练 LSTM、TCN 和 DLinear，比较验证损失与测试误差，核对模型加载前后的预测。 | 训练曲线、测试误差和已保存的网络 |
| [P05　多地区时间序列的零样本预测](P05-用自建面板做%20Chronos%20与%20Moirai%20零样本预测.ipynb) | 对各地区使用相同长度的历史窗口，比较 Chronos 和 Moirai 在各预测步长下的表现。 | 分地区的零样本预测和回测误差 |
| [P06　多地区回测评分与模型排名](P06-四类模型的统一回测与误差分析.ipynb) | 按地区和预测步长计算平均绝对误差（MAE），对各组等权汇总，并分析协变量增益和高峰月偏差。 | 模型排名、分组评分和高峰月误差 |
| [P07　多地区预测可视化与报告导出](P07-从逐月预测到地区图表与离线报告.ipynb) | 读取 P06 的预测与评分结果，绘制分地区预测曲线、误差热图和高峰偏差图，导出离线 HTML 报告。 | 5 组图和离线 HTML 报告 |

## 接入自有数据

### 单城市月度病例数据

复制 `examples/Shanghai_cases.csv`，另存为 UTF-8 编码的 `examples/my_city.csv`。一份文件只放一个城市、一种疾病。每月一行，`time` 写成 `YYYY-MM`，`cases` 填当月报告数。零例填 0，缺报留空并回查。

1. 在 01 第 1 节和 02 中设 `SOURCE = Path("examples/my_city.csv")`。将第 02 课的 `TITLE` 设为对应地区和病种。
2. 还有气象等协变量时，参考 `examples/Shanghai_登革热.csv`，在 03 用 `EXTRA` 列出自己的协变量名。
3. 02 至 04 默认留 24 个月验证、36 个月测试。训练一个样本还要 12 个输入月和 3 个目标月，合计至少 **75 个连续月份**。这时只够一个训练样本。资料较短时，先按 01 查缺月，再按实际情况调整切分。
4. 结果通常写入 `outputs/课号/`。重新运行会更新同名文件。比较两次实验时，用不同的 `OUT` 子目录。

### 多地区月表与数据模板

先在基础环境运行 `python check_tutorial.py --data`，检查原始样例、Excel、NetCDF 和四个模板。再做 D01 第 5 节。

| 手头的数据 | 模板目录 | 清洗后的入口 |
|---|---|---|
| 单地区病例月报 | `templates/T1/` | 第 02 课设置 `SOURCE = Path("outputs/D01/T1.csv")` |
| 单地区病例和气象月报 | `templates/T2/` | 第 03 课设置 `SOURCE = Path("outputs/D01/T2.csv")` 和 `EXTRA = ["temperature", "precipitation"]` |
| 多地区病例月报 | `templates/T3/` | D06 设置 `SOURCE = "T3"` |
| 多地区病例、气象和含发布日期的人口数据 | `templates/T4/` | D06 设置 `SOURCE = "T4"` |

每个模板附有输入 CSV、`expected.csv` 和说明，清洗代码见 `templates/prepare.py`。先运行样例，再把选中的模板复制到 `my_data/`，按原列名、单位替换输入文件。地区编码按文本保存，保留前导零。选定一个病种，核对地区与月份是否齐全，只保留必要的汇总字段。

以 T4 为例，在 `workshop.py` 中设置 `SYNTHETIC = False`，重启内核后在教程根目录运行以下代码。`compare=False` 仅关闭与示例结果的比对。再次运行 D01 默认示例会覆盖同名文件，建议先完成示例，再处理自有数据。

```python
from templates.prepare import reproduce

panel = reproduce("T4", "my_data/T4", compare=False)
print(panel.shape)
print(panel.head())
```

接着在 D06 选择 T4，按实际来源和单位更新字段字典、数据说明。训练时只用选定的列。T1、T2 使用单城市课程的切分要求。T3、T4 在 D06 默认按约 60%、20%、20% 划分训练、验证和测试。

### 病例日报、气象站、格点和年度资料

1. 使用合成示例依次完成 D01 至 D06。输入字段见 [原始数据说明](data/raw/README.md)。D02、D03 和 D04 可独立运行。D05 需要这三课生成的月表。
2. 另存工作副本。修改 `workshop.py` 的 `START`、`END` 和 `SYNTHETIC`，用月初和月末划定研究期。替换 `data/raw/region_mapping.csv`，重启用过该模块的内核，按 D01 核对地区和日历。
3. D02 选病种、核对病例总数。D03 检查站点归属、坐标、时间编码和格点权重。D04 核对发布日期和应报迁徙路线。已有年度经济 CSV 可以跳过 Excel。缺少某类资料时，选简化模板或同步调整 D05 的合并和 D06 的字段定义，避免混入示例值。
4. 对照 `data/processed/` 下的 `merged_audit.csv` 和 `model_ready.csv`，确认各地开头因滞后特征去掉的月份。D06 设 `SOURCE = "D05"`，生成 `data/standard/my_dataset/`。参考文件在 `examples/data_build_reference/`。
5. 查看 `outputs/D06/` 下的 `backtest.csv`、`scores.csv` 和 `evaluation.png`，核对预测月份、分地区误差和图形。如需训练 XGBoost，请在第 05 课设置 `USE_MY_PANEL = True` 并从头运行。模型和回测写入 `outputs/05_custom/`。

**先核对信息何时可用。** 示例在月末预测，假设当月病例、气象和迁徙都已报齐，年度资料按公布日取值。若有延迟或订正，回测要还原当时能看到的版本。只有最终修订表时，请注明这项限制。

## 多地区回测与报告生成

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

### 配置 P01 的数据集与实验参数

| 设置 | 填写说明 |
|---|---|
| `DATASET` | 选 D06 输出目录 `data/standard/my_dataset`，或随附的 `examples/data_build_reference` |
| `REGIONS` | 默认全部地区。仅选一个地区时使用 `["440000"]` |
| `FEATURES` | `None` 沿用 D06 的协变量，`[]` 只用病例。手动选列时只列协变量，程序会加上 `cases` |
| `WEATHER` | 列出特征中属于历史气象的字段，例如 `["temperature", "precipitation"]` |
| `RUN` | 实验名默认 `"main"`。可用 1 至 48 个英文字母、数字、短横线或下划线。对照不同参数前换一个名字 |

A 组仅使用历史病例数。选中气象变量时，B 组在 A 组基础上加入历史气象。选中其他协变量时，C 组包含历史病例数与全部所选协变量。P 系列只预测每月的 `cases`，步长为 1 至 12 个月。多目标示例见 09、12、13。改窗口、预测步长或切分比例时，先回到 D06 更新配置和报告。

### 按模型类别执行回测并汇总结果

1. 运行 P01，记录输出的实验目录。在高级内核中运行 P02、P03 和 P04。这三课的执行顺序不限，切换内核后请从首个代码单元开始运行。
2. 已准备预训练权重时，使用 TSFM 内核运行 P05。若跳过 P05，请在 P06 中设置 **`INCLUDE_TSFM = False`**。P06 仅汇总本次实验生成的记录。
3. P02 至 P05 使用 `task.backtest()` 生成回测结果。使用 `scores()` 计算指标、`plot_predictions()` 绘制曲线或 `export()` 导出结果。统计模型按地区拟合，机器学习和深度学习模型使用历史窗口，时间序列基础模型在各起点更新输入并保留预训练权重。
4. 切换至基础内核。P06 使用 `BacktestResult.load()` 读取各组结果，并通过 `BacktestResult.combine()` 合并。P07 支持选择地区和预测步长，导出 PDF、PNG、SVG 及 `report.html`。重新运行任一模型后，需依次重新执行 P06 和 P07。

在 `outputs/practice/` 下按 P01 打印的目录查找结果。各模型课保留 `predictions.csv`、`scores.csv` 等文件。P06 汇总地区和步长评分、排名、高峰月误差及协变量带来的变化。P07 最后一个代码单元显示报告路径。[分区图说明](examples/geo_demo/README.md) 介绍了如何替换边界。随附方块仅演示地区匹配。

`practice.py` 在 `outputs/practice/current.json` 中保存本次实验配置，切换内核后可继续使用。每个教程目录只保留一份当前配置。使用相同设置重复运行会更新原有结果。更换数据、实验参数或 EpiAI 版本后，请从 P01 重新执行。不同地区或不同测试期的排名不宜直接比较。

分享报告前，请核对数据授权、地区标识和小样本信息。仅导出允许共享的结果文件。

## 科研绘图与图像导出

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

## 本地多地区预测服务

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

## 模型调用参数

- `compare()` 默认看提前一步的预测。要比较完整的三个步长，可用 `backtest(…, coverage="complete")`。`skip_on_error=False` 能让 `compare()` 在模型失败时显示具体原因。
- ARIMA 或 Prophet 拟合时若用了外生变量，预测时也要按训练列顺序提供未来各月的值。`vault.predict(horizon=3, X_future=...)` 可以接收按月排列的 DataFrame。
- `best("MAE")`、`best("RMSE")` 和 `best("MAPE")` 选误差较小的模型。R² 和 PearsonR 选较大值。多目标时可用 `target` 指定病种，`metrics_by_target` 按目标列出各项指标，`metrics` 对各目标等权汇总。
- DLinear 能同时预测多个目标。多目标的 `test_predictions` 和 `predict` 结果含 `target` 列。TSFM 可直接调用 `predict`，多起点回测则按 P05 传入已加载的模型。

## 常见问题与排查方法

| 问题 | 排查步骤 |
|---|---|
| 找不到 `environment.yml`、本地安装包或示例 CSV | 确认已全部解压，终端目录中能看到 README 和 `packages/` |
| 环境已存在，或创建时出现 `Pip failed` | 检查网络和磁盘。若基础环境已建好，激活后在教程目录执行 `python -m pip install -r requirements.txt` |
| 终端自检通过，Notebook 找不到 EpiAI 或新方法 | 核对右上角内核。在代码单元中运行 `import sys` 和 `print(sys.executable)`，与终端路径比较。升级后重启内核 |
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

D01 至 D06 和四套模板使用合成数据。示例地区名称用于演示数据匹配。P01 至 P07 的示例结果也来自合成面板。软件版本或硬件不同可能导致数值差异，建议先核对月份、样本数量、数组形状和计算方法。

第 07 课的风险等级和阈值仅用于教学，不能作为实际预警标准。历史回测反映模型在留出期的表现。基于全部历史数据重新训练后，仍需使用后续观测进行验证。
