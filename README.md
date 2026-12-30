# EpiAI — 传染病爆发预测框架

**[EpiAI 官方实战教程](https://1511878618.github.io/EpiAI/)** · [28 课目录](https://1511878618.github.io/EpiAI/#courses) · [科研绘图图册](https://1511878618.github.io/EpiAI/gallery.html) · [多地区示例报告](https://1511878618.github.io/EpiAI/report.html) · [下载教程与安装包](https://1511878618.github.io/EpiAI/#downloads)

以虫媒传染病预测为例，从一座城市的月报开始，逐步学习多源数据构建、四类模型回测和科研绘图。可直接在线阅读。运行示例时，请使用完整教程内附的 EpiAI 0.9.0 和环境配置。[网站维护说明](website/README.md)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Tutorial version](https://img.shields.io/badge/EpiAI-v0.9.0-00695c.svg)](https://1511878618.github.io/EpiAI/#downloads)

**EpiAI** 是一个端到端的传染病爆发预测框架，专为疫情监测与预警设计。
内置 **63 个注册名**（时间序列 39 + 机器学习 5 + 深度学习 10 + TSFM 9），核心价值是**一键完成「训练 → 部署 → 风险预警」全流程**：数据处理、批量训练对比、多模型管理、生产部署、风险评分与预警评估，全部封装在一个 `ForecastTask` 工作流中。

---

## 科研绘图（0.9.0）

安装本地 wheel 后，已有的回测结果可直接绘图。默认使用白底和内置的 13 色色板。单图返回 Matplotlib 的 Axes，可以继续添加标注或传入已有的坐标轴。

```python
from EpiAI import viz

result = task.backtest(["rf"], season=12)
ax = result.plot_predictions(step=1)
viz.savefig(ax, "figures/forecast")
result.export_figures("figures/summary", preset="single")
```

[科研绘图指南](docs/guides/visualization.md) 包含 12 类图的使用方法、已有预测表的接入方式和批量导出示例。旧脚本在交互窗口看图时，请显式调用 `plt.show()`。

## 多地区预测

用地区和时间标记每条记录。读取带有数据说明的目录后，可以在共同的预测月份上比较模型。

```python
from EpiAI import ForecastTask

task = ForecastTask.from_dataset("data/standard/my_dataset")
result = task.backtest(["rf"], mode="pooled", season=12)
print(result.scores(by=["entity", "step", "target"]))
result.export("outputs/rf")
```

[多地区预测指南](docs/guides/panel.md) 还介绍如何直接使用 DataFrame、设置分界日期、逐地训练和汇总不同环境生成的结果。Parquet 支持需要安装 pyarrow，可选用 `EpiAI[parquet]`。

## 特性

- **54 个可训练模型与 9 个预训练模型规格** — StatsForecast 33 个（ARIMA/ETS/Theta/TBATS/Croston 等，统一 `sf_` 前缀）+ 原生 TS 6 个（ARIMA/ETS/Prophet/Serfling/STLM/BSTS）+ sklearn 5 个 + PyTorch 10 个，统一训练接口
- **ForecastTask → ModelVault 全流程** — `compare()` 批量训练评估 → `fit_full()` 全量数据训练最终模型 → `predict()` 预测 + 风险评分；vault 为自包含生命周期单元，server 端 load vault 即可
- **通用 Adapter 接入** — `register_backend()` 一行注册任意 `fit(y, X) → predict(h, X)` 后端模型，无需逐个写包装器
- **指纹缓存** — `compare(cache_dir=...)` 按数据 + 配置指纹自动缓存训练结果，数据/配置不变时秒级复用
- **置信区间** — `predict(horizon, level=95)` 为支持 CI 的模型自动追加 `_lo` / `_hi` 区间列
- **风险预警模块** — 基于百分比/绝对值的区间划分（分位数/阈值/Z-score/环比），多级风险（0-3）或二分类预警（`"quantile@0.90"`）；`evaluate_risk()` 在 compare 档案上做校准式评估——为每个 (模型 × 策略) 估计 Youden 最优 cutoff 并固化，上线后 `predict()` 按模型专属阈值输出 0/1 报警
- **生产部署** — `data_table` 原始尺度统一管理、时间连续性检查、`feed()` 追加新数据、`fit_full()` 全量重训、`save()/load()` 持久化
- **Transform 透明化** — 模型内部统一处理归一化/逆归一化，用户只接触原始尺度数据
- **全 GPU 支持** — XGB/LightGBM (GPU) + PyTorch (CUDA)

---

## 快速安装

```bash
git clone https://github.com/1511878618/EpiAI.git
cd EpiAI
pip install -e .                          # 基础安装（sklearn 模型）
pip install -e ".[ts]"                    # 加 ARIMA/ETS/STLM（pmdarima + statsmodels）
pip install statsforecast                 # 加 33 个 sf_ 时间序列模型（推荐）
pip install -e ".[torch]"                 # 加深度学习
pip install -e ".[xgb,lgbm]"              # 加树模型
pip install -e ".[all]"                   # 全部
```

---

## 三分钟入门

```python
from EpiAI import ForecastTask

# ── 1. 定义预测任务 ──────────────────────────────
task = ForecastTask(
    data="data.csv",        # CSV 路径或 DataFrame
    target="cases",         # 目标列（可传 list 实现多目标）
    time_col="time",
    freq="MS",              # 显式指定频率；不传则自动推断
    horizon=6,              # 预测未来 6 期
)

# ── 2. 批量训练 + 对比排行（评估建档）──────────
vault = task.compare(
    ["sf_auto_ets", "sf_holt_winters", "sf_theta", "xgb"],
    cache_dir="cache/",     # 指纹缓存（可选），二次运行秒加载
)
print(vault.summary())          # 按 PearsonR 排序的对比表
print("最佳模型:", vault.best("R2"))

# ── 3. 全量训练最终模型（升级到上线态）+ 风险评分
vault.fit_full(
    [vault.best("PearsonR")],
    risk=["quantile", "zscore"],
)

# ── 4. 预测（含置信区间 + 风险等级列）────────────
report = vault.predict(horizon=6, level=95)
print(report)
# → 列: time | model_pred | model_lo | model_hi | model_quantile | model_zscore

# ── 5. 新数据到达 → 追加 → 再预测 ───────────────
vault.feed(new_df)              # 只追加数据，不重训
report2 = vault.predict(horizon=6)

# ── 6. 持久化（server 端 load vault 即可）───────
vault.save("/tmp/epiai_vault/")
```

---

## API 使用

### 1. ForecastTask — 定义问题 + 创建数据

`ForecastTask` 只负责定义预测问题并驱动建档，产物是自包含的 `ModelVault`：

```python
task = ForecastTask(
    data=df,                # DataFrame 或 CSV 路径
    target="cases",         # 目标列，支持 list 多目标
    features=["t2m"],       # 外生特征列；默认 None = 纯自回归
    time_col="time",        # 时间列名
    freq="MS",              # 显式指定；None 时自动推断（打印推断结果）
    horizon=12,             # 预测步数
    lookback=12,            # 窗口模型（sklearn/torch）的回溯长度
    split=TimeSplit(train_ratio=0.7, val_ratio=0.15),
    transforms=Compose([StandardScaler()]),   # 默认 None（不变换）
)
```

### 2. compare() — 批量训练评估 + 建档（vault 进入评估态）

```python
vault = task.compare(
    ["sf_auto_ets", "sf_holt_winters", "sf_theta", "xgb", "lstm"],
    cache_dir="cache/",     # 每个模型缓存为 cache/{name}.pkl
)
```

- 数据 + 配置（freq/lookback/horizon/features/split）生成指纹，指纹不变则直接加载缓存，秒级复用
- 返回 `ModelVault`（phase="eval"，只存评估档案，评估权重默认不留）：
  - `vault.summary()` — 按 PearsonR 降序的指标对比表（MAE/R2/PearsonR/MAPE）
  - `vault.best("R2")` — 指定指标的最优模型名
  - `vault.test_predictions` — `{model: DataFrame(time, y_true, y_pred)}`，用于预警回测与绘图
  - `vault.evaluate_risk(risk=["quantile@0.90", "zscore@1.0"], persist=True)` — 校准式预警评估：逐 (模型×策略) 输出 Youden 最优 cutoff / AUC 等，固化后 `predict()` 按模型专属 cutoff 报警
  - 评估态不允许 `predict()`——必须先 `fit_full()`

### 3. fit_full() — 全量数据训练最终模型（原地升级到上线态）

```python
vault.fit_full(
    ["sf_auto_ets"],                    # 模型名（str 或 list）；缺省 = 重训当前上线模型
    cache_dir="cache/",
    risk=["quantile", "zscore"],        # 可选：同时挂载在线风险评分器
)
```

- 运行区 `models` 替换为 100% 数据训练的权重（无留出集，模型见过全部数据）
- `phase` → "full"，此后 `predict()` / `feed()` 可用；`fit_history` 留痕
- 评估档案（metrics/test_predictions）保持不变，用于选型与预警回测
- vault 自带 task 档案与全量数据，因此服务器端无需训练脚本即可再次 `fit_full()`

`risk` 参数两种语法：

| 写法 | 含义 |
|------|------|
| `"quantile"` / `"zscore"` / `"threshold"` / `"pct_change"` | 多级风险 0-3（默认 70/90/95 分位、1/2/3σ 等） |
| `"quantile@0.90"` / `"zscore@2.0"` / `"threshold@500"` | 二分类预警：超过阈值 → 警报 |

多个评分器并存于 `vault.risk_scorers` 字典，`predict()` 时每个评分器生成一列 `<模型>_<方法>`（如 `sf_auto_ets_quantile_0_90`）。

若同一策略已用 `evaluate_risk(..., persist=True)` 固化校准档案（`vault.risk_cutoffs`），`predict()` 对该模型改用**模型专属 cutoff** 判定（0/1 = 预测值 > cutoff）；该策略下未校准的模型列为 NaN（明确不报警，不静默套用统计阈值）。仅当策略完全没有校准档案时才回退到评分器的统计阈值判定。

### 4. ModelVault — 预测 / 追加 / 重训 / 持久化

```python
from EpiAI.inference import ModelVault

# 预测：原始尺度，行 = 未来时间点
report = vault.predict(horizon=6, level=95)
#   level=95 → 支持 CI 的模型追加 {model}_lo / {model}_hi 列

# 新观测到达：只追加数据，模型不动（模型在上线后冻结）
vault.feed(new_df)                  # 校验时间连续性后追加

# 模型更新（结构性变化后全量重训）
vault.fit_full(model_names=["sf_auto_ets"], cache_dir="cache/")

# 持久化（server 端唯一加载单元）
vault.save("/tmp/epiai_vault/")
loaded = ModelVault.load("/tmp/epiai_vault/")     # 服务器加载
report = loaded.predict(horizon=6)
```

> 旧 `DeploymentRuntime` 已并入 `ModelVault`，保留为兼容壳；旧部署目录仍可加载。

### 5. 模型注册表

```python
from EpiAI.models import get, list_models

list_models()                        # 完整环境可见 63 个注册名
list_models("ts")                    # 时间序列（39 个）
list_models("torch")                 # 深度学习（10 个）
list_models("ts", exogenous=True)    # 支持外生变量的 TS 模型
list_models("tsfm", target_dim="n")  # 支持多目标的时间序列基础模型

model = get("sf_auto_arima")(season_length=12)   # 大小写不敏感
```

模型名即注册名（小写）：StatsForecast 统一 `sf_<算法名>`，如 `sf_auto_ets`、`sf_holt_winters`、`sf_mstl`。

### 6. 在线风险评分

`vault.fit_full(..., risk=[...])` 或 `vault.attach_risk(...)` 挂载基于
百分比/绝对值的区间划分评分器，挂载后 `predict()` 自动附加风险列：

```python
vault.fit_full(["sf_auto_ets"], risk=["quantile", "zscore"])
preds = vault.predict(horizon=12)      # 每模型附 <模型>_quantile / _zscore 列
```

### 7. 预警校准与回测评估（Youden cutoff）

事件规则与模型阈值解耦：风险策略（`"quantile@0.90"` / `"zscore@1.0"` /
`"threshold@500"` …）作用于**测试段 y_true** 生成真实事件标签（基准统计
只取训练段，可复现）；随后对每个模型在**测试段 y_pred** 上扫阈值，取
Youden（sens + spec − 1）最大的点作为该模型的专属 `cutoff`——
模型有偏/尺度不同，报警阈值必须逐模型校准。

```python
report = vault.evaluate_risk(
    risk=["quantile@0.90", "zscore@1.0"],   # 一个或多个策略（@level 语法）
    persist=True,                            # 固化 cutoff 到 vault.risk_cutoffs
    verbose=True,
)
# → 列: strategy | model | auc | cutoff | youden | sens | spec |
#       hit_rate | fa_rate | precision | recall | f1 |
#       n_alerts | n_events | tp | fp | fn | tn
```

- `cutoff` 为 NaN = 该模型无法校准（测试段无事件/全事件/预测全 NaN），不会固化
- **冻结语义**：只有显式 `persist=True` 才写入/更新 `vault.risk_cutoffs`；
  `feed()` / `predict()` / 模型重训均不改动已固化 cutoff；换预警策略 =
  换 spec 重新 persist
- 固化后 `predict()` 的 `<模型>_<策略>` 列即 `预测值 > 该模型 cutoff` 的 0/1 判定
- 旧签名 `evaluate_risk(method="quantile", level=0.90)` 仍兼容（等价于
  单个策略）；`evaluate.warning_report()` 已废弃，仅作转发

### 8. 扩展：注册新模型

```python
# 方式一（推荐）：通用 Adapter — 任意 fit(y,X) / predict(h,X) 后端一行注册
from EpiAI.models.adapter import register_backend

register_backend("my_model", MyBackendCls,
                 defaults=dict(season_length=12),
                 exogenous=True)

# 方式二：实现 BaseForecaster + Mixin，@register 声明
from EpiAI.models.base import SklearnMixin
from EpiAI.models.registry import register

@register("MyModel")
class MyForecaster(SklearnMixin):
    def fit(self, train_x, train_y, val_x=None, val_y=None): ...
    def predict(self, x): ...
```

无需修改任何其他文件，注册后自动进入 `list_models()` / `ForecastTask.compare()`。

---

## 三大模型族

| 族 | 范式 | 训练方式 | 模型数 |
|----|------|---------|--------|
| **时间序列** | `"ts"` | 统计推断，fit_sequence + forecast | 39（StatsForecast 33 + 原生 6） |
| **机器学习** | `"sklearn"` | 批量 fit，滑窗输入 | 5 |
| **深度学习** | `"torch"` | 梯度下降，GPU/CPU，滑窗输入 | 10 |

训练接口完全统一：

```python
# 时间序列 — 自动走 fit_sequence / rolling origin
EpiAITrainer(model=get("sf_auto_ets")(season_length=12)).fit(bundle)

# 机器学习 — optimizer 自动忽略
EpiAITrainer(model=get("xgb")(...)).fit(bundle)

# 深度学习 — AdamW + early stopping
EpiAITrainer(model=get("lstm")(...)).fit(bundle)
```

> 大部分场景无需直接使用 `EpiAITrainer`，`ForecastTask.compare()` 内部已封装。

---

## 模型一览

从 0.7.1 开始，`vault.metrics_by_target` 按模型和目标记录指标。`vault.best("MAE", target="cases")` 取误差最小的模型，相关系数和 R² 则取最大。多个目标的预测结果按日期、目标列出，单目标保持原格式。可用 `skip_on_error=False` 在拟合失败时直接查看异常。原生 ARIMA 和 Prophet 使用外生变量拟合后，需在预测时提供 `X_future`。

四个系列的 9 种时间序列基础模型通过 `get(name)(...).predict(context, horizon=3)` 推理，见 [TSFM 指南](docs/guides/tsfm.md)。注册名与本机可运行的后端数量可能不同。

完整清单（63 个注册名：类别 / 外生变量支持 / 多目标支持 / 注册名）见 **[MODEL_LIST.md](MODEL_LIST.md)**，摘要如下：

### 时间序列（39 个）

| 来源 | 数量 | 代表模型 | 注册名前缀 |
|------|------|---------|-----------|
| **StatsForecast 后端** | 33 | AutoARIMA / AutoETS / Holt-Winters / MSTL / TBATS / Theta 族 / Croston 族 / GARCH | `sf_*` |
| **EpiAI 原生** | 6 | ARIMA(pmdarima) / ETS / Prophet / Serfling(傅里叶季节回归，传染病基线) / STLM / BSTS | 算法名 |

### 机器学习（5 个，滑窗模式）

| 模型 | 注册名 | 特性 |
|------|--------|------|
| Random Forest | `rf` | 带 SHAP 可解释性 |
| XGBoost | `xgb` | GPU 加速，SHAP 可解释性 |
| LightGBM | `lgbm` | GPU 加速（MultiOutputRegressor） |
| SVR | `svr` | RBF 核，小数据泛化好 |
| Linear Regression | `linearreg` | 基线，极快 |

### 深度学习（10 个，滑窗模式）

| 模型 | 注册名 |
|------|--------|
| MLP / LSTM / CNN / CNN-LSTM / ResNet | `mlp` `lstm` `cnn` `cnn-lstm` `resnet` |
| TCN / Transformer / TimesNet / DLinear / Autoformer | `tcn` `transformer` `timesnet` `dlinear` `autoformer` |

---

## 部署流程

```python
# 训练侧：评估建档 → 全量训练 → 上线
task = ForecastTask(data=df, target="cases", time_col="time", freq="MS", horizon=12)
vault = task.compare(["sf_auto_ets", "sf_holt_winters"], cache_dir="cache/")
vault.fit_full([vault.best("PearsonR")], risk="quantile")

# 服务器侧：加载 vault → 预测 → 新数据 → 全量重训
from EpiAI.inference import ModelVault
vault = ModelVault.load("/path/to/vault/")
preds = vault.predict(horizon=12, level=95)
vault.feed(new_month_data)        # 追加新观测
vault.fit_full()                  # 全量数据重训上线模型
preds = vault.predict(horizon=6)
```

核心设计：
- **vault = 档案 + 运行态**：评估档案（metrics/test_predictions/任务配置）与
  上线模型（fit_full 全量权重）同处一个自包含单元，server 端 load vault 即拥有一切
- **data_table** 存原始尺度数据，模型内部 `InferencePipeline` 透明处理 transform/inverse
- **fit_full 后 TS 模型 gap=0** — `_last_ds` 与数据末尾对齐，直接从最新观测外推
- **feed() 只追加数据** — 上线后模型冻结，避免隐式重训带来的不一致

---

## 风险预警模块

| 组件 | 说明 |
|------|------|
| `attach_risk(risk)` / `fit_full(risk=...)` | 基于百分比/绝对值的区间划分（quantile/threshold/zscore）挂载到 vault |
| `predict()` | 自动为每个模型附加 `<模型>_<方法>` 风险列（多级 0-3 或二分类） |
| `evaluate_risk(risk, persist=True)` | 校准式评估：测试集上按事件标签扫每个模型的预测值求 Youden 最优 cutoff，输出 cutoff/youden/AUC/命中率/误报率；persist 固化到 `vault.risk_cutoffs`，`predict()` 即按模型专属 cutoff 报警 |

```python
# 推荐：校准式预警（模型专属 cutoff）
vault.evaluate_risk(risk=["quantile@0.90", "zscore@1.0"], persist=True)
vault.fit_full([...])                    # 全量训练上线模型
report = vault.predict(horizon=6)
# 新增列: sf_auto_ets_quantile_0_90 (0/1 = 预测值 > 该模型校准 cutoff)

# 兜底（未校准）：attach_risk 挂统计阈值评分器，predict 按分位判定
vault.attach_risk("quantile@0.90")
report = vault.predict(horizon=6)
# 新增列: sf_auto_ets_quantile_0_90 (0/1，按训练段 90% 分位统计阈值)
```

---

## 核心架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        用户代码（推荐入口）                       │
│  ForecastTask(data, target, freq)                               │
│    → compare(models, cache_dir) → ModelVault (phase=eval)      │
│    → vault.fit_full([best], risk=...)  → ModelVault (phase=full)│
│    → predict(horizon, level) / feed() / evaluate_risk(persist)  │
├─────────────────────────────────────────────────────────────────┤
│  数据层                         模型层                   运行层  │
│  CsvLoader/FeatherLoader   register / register_backend  ModelVault │
│  TimeSplit(7 种拆分)       Adapter(通用后端适配)         (唯一生命周期单元) │
│  Compose(8 种变换)         BaseForecaster:               RiskScorer │
│  SlidingWindow             TSMixin/SklearnMixin/         (兼容壳: │
│  PipelineBundle            TorchMixin                    DeploymentRuntime) │
│                            EpiAITrainer.fit(bundle)               │
└─────────────────────────────────────────────────────────────────┘
```

---

## 文档

| 文档 | 说明 |
|------|------|
| [模型清单](MODEL_LIST.md) | 63 个注册名的类别 / 外生变量 / 多目标 / 注册名 |
| [服务器端指南](README-server.md) | 合作者向：vault 加载 → 预测 → 新数据 → 更新 |
| [快速上手](docs/quickstart.md) | 5 分钟跑通完整流程 |
| [框架架构](docs/architecture.md) | 整体分层、设计原则 |
| [数据管道](docs/data-pipeline.md) | 加载 / 拆分 / 变换 / 滑窗 |
| [数据模块指南](docs/guides/dataset.md) | 添加新 Transform / Split |
| [训练指南](docs/guides/training.md) | 训练器配置 |
| [部署指南](docs/guides/deployment.md) | 推理 / 部署 / 迁移 |
| [部署 API](docs/api-deployment.md) | DeploymentRuntime 接口（并入 ModelVault） |
| [风险预警指南](docs/guides/risk.md) | RiskScorer 使用与扩展 |
| [极简流程教程](tutorial/tutorial_workflow.ipynb) | 训练 → 全量训练 → 服务器加载预测 |
| [登革热教程](tutorial/tutorial-dengue.ipynb) | 登革热：模型对比 + 部署 |
| [更新日志](CHANGELOG.md) | 版本历史 |

---

## 依赖

| 依赖 | 用途 | 必需 |
|------|------|------|
| `pandas`, `numpy` | 数据处理 | ✅ |
| `scikit-learn` | 基础模型 / 评估 | ✅ |
| `matplotlib` | 绘图 | ✅ |
| `statsforecast` | 33 个 `sf_*` 时间序列模型 | ❌ `pip install statsforecast` |
| `pmdarima`, `statsmodels` | 原生 ARIMA / ETS / STLM | ❌ `[ts]` |
| `torch` | 深度学习 (LSTM/TCN/Transformer/...) | ❌ `[torch]` |
| `xgboost` | XGB 模型 | ❌ `[xgb]` |
| `lightgbm` | LGBM 模型 | ❌ `[lgbm]` |
| `prophet` | Prophet | ❌ `[prophet]` |
| `pymc` | BSTS (MCMC) | ❌ `[pymc]` |

```bash
pip install EpiAI                      # 基础（sklearn 模型）
pip install EpiAI[ts] statsforecast    # 加时间序列模型
pip install EpiAI[torch]               # 加深度学习
pip install EpiAI[all]                 # 全部
```

---

## 开源协议

MIT License

---

## 引用

```bibtex
@software{epiai2025,
  author = {Xu, Tingfeng},
  title = {EpiAI: End-to-end Infectious Disease Forecasting Framework},
  year = {2025},
  url = {https://github.com/1511878618/EpiAI}
}
```
