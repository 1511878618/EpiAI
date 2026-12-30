# 更新日志

## [v0.9.0] · 科研绘图

- 新增 12 类图、三联图和单地区、比较、地区三种批量导出方式。默认使用 13 色色板，支持自选颜色、中英文、单栏与双栏。
- BacktestResult 可直接绘图。已有预测表可从 EpiAI.viz.from_frame 接入，无需重新训练。
- 支持 PNG、PDF、SVG。批量导出同时保存数据表、图注和清单。绘图函数返回坐标轴或画布，脚本如需弹窗请在末尾调用 plt.show()。

## [v0.8.0] · 多地区预测与回测

- 分地区补齐验证和测试窗口的历史，按预测索引配对真值。比例切分使用各地共享的日期边界。
- 新增 DataFrame 与 Parquet 加载、面板校验、按地区选择和预测。单序列统计模型会拒绝混合地区。
- ForecastTask 可以从数据目录读取任务，通过 backtest 比较模型、输入组和训练方式。BacktestResult 可分组评分、绘图、导出和核验。
- 旧版多地区训练若使用验证损失早停，建议重训后对照。使用过旧版训练器汇总分数的项目应重算测试误差。

## [v0.7.1] · 本地修复版

- 修复 ARIMA 和 Prophet 的外生回归项传递，验证预测期输入。
- DLinear 增加多目标输出，保留原有单目标权重结构。按目标存取预测、评分及模型选择结果。
- 误差类指标按最小值选优，严格模式传播训练异常。DataFrame 训练输入使用内存流。
- 提供 StatsForecast 和四个 TSFM 系列的独立安装扩展。TSFM 仍使用预训练权重直接推理。

## [v0.7.0] — 2026-06-24

### 新增
- **风险预警模块** (`EpiAI.risk`)：RiskScorer（4 种评分方法）+ WarningRule（3 种融合策略 + 连续升级检测）
- **DeploymentRuntime 重构**：`predict(horizon=N)` 返回 pd.DataFrame，移除 `predict_range` / `backtest` / `pred_matrix`
- **data_table 构造参数**：`DeploymentRuntime(vault, data_table=history_df)`，`_history_end_time` 自动推断
- **update_ts()**：TS 模型滑动窗口重训 + transform 自动处理 + `_last_ds` 自动更新
- **全 torch 模型输入归一化**：`nn.LayerNorm(input_dim)` 开头（input_dim>1 时生效）
- **BSTS 重写**：PyMC MCMC 完整实现（niter+burn+后验投影预测 + 置信区间）
- **模型清单文档**：`docs/guides/models.md`，22 个模型输入/输出/场景速查

### 修复
- TCN 时间塌陷：无归一化 → 添加 `BatchNorm1d` 到 `TemporalBlock`
- inverse_predictions 只反变换 step 0：改为反变换全部 horizon 步
- ARIMA/STLM `forecast()` 使用 `predict(n_periods=N)` 导致 NaN：实际为正确方法，保持 `predict(n_periods=...)`
- 时序模型 `forecast()` 因 gap 过长收敛到均值：文档说明需先调 `update_ts()`
- MLP `input_norm` 被重复添加两次（`LayerNorm(1)` 输入单特征时输出全零 → PearsonR=NaN）
- LGBM `MultiOutputRegressor` 性能：添加 `device='gpu'` 启用 GPU 训练

### 变更
- `TrainResult`：移除 `pred_detail` 字段
- `DeploymentRuntime` 文档重构：api-deployment.md / deployment_runtime.md / guides/deployment.md
- `inverse_predictions` 改为反变换全部 horizon 步（影响 `_build_result` + `InferencePipeline`）

## [v0.6.0] — 2026-06-17

### 修复
- `inverse_predictions` 原地修改 `bundle.test_y` 导致重复运行 inf/NaN
- `inverse_predictions` 列名不匹配导致 StandardScaler 逆变换无效
- 预测值写到 `[:, -1, i]`（末步）而非 `[:, 0, i]`（首步）
- 窗口未裁剪，`test_y[:,0,:]` 前 `context_len - lookback` 个值不对应 test_df
- `DateFeatures` 无 `inverse` 阻断逆变换链
- `Identity` 无 `inverse`，且 `transform(self, pd.DataFrame)` 参数名错误
- 教程绘图中 `get_y_series()` 返回标准化值与预测值（原始尺度）不匹配
- 自回归场景 `feature_cols ∩ target_cols` 时特征列为空

### 新增
- `PipelineBundle.get_y_series_inverse()` / `get_X_series_inverse()` — 惰性逆变换，不污染 bundle 状态
- `DeploymentRuntime.update_model()` TS 模型显式更新接口
- CI: `.github/workflows/pytest.yml`
- `CONTRIBUTING.md`、`.pre-commit-config.yaml`
- 文档重构：index / quickstart / architecture / data-pipeline + 4 篇模块指南

### 变更
- torch 改为可选依赖 `EpiAI[torch]`
- 测试文件 `test_phaseN` → 功能名
- pyproject.toml v0.5.0

## [v0.5.0] — 2026-06-16

### 新增
- 文档体系重构：index / quickstart / architecture / data-pipeline + 4 篇模块指南
- 每篇指南包含功能介绍 + 扩展指南（如何加新 Transform / Split / 模型 / 范式 / 部署后端）

### 变更
- docs/ 目录重组，旧文档移至 docs/archive/
- `.pre-commit-config.yaml`：black + ruff + trailing-whitespace
- `CONTRIBUTING.md`：开发环境、代码风格、PR 流程
- CI：`.github/workflows/pytest.yml`（Python 3.10–3.12）
- `MANIFEST.in`：打包数据文件
- 测试文件从 `test_phaseN` 重命名为功能名
- `tutorial/tutorial-dengue-1.ipynb` 移除（重复文件）

## [v0.4.0] — 2026-06-15

### 新增
- `DeploymentRuntime`：生产部署运行时，统一 data_table、时间连续性检查、持久化
- `ModelVault`：多模型存储、对比表、批量推理
- `SlidingWindow.apply_features_only()`：推理时只需特征列，无需目标列
- `InferencePipeline`：单模型推理管道（变换→滑窗→预测→反标准化）
- `TorchMixin.predict()`：默认 forward + no_grad + 自动设备对齐
- `EpiAITrainer` 三路路由：torch epoch 循环 / sklearn 一次 fit / TS rolling origin
- 10 个 PyTorch 模型注册：MLP / LSTM / CNN / CNN-LSTM / ResNet / TCN / Transformer / DLinear / Autoformer / TimesNet
- 6 个 sklearn 模型注册：RF / XGB / LGBM / SVR / GLM / TabPFN
- 2 个 TS 模型注册：ARIMA / ETS
- `tutorial-full.ipynb`：完整流程教程（留数据→训练→逐月 feed→对比）

### 修复
- `StandardScaler.transform/inverse` 列对齐：`self.mean_[cols].values` 过滤，避免 Pandas index 对齐产生新列
- `RobustScaler.transform/inverse` 同上
- `_build_result` 中窗口模型的 y_true 改为 `test_y[:, 0, :]`（窗口目标首步）
- `_compute_metrics` 只比 `y_pred[:, 0, i]`（首步），不再混拼所有 horizon 步
- `inverse_predictions` 用 `[:, 0, i]` 而非 `[:, -1, i]`
- val/test 窗口上下文长度改为 `lookback + horizon - 1`，确保首步覆盖全部测试点
- ARIMA 数据泄漏：剥离 X 中与 target 重叠的列，防止未来值作为外生变量
- AdamW kwargs 过滤：只传 lr/weight_decay 等有效参数，block max_epochs/batch_size
- TorchMixin.predict() 输入 tensor 自动 `to(device)`
- TS 模型 forecast 滑动输出：`forecast(horizon + feed_count)[-horizon:]`

## [v0.3.0] — 2026-06-10

### 新增
- `PipelineBundle` DataFrame 方法：`get_y_series()` / `get_X_series()`
- `EpiAITrainer` 统一训练入口
- `@register` / `get()` / `list_models()` 模型注册系统
- `BaseForecaster` + 3 个 Mixin（TorchMixin / SklearnMixin / TSMixin）

### 修复
- FeatureLag 多实体跨边界滞后修复

## [v0.2.0] — 2026-06-05

### 新增
- `ForecastPipeline` 数据管道调度器
- 6 种数据拆分策略（TimeSplit / EntitySplit / EntityTimeSplit / CustomIndexSplit / NoSplit / CrossValidationSplit）
- 8 种数据变换（Identity / StandardScaler / RobustScaler / Log1pTransform / BoxCoxTransform / SelectColumns / DateFeatures / FeatureLag）
- `SlidingWindow` 滑窗生成
- `CsvLoader` / `FeatherLoader` / `TensorLoader` 数据加载器

## [v0.1.0] — 2026-06-01

### 新增
- 项目初始化，基础数据抽象层
- `TimeSeriesData` / `SplitResult` / `WindowBundle` 容器
- `OmicronV2`、`MultiTargetCityDatasetBuilder` 等旧版数据处理类
