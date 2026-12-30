# EpiAI 服务器端使用说明

## 一、环境准备

```bash
pip install EpiAI statsforecast
```

其中 `statsforecast` 为加载 `sf_*` 系列模型所必需。

模型包（vault 目录）由训练阶段 `vault.save(path)` 生成，其结构如下：

```
epiai_vault/
├── manifest.json            # 模型清单、评估指标、生命周期阶段(phase)
├── config.json              # 训练任务档案（时间列/频率/预测步长/特征/切分边界）
├── transforms.pkl           # 变换定义（供全量重训时重建）
├── data_table.parquet       # 全量历史观测（原始尺度）
├── test_predictions/        # 评估档案：各模型测试集预测（y_true/y_pred）
├── fit_history.json         # 历次全量重训记录（可追溯）
├── risk_quantile.pkl        # 风险评分器（attach_risk 配置后生成）
└── sf_auto_ets/             # 上线模型（fit_full 权重）
    ├── model.zip
    └── meta.json
```

vault 为自包含的模型单元：加载后可直接预测、追加数据、全量重训，
无需依赖训练时的脚本或配置。

## 二、模型加载与预测

```python
from EpiAI.inference import ModelVault

# 1. 加载模型包
vault = ModelVault.load("/path/to/epiai_vault/")
print(vault)                       # ModelVault(phase=full, 3 models, 428 rows)
print(vault.summary())             # 各模型测试集指标（训练阶段评估档案）

# 2. 预测未来 6 期（level=95 时输出置信区间）
report = vault.predict(horizon=6, level=95)
report.to_csv("forecast.csv", index=False)
print(report)
```

`predict()` 返回的 DataFrame 以未来时间点为行，各列含义如下：

| 列 | 含义 |
|----|------|
| `time` | 未来时间点（与训练频率对齐） |
| `sf_auto_ets` 等 | 各模型点预测值（原始尺度） |
| `sf_auto_ets_lo` / `sf_auto_ets_hi` | 置信区间下/上界（传入 `level` 且模型支持 CI 时输出） |
| `sf_auto_ets_quantile` 等 | 风险等级（部署时配置 `attach_risk` 后输出，见第五节） |

## 三、新观测数据接入

当新一期观测数据到达时，通过 `feed()` 追加至历史数据表。
模型在部署后处于冻结状态，追加数据不会触发隐式重训。

```python
import pandas as pd

# 新数据格式须与训练数据一致：time 列 + 目标列
new_row = pd.DataFrame({"time": ["2026-05-01"], "cases": [150.0]})
vault.feed(new_row)          # 校验时间连续性后追加

# 再次预测
report2 = vault.predict(horizon=6)
```

注意事项：

- `feed()` 要求新数据首条记录的时间严格接续 `data_table` 末条记录（按频率步进）。
  时间断裂时抛出 `TimeGapError`；如需补录历史数据，可设置 `vault.strict = False`，
  使校验失败降级为警告。

## 四、模型更新

| 场景 | 推荐操作 |
|------|----------|
| 常规更新（新数据到达后的例行预测） | `vault.feed(new_data)` + `vault.predict(horizon=N)` |
| 结构性变化（暴发事件、统计口径调整）后需全量重训 | `vault.fit_full(model_names=[...], cache_dir=...)` |

`fit_full()` 使用 vault 内 `data_table` 的 100% 数据重训指定模型（无留出集），
训练后运行区模型替换为全量权重，`fit_history` 追加重训记录。vault 自带
任务档案与全量数据，因此服务器端无需任何训练脚本即可完成重训。

```python
vault.fit_full(model_names=["sf_auto_ets"], cache_dir="/tmp/refit_cache/")
```

> **非时序模型（sklearn/torch）的全量重训仍在完善中。**

## 五、风险预警

### 5.1 在线风险评分

`attach_risk()` 挂载基于百分比/绝对值的区间划分评分器（分位数、z-score、
绝对阈值），基线拟合于当前历史数据。挂载后每次 `predict()` 输出附带风险列，
列名格式为 `<模型>_<方法>`：

```python
vault.attach_risk("quantile@0.90")   # 二分类预警：预测超过 90% 分位 → 警报
report = vault.predict(horizon=6)
```

| 列名 | 说明 |
|------|------|
| `<模型>_quantile` / `_zscore` / `_threshold` | 多级风险：0 低 / 1 中 / 2 高 / 3 极高 |
| `<模型>_quantile_0_90` | 二分类预警（对应 `quantile@0.90`）：0 正常 / 1 警报 |

**校准优先级**：若同一策略已通过 `evaluate_risk(..., persist=True)` 固化
校准档案（`vault.risk_cutoffs`），`predict()` 对该模型输出 0/1 =
`预测值 > 该模型专属 cutoff`（Youden 校准，见 5.2）；该策略下未校准的
模型列为 NaN（不报警，不静默套用统计阈值）。仅当策略完全没有校准档案时，
`attach_risk()` 的统计阈值判定才生效。

### 5.2 预警校准与回测评估（Youden cutoff）

`evaluate_risk()` 在 compare 阶段留出的测试集预测上做校准式评估
（评估档案由 vault 自带，无需额外数据/脚本）：

```python
# 一个或多个风险策略（@level 语法）；persist=True 固化 cutoff
report = vault.evaluate_risk(
    risk=["quantile@0.90", "zscore@1.0"],
    persist=True, verbose=True,
)
print(report[["strategy", "model", "auc", "cutoff", "youden", "f1"]])
```

语义：
1. **事件标签（业务侧）** — 策略作用于测试段 y_true 二值化（基准统计只取
   训练段，可复现）；
2. **模型侧校准** — 每个模型在测试段 y_pred 上扫阈值，取 Youden 最大点
   作为该模型专属 `cutoff`（模型有偏/尺度不同 → 阈值必须逐模型校准）；
3. **固化与冻结** — `persist=True` 把结果写入 `vault.risk_cutoffs`
   （save/load 随 vault 持久化）；之后 `feed()` / `predict()` / 模型重训
   均不改动；换策略 = 换 spec 重新 persist。

返回列：`strategy, model, auc, cutoff, youden, sens, spec, hit_rate,
fa_rate, precision, recall, f1, n_alerts, n_events, tp, fp, fn, tn`。
`cutoff` 为 NaN 表示该模型无法校准（测试段无事件/全事件/预测全 NaN），
不会固化。

兼容：旧签名 `evaluate_risk(method="quantile", level=0.90)` 等价于单个
策略 `"quantile@0.90"`。`evaluate.warning_report()` 已废弃（仅转发）。

方法：`quantile`（百分比分位）、`zscore`（均值+k×标准差）、`threshold`
（绝对值）。事件定义可用 `event_method` / `event_level` 显式覆盖。
