# T4　多地区病例、气象与人口数据

在教程根目录（包含 `workshop.py` 和 `templates/` 的目录）运行 D01 第 5 节，或在同一目录的 Notebook 中执行下面的代码。

## 输入文件

CSV 使用 UTF-8 编码。按下表保留列名，`time` 采用 `YYYY-MM`。病例表只包含一种疾病。每个地区每月一行，`region_id` 用文本保存，保留前导零。各地区须覆盖相同的连续月份。

人口按每个月末已公布的最近一条记录匹配。例如，4 月 15 日公布的人口数从 4 月末开始可用。各地区至少需要一条在研究期首月末或之前公布的人口记录。

| 文件 | 列名 | 取值要求 |
|---|---|---|
| `cases.csv` | `region_id,time,cases` | `cases` 为当月新增报告数，取非负整数。明确报告零例时填 0，缺报须回查 |
| `weather.csv` | `region_id,time,temperature,precipitation` | 月平均气温（°C）和月累计降水量（mm）。降水量不能为负。覆盖的地区和月份须与病例表一致 |
| `population.csv` | `region_id,published_on,population` | 公布日期（`YYYY-MM-DD`）和人口数（人，正整数）。每个地区同一天仅保留一条公布记录 |

## 运行合成示例

```python
from templates.prepare import reproduce

panel = reproduce("T4")
print(panel.shape)
print(panel.head())
```

程序将结果与 `templates/T4/expected.csv` 逐项核对，通过后写入 `outputs/D01/T4.csv`。示例应有 288 行。

## 使用自有月报

将 `templates/T4/` 复制到 `my_data/T4/`，在副本中替换上表列出的输入文件。在 D01 第 5 节设置 `MY_TEMPLATE = "T4"`，或运行下面的代码。

```python
from templates.prepare import reproduce

panel = reproduce("T4", "my_data/T4", compare=False)
print(panel.head())
```

`compare=False` 仅跳过与示例值的比对，仍检查输入质量。输出写入 `outputs/D01/custom/T4.csv`。重跑合成示例会保留该文件，重复处理自有月报则会更新它。

## 训练与评估

在 `workshop.py` 中，使用自有数据时设 `SYNTHETIC = False`，运行示例时保留 `True`。重启内核，在 D06 首个单元设置 `SOURCE = "T4"`，核对输出路径、地区和起止月份。完成导出后，在 P01 加载这份数据集。

按 D06 的默认切分，每个地区至少需要连续 25 个月。若要继续运行 P02 中的季节 ETS，每个地区至少需要 30 个月。
