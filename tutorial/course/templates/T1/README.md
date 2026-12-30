# T1　单城市病例月报

在教程根目录（包含 `workshop.py` 和 `templates/` 的目录）运行 D01 第 5 节，或在同一目录的 Notebook 中执行下面的代码。

## 输入文件

CSV 使用 UTF-8 编码。按下表保留列名，`time` 采用 `YYYY-MM`。病例表只包含一种疾病。只保留同一城市的记录，每月一行，月份应连续且无重复。

| 文件 | 列名 | 取值要求 |
|---|---|---|
| `cases.csv` | `time,cases` | `cases` 为当月新增报告数，取非负整数。明确报告零例时填 0，缺报须回查 |

## 运行合成示例

```python
from templates.prepare import reproduce

panel = reproduce("T1")
print(panel.shape)
print(panel.head())
```

程序将结果与 `templates/T1/expected.csv` 逐项核对，通过后写入 `outputs/D01/T1.csv`。示例应有 96 行。

## 使用自有月报

将 `templates/T1/` 复制到 `my_data/T1/`，在副本中替换上表列出的输入文件。在 D01 第 5 节设置 `MY_TEMPLATE = "T1"`，或运行下面的代码。

```python
from templates.prepare import reproduce

panel = reproduce("T1", "my_data/T1", compare=False)
print(panel.head())
```

`compare=False` 仅跳过与示例值的比对，仍检查输入质量。输出写入 `outputs/D01/custom/T1.csv`。重跑合成示例会保留该文件，重复处理自有月报则会更新它。

## 训练与评估

在第 02 课的首个代码单元中修改以下设置。使用示例时，将路径改为 `outputs/D01/T1.csv`。

```python
from pathlib import Path

SOURCE = Path("outputs/D01/custom/T1.csv")
TITLE = "请填写城市和病种"
```

默认设置需要至少 75 个连续月份，其中 24 个月用于验证、36 个月用于测试，训练一个样本至少需要 15 个月。
