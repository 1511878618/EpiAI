# T3　多地区病例月报

在教程根目录（包含 `workshop.py` 和 `templates/` 的目录）运行 D01 第 5 节，或在同一目录的 Notebook 中执行下面的代码。

## 输入文件

CSV 使用 UTF-8 编码。按下表保留列名，`time` 采用 `YYYY-MM`。病例表只包含一种疾病。每个地区每月一行，`region_id` 用文本保存，保留前导零。各地区须覆盖相同的连续月份。

| 文件 | 列名 | 取值要求 |
|---|---|---|
| `cases.csv` | `region_id,time,cases` | `cases` 为当月新增报告数，取非负整数。明确报告零例时填 0，缺报须回查 |

## 运行合成示例

```python
from templates.prepare import reproduce

panel = reproduce("T3")
print(panel.shape)
print(panel.head())
```

程序将结果与 `templates/T3/expected.csv` 逐项核对，通过后写入 `outputs/D01/T3.csv`。示例应有 288 行。

## 使用自有月报

将 `templates/T3/` 复制到 `my_data/T3/`，在副本中替换上表列出的输入文件。在 D01 第 5 节设置 `MY_TEMPLATE = "T3"`，或运行下面的代码。

```python
from templates.prepare import reproduce

panel = reproduce("T3", "my_data/T3", compare=False)
print(panel.head())
```

`compare=False` 仅跳过与示例值的比对，仍检查输入质量。输出写入 `outputs/D01/custom/T3.csv`。重跑合成示例会保留该文件，重复处理自有月报则会更新它。

## 训练与评估

在 `workshop.py` 中，使用自有数据时设 `SYNTHETIC = False`，运行示例时保留 `True`。重启内核，在 D06 首个单元设置 `SOURCE = "T3"`，核对输出路径、地区和起止月份。完成导出后，在 P01 加载这份数据集。

按 D06 的默认切分，每个地区至少需要连续 25 个月。若要继续运行 P02 中的季节 ETS，每个地区至少需要 30 个月。 T3 只有病例数，P01 仅生成 A 组，后续课程将跳过协变量增益比较。
