# T2　单城市 · 病例与气象

这里的 CSV 均为合成练习数据。每份模板都是从独立文件生成一张月表。请先在解压目录的 `Pipline` 根目录运行 D01，或在相同位置的 Notebook 中运行下面的代码。

```python
from templates.prepare import reproduce
panel = reproduce("T2")
print(panel.head())
```

- 输入为 `cases.csv`, `weather.csv`。月份使用 `YYYY-MM`。病例是当月报告数，气温单位为 °C，降水为月累计 mm，人口单位为人，日期使用 `YYYY-MM-DD`。未用到的字段不用添加。
- 清洗代码在上一级目录的 `prepare.py`。本例输出到 `outputs/D01/T2.csv`，运行时会与 `expected.csv` 逐值比较，本例应有 96 行。
- 复制整份模板到 `my_data/T2` 后只替换输入文件。调用 `reproduce("T2", "my_data/T2", compare=False)`。示例答案对照会关闭，输入质量检查仍然有效。输出会覆盖同名练习结果。
- 试删天气表中的一行，观察主键差异。两张表按月份合并，不能按行号并排粘贴。

下一步可在第 02 课将 `SOURCE` 改成 `Path("outputs/D01/T2.csv")`。
第 03 课请同时将 `SOURCE` 和气象列名改为对应的输入文件、`temperature` 与 `precipitation`，并更新示例输出标签。
