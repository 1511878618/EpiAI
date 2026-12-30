# T1　单城市 · 病例

这里的 CSV 均为合成练习数据。每份模板都是从独立文件生成一张月表。请先在解压目录的 `Pipline` 根目录运行 D01，或在相同位置的 Notebook 中运行下面的代码。

```python
from templates.prepare import reproduce
panel = reproduce("T1")
print(panel.head())
```

- 输入为 `cases.csv`。月份使用 `YYYY-MM`。病例是当月报告数，气温单位为 °C，降水为月累计 mm，人口单位为人，日期使用 `YYYY-MM-DD`。未用到的字段不用添加。
- 清洗代码在上一级目录的 `prepare.py`。本例输出到 `outputs/D01/T1.csv`，运行时会与 `expected.csv` 逐值比较，本例应有 96 行。
- 复制整份模板到 `my_data/T1` 后只替换输入文件。调用 `reproduce("T1", "my_data/T1", compare=False)`。示例答案对照会关闭，输入质量检查仍然有效。输出会覆盖同名练习结果。
- 删除某月或复制同一个月，观察断月和重复键错误。单城市必须只放同一地区、同一病种的月报。

下一步可在第 02 课将 `SOURCE` 改成 `Path("outputs/D01/T1.csv")`。
