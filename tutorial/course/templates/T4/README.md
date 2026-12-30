# T4　多地区 · 病例、气象与年度人口

这里的 CSV 均为合成练习数据。每份模板都是从独立文件生成一张月表。请先在解压目录的 `Pipline` 根目录运行 D01，或在相同位置的 Notebook 中运行下面的代码。

```python
from templates.prepare import reproduce
panel = reproduce("T4")
print(panel.head())
```

- 输入为 `cases.csv`, `population.csv`, `weather.csv`。月份使用 `YYYY-MM`。病例是当月报告数，气温单位为 °C，降水为月累计 mm，人口单位为人，日期使用 `YYYY-MM-DD`。未用到的字段不用添加。
- 清洗代码在上一级目录的 `prepare.py`。本例输出到 `outputs/D01/T4.csv`，运行时会与 `expected.csv` 逐值比较，本例应有 288 行。
- 复制整份模板到 `my_data/T4` 后只替换输入文件。调用 `reproduce("T4", "my_data/T4", compare=False)`。示例答案对照会关闭，输入质量检查仍然有效。输出会覆盖同名练习结果。
- 将某地最早的一次公布日期改到研究开始之后，观察可用历史不足的提示。人口按月末向前取最近一次发布，不能按统计年度回填。

下一步在 D06 将 `SOURCE` 改成 `"T4"`，读取这张清洗后的月表并完成多地区训练。
