# 多源数据文件与替换方法

本目录包含 D01 至 D05 使用的合成数据。各表以月末为信息截止日，只有届时已公布的观测才能用于预测。CSV 使用 UTF-8 编码，日期采用 `YYYY-MM-DD`，月份采用 `YYYY-MM`，地区和站点编码按文本保存。

## 选择接入方式

- **已有整理好的病例或气象月报**　先查看 D01 第 5 节，在 `templates/T1/` 至 `templates/T4/` 中选择与现有字段匹配的模板。使用这条路径时，无需替换本目录的文件。
- **需要整合原始观测**　复制教程目录，在副本中设置 `workshop.py` 的 `START`、`END` 和 `SYNTHETIC = False`。起止日期分别为首月第一天和末月最后一天。重启内核，按 D01 统一地区映射，按 D02 至 D04 分别准备月表，再运行 D05 和 D06。

## 在 D02 选择病例文件

每条记录对应同一地区、同一报告期和同一病种的新增报告数。按下表选择一种输入即可。文件放在 `data/raw/`。

| 数据 | 文件 | FREQUENCY | 支持的列名示例 |
|---|---|---|---|
| 合成示例 | `cases.csv` | `"D"` | `area,date,disease,count` |
| 自有日报 | `my_daily.csv` | `"D"` | `地区,报告日,病名,新增数` |
| 自有月报 | `my_monthly.csv` | `"MS"` | `地区编码,月份,病名,月新增数` |

自有文件也可以沿用 `area,date,disease,count`，其中 `date` 按频率填写日期或月份。其他列名在 D02 首个单元的 `columns` 中映射。用 `DISEASE` 指定病种。若缺少病名列，确认全表只含目标病种后，将 `SINGLE_DISEASE` 设为 `True`。月报路径直接校验月份，无需提供日报。

## 原始示例文件

| 文件 | 每行代表什么 | 需要核对的字段 |
|---|---|---|
| region_mapping.csv | 一个地区 | `region_id` 唯一，`name_zh`、`name_en`、`short_name` 为别名，禁止同一别名匹配多个地区 |
| cases.csv | 地区、日期、病种 | `area,date,disease,count`，当日新增报告数，零例显式记录 |
| stations.csv | 一个气象站 | `station_id,area`，示例假设研究期间归属固定 |
| weather.csv | 站点、日期 | `station_id,date,tmean_c,tmax_c,rain_mm`，温度为 °C，降水为当日累计 mm。上海一站故意缺 2016 年 2 月 29 日 |
| air.nc | 月份和一个格点 | NetCDF3，PM₂.₅ 单位 µg/m³。按 D03 检查变量、时间与坐标。已有 NetCDF4 文件时需按实际格式调整读取步骤 |
| grid_weights.csv | 地区和格点 | `region_id,lat,lon,weight`，各地权重和为 1。练习权重仅作示意，换数据时按自己的边界和网格重新确定 |
| geography.csv | 地区 | `region_id,area_km2`，面积单位为平方公里 |
| population.csv | 地区与统计年度 | `area,year,published_on,population`，人数与实际发布日 |
| economy.xlsx 和 economy.csv | 同一年度经济表的两种格式 | 工作表“年度经济”，对应 `region_id,year,published_on,gdp_100m`，GDP 单位为亿元。D04 使用 CSV |
| migration.csv | 有方向的两地流动和月份 | `origin_id,destination_id,month,people`，当月人数。本例只计研究区内部不同地区之间的流动 |

人口与经济数据包含研究期开始前已发布的历史资料。若首月尚无可用记录，补充早期历史或重新确定共同起点。缺少一个来源时请勿沿用该来源的模拟数据。

D05 在 `data/processed/` 同时写出建模面板 `model_ready.csv` 和来源记录 `model_ready.json`。D06 会核对数据类型和文件指纹。更换原表后，重新运行对应的整理课程和 D05，确保两份文件匹配。

完成后保留 `data/processed/` 中的核查表，模型输入见 `data/standard/my_dataset/dataset_card.json`。更换数据时还应记录病种、报告口径、来源和授权、区划版本、发布时间、更新频率及处理方法。
