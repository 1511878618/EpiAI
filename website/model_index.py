"""Render the model directory from the same capability table as lesson 09."""

import csv
from html import escape
from pathlib import Path

_FAMILIES = {
    "ts": ("传统统计", "10"),
    "sklearn": ("机器学习", "11"),
    "torch": ("深度学习", "12"),
    "tsfm": ("时间序列基础模型", "13"),
}
_CAPABILITIES = {
    "past_only_ok": "仅历史协变量",
    "known_future": "未来已知协变量",
    "multi_output": "多目标预测",
}

_STYLE = """
<style>
#ep-models {min-width:0;max-width:100%}
#ep-models form {background:var(--faint);border:1px solid var(--rule);padding:16px;
  border-radius:8px;margin:1.25em 0}
#ep-models .em-fields {display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:14px}
#ep-models label {display:block;grid-column:span 2;color:var(--ink);font-size:14px;font-weight:600}

#ep-models :is(input,select,button) {font:inherit;font-weight:400;background:var(--paper);
  color:var(--ink);border:1px solid var(--rule);border-radius:5px;box-sizing:border-box}
#ep-models :is(input,select) {width:100%;margin-top:5px;min-height:40px;padding:6px 8px}
#ep-models :is(input,select,button):focus-visible {outline:2px solid var(--teal);outline-offset:2px}
#ep-models .em-count {display:flex;align-items:center;justify-content:space-between;
  gap:10px;flex-wrap:wrap;margin-top:16px;color:var(--muted);font-size:14px}
#ep-models button {cursor:pointer;padding:5px 13px;color:var(--teal);font-weight:600}
#ep-models button:hover {background:var(--tint);border-color:var(--teal)}
#ep-models .em-list {max-width:100%;overflow:auto}
#ep-models .table-wrap {margin:0}
#ep-models table {table-layout:fixed;width:100%;font-variant-numeric:tabular-nums}
#ep-models :is(th,td) {min-width:0;white-space:normal;overflow-wrap:anywhere;vertical-align:top;
  padding:10px 8px;text-align:center}
#ep-models :is(th,td):first-child {width:29%;text-align:left}
#ep-models :is(th,td):last-child {width:24%;text-align:left}
#ep-models td a {display:block;font-weight:600;color:var(--teal);text-underline-offset:3px}
#ep-models td small {color:var(--muted);font-size:13px}
#ep-models td[data-value="1"] {font-weight:600;color:var(--teal)}
#ep-models td[data-value="0"] {color:var(--muted)}
#ep-models [hidden] {display:none!important}
@media screen and (max-width:680px) {
  #ep-models :is(input,select) {font-size:16px}
  #ep-models form {padding:12px}
  #ep-models .em-fields {grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
  #ep-models .em-fields label {grid-column:span 1}

  #ep-models .table-wrap {border:0}
  #ep-models :is(table,tbody) {display:block}
  #ep-models thead {position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
  #ep-models tbody tr {display:block;border:1px solid var(--rule);border-radius:8px;
    padding:10px 12px;margin-bottom:12px;background:var(--paper)}
  #ep-models tbody tr td {display:flex;justify-content:space-between;gap:14px;width:100%;
    text-align:right;padding:4px 0;border:none}
  #ep-models tbody tr td:first-child {flex-wrap:wrap;gap:3px 8px;align-items:baseline;
    border-bottom:1px solid var(--rule);padding:0 0 6px;margin-bottom:5px}
  #ep-models td[data-label]::before {content:attr(data-label);flex:none;color:var(--muted);
    font-weight:400}
}
@media print {
  #ep-models form {display:none}
  #ep-models .em-list {overflow:visible}
  #ep-models :is(th,td) {padding:3px}
  #ep-models tr {break-inside:avoid}
}
</style>
"""

_SCRIPT = """
<script>
(() => {
  const root = document.getElementById("ep-models");
  const form = root.querySelector("form");
  const rows = Array.from(root.querySelectorAll("tbody tr"));
  const filters = Array.from(form.querySelectorAll("select"));
  const name = form.querySelector("input");
  const count = form.querySelector("output");
  const empty = root.querySelector(".em-empty");
  const results = root.querySelector(".em-list");
  function update() {
    const text = name.value.trim().toLowerCase();
    let visible = 0;
    rows.forEach(row => {
      const matches = filters.every(field =>
        !field.value || row.getAttribute("data-" + field.name) === field.value);
      row.hidden = !(matches && row.dataset.model.toLowerCase().includes(text));
      if (!row.hidden) visible++;
    });
    count.textContent = "符合条件的模型 " + visible + " / " + rows.length;
    empty.hidden = visible !== 0;
    results.hidden = visible === 0;
  }
  form.addEventListener("submit", event => event.preventDefault());
  form.addEventListener("input", update);
  form.addEventListener("change", update);
  form.addEventListener("reset", () => {
    requestAnimationFrame(update);
    name.focus();
  });
  update();
})();
</script>
"""


def _selector(key: str, label: str, options: dict[str, str]) -> str:
    items = "".join(
        f'<option value="{escape(value)}">{escape(title)}</option>'
        for value, title in options.items()
    )
    return (
        f'<label>{label}<select name="{key}"><option value="">不限</option>{items}</select></label>'
    )


def _model_row(row: dict[str, str]) -> str:
    family, lesson = _FAMILIES[row["family"]]
    name = escape(row["model"])
    attrs = " ".join(f'data-{key}="{escape(row[key])}"' for key in ("family", *_CAPABILITIES))
    inputs = escape(row["inputs"])
    attrs += f' data-inputs="{inputs}"'
    values = {"1": "支持", "0": "不支持"}
    cells = "".join(
        f'<td data-label="{title}" data-value="{row[key]}">{values[row[key]]}</td>'
        for key, title in _CAPABILITIES.items()
    )
    return (
        f'<tr data-model="{name}" {attrs}><td>'
        f'<a href="#lesson{lesson}" aria-label="{name}，查看第 {lesson} 课">{name}</a>'
        f"<small>{family} · 第 {lesson} 课</small><small>{inputs}</small></td>{cells}"
        f'<td data-label="依赖">{escape(row["dependency"])}</td></tr>'
    )


def render_catalog(root: Path) -> str:
    """Read the course CSV and return a self-contained, progressively enhanced table."""
    with (root / "examples/model_catalog.csv").open(encoding="utf-8-sig", newline="") as file:
        models = list(csv.DictReader(file))
    if not models or len({row["model"] for row in models}) != len(models):
        raise ValueError("模型能力表不能为空，且注册名必须唯一。")
    families = {key: family for key, (family, _) in _FAMILIES.items()}
    selectors = _selector("family", "模型类别", families)
    selectors += _selector(
        "inputs",
        "输入方式",
        {
            "仅目标历史": "仅目标历史（单变量）",
            "历史窗口": "历史窗口（可多变量）",
            "可选外生变量": "可选外生变量",
            "历史与已知未来": "历史与已知未来",
        },
    )
    for key, label in _CAPABILITIES.items():
        options = {"1": "支持", "0": "不支持"}
        if key == "multi_output":
            options = {"1": "支持多目标", "0": "仅支持单目标"}
        selectors += _selector(key, label, options)
    headings = "".join(f'<th scope="col">{label}</th>' for label in _CAPABILITIES.values())
    rows = "".join(_model_row(row) for row in models)
    return f"""{_STYLE}
<div id="ep-models">
<p>根据预测任务筛选模型。只有历史病例数时，可选择“仅目标历史”查看仅支持单变量输入的模型。加入气温等变量时，请按协变量的可用时间筛选。点击注册名进入对应专题课。
如需用 Python 查询模型能力，请参阅<a href="#lesson09">第 09 课</a>。</p>
<h2>按输入和预测目标筛选</h2>
<p>例如，预测登革热和乙脑时，如果只有过去的气温和降水数据，请将“仅历史协变量”设为“支持”，
将“多目标预测”设为“支持多目标”。还需要使用预测期的日历变量时，再将“未来已知协变量”设为“支持”。</p>
<form aria-label="筛选模型">
<div class="em-fields">
<label>模型注册名<input type="search" name="model" placeholder="例如 rf、arima、moirai" autocomplete="off"></label>
{selectors}
</div>
<div class="em-count"><output aria-live="polite">符合条件的模型 {len(models)} / {len(models)}</output>
<button type="reset">清除筛选</button></div>
</form>
<p class="em-empty" hidden>没有符合全部条件的模型。请检查注册名，或将部分条件改为“不限”。</p>
<p>依赖列列出所需的 Python 包和模型权重。表中列出的是 EpiAI 支持的模型，
当前内核能否运行还取决于依赖版本和权重是否齐全。</p>
<div class="em-list"><table aria-label="模型能力与依赖">
<thead><tr><th scope="col">注册名与课程</th>{headings}<th scope="col">依赖</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<h2>如何理解筛选条件</h2>
<ul>
<li><strong>仅历史协变量</strong>　模型可以利用气温、降水等历史观测，不需要对应的未来值。
如果只使用目标序列本身，例如过去的病例数，将此项保留为“不限”。</li>
<li><strong>未来已知协变量</strong>　可以提供在预测时已知的未来值，例如目标月份的日历信息。
使用带外生变量的 ARIMA 时，须提供与训练时相同的未来列。</li>
<li><strong>多目标预测</strong>　一次输出多个目标的预测。用三个变量预测一个病种仍属于单目标任务。
将多个地区放入同一批次也不会增加目标数。</li>
</ul>
</div>{_SCRIPT}"""
