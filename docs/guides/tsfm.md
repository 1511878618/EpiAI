# TSFM: inference-only foundation models

The fourth paradigm is `tsfm`. No fit, fine-tuning or TrainResult is required.
EpiAITrainer.fit/fit_full explicitly reject it. Existing ForecastTask/ModelVault
training and CDC frozen deployment workflows are unchanged; use predict directly.

## Registered models

| Name | Checkpoint | Joint targets | Past / known-future covariates |
|---|---|---|---|
| timesfm_200m | google/timesfm-1.0-200m-pytorch | No | No / No |
| moirai_14m | Salesforce/moirai-1.0-R-small | Yes | Yes / Yes |
| moirai_91m | Salesforce/moirai-1.0-R-base | Yes | Yes / Yes |
| moirai_314m | Salesforce/moirai-1.0-R-large | Yes | Yes / Yes |
| chronos_21m | amazon/chronos-t5-mini | No | No / No |
| chronos_48m | amazon/chronos-t5-small | No | No / No |
| chronos_205m | amazon/chronos-t5-base | No | No / No |
| timemoe_50m | Maple728/TimeMoE-50M | No | No / No |
| timemoe_200m | Maple728/TimeMoE-200M | No | No / No |

Parameter names follow the 2026 BMC Public Health benchmark, not an independent
recount. Chronos 21M is mini, not tiny. Moirai 1.0 is an explicit choice: the
paper did not pin revisions. This API alone does not reproduce paper evaluation.
Moirai 1.0 weights are CC-BY-NC-4.0; check actual weight licenses before use.
Code licenses do not override weight licenses.

## Install

Registration requires no inference libraries. Download: `pip install 'EpiAI[tsfm]'`.
Family extras: tsfm-chronos, tsfm-moirai, tsfm-timesfm, tsfm-timemoe.
Use separate environments where required; do not blindly install all extras.
TimesFM needs Python 3.10/3.11 and legacy timesfm[torch]==1.3.0, not the 2.5/3.0
API. On Python >=3.12 its extra omits the incompatible backend. TimeMoE needs
transformers==4.40.1. uni2ts also has Python/numpy/torch/lightning constraints.
Missing dependencies produce explicit errors, not fallback predictions.

## Global paths and downloads

### 按模型配置环境

以下命令在仓库根目录运行。建议每个模型家族使用独立环境；不要把四种
extra 合并安装。`pip install -e` 安装当前源码，而不是 PyPI 上可能尚未更新的版本。

| 模型家族 | 推荐环境 | 安装命令 | 关键约束 |
|---|---|---|---|
| Chronos | Python 3.11 | `python -m pip install -e '.[tsfm-chronos]' 'chronos-forecasting==1.5.3' 'transformers==4.49.0'` | 此处适配原版 Chronos T5，不是 Chronos-2 |
| Moirai | Python 3.11 | `python -m pip install -e '.[tsfm-moirai]' 'uni2ts==1.2.0'` | 让安装器解析 uni2ts 对 numpy、torch、lightning 的约束 |
| TimesFM | Python 3.11 | `python -m pip install -e '.[tsfm-timesfm]'` | `timesfm[torch]==1.3.0`；不要换成新版 API |
| TimeMoE | Python 3.11 | `python -m pip install -e '.[tsfm-timemoe]'` | `transformers==4.40.1`；执行权重目录代码需明确授权 |

这些是独立环境的配置命令，未在全新环境中逐一重装验证。已有真实推理验证
使用了下列本地隔离依赖目录；它们不是可直接迁移的完整虚拟环境。

| 模型家族 | 本机解释器 | 在 PYTHONPATH 前置的依赖目录（相对仓库根目录） |
|---|---|---|
| Chronos | `$HOME/miniforge3/envs/GEO/bin/python` | `.venv-tsfm-chronos/lib/python3.12/site-packages` |
| TimesFM、Moirai | `$HOME/miniforge3/envs/tabbench/bin/python` | `.tsfm-deps311` |
| TimeMoE | `$HOME/miniforge3/envs/GEO/bin/python` | `.tsfm-timemoe-deps` |

本机复用示例（替换家族时，按上表同时替换解释器与依赖目录）：

```bash
PYTHONPATH="$PWD/.venv-tsfm-chronos/lib/python3.12/site-packages:$PWD/src" \
  $HOME/miniforge3/envs/GEO/bin/python scripts/smoke_tsfm.py \
  chronos_21m --output /tmp/epiai-chronos-smoke.json
```

### 配置权重目录与模型参数

| 参数 | 默认值 | 配置说明 |
|---|---|---|
| `weights_dir` | `config.WEIGHTS_DIR` | 最终权重根目录；也可用 `EPIAI_WEIGHTS_DIR` 在导入前配置 |
| `cache_dir` | `config.DOWNLOAD_DIR` | 下载缓存根目录；也可用 `EPIAI_DOWNLOAD_DIR` 在导入前配置 |
| `model_path` | `None` | 指定单个模型的完整权重目录，不是九套模型的总目录；不会下载覆盖 |
| `local_files_only` | `False` | 只使用本地文件；自动定位模式要求已有完整性标记 |
| `revision` | `'main'` | 下载版本；固定 commit SHA 可避免上游更新影响复现 |
| `device` | `'cpu'` | CPU 或兼容的设备，如 `'cuda'`；GPU 配置未在此次验证中测试 |
| `context_length` | `None` | 使用最近多少个时间点；`None` 使用全部输入历史 |
| `batch_size` | `16` | 独立序列的推理批量大小 |
| `num_samples` | `100` | Chronos／Moirai 采样数；TimesFM／TimeMoE 不使用此参数 |
| `patch_size` | `32` | Moirai patch 大小 |
| `frequency` | `1` | TimesFM 的原生类别 `0/1/2`，不是 pandas 时间频率 |
| `trust_remote_code` | `False` | TimeMoE 必须显式设为 `True`；使用前检查并固定权重代码 |
| `clip_negative` | `False` | 是否将预测负值截为零；按目标变量含义决定 |

本机九套权重已位于 `~/.cache/epiai/weights`。无需重新下载：

```python
import numpy as np
from EpiAI.models import get

model = get('chronos_21m')(
    local_files_only=True, device='cpu', context_length=24,
    batch_size=1, num_samples=3,
)
pred = model.predict(np.arange(1, 25, dtype=float), horizon=3)
assert pred.shape == (1, 3, 1)
```

更换为任一已注册名称即可选择同家族的不同权重大小。TimeMoE 另加
`trust_remote_code=True`；Moirai 可另传历史／未来已知协变量，形状见下文。
不要调用 `fit`；当前接口不通过 ForecastTask 或 ModelVault 加载这些模型。

```python
from pathlib import Path
from EpiAI import config
config.WEIGHTS_DIR = Path('/data/epiai/weights')
config.DOWNLOAD_DIR = Path('/data/epiai/downloads')
```

Set before constructing models. Defaults: ~/.cache/epiai/weights and
~/.cache/epiai/downloads. Environment alternatives (before import):
EPIAI_WEIGHTS_DIR / EPIAI_DOWNLOAD_DIR. Per-model weights_dir / cache_dir override
globals. DOWNLOAD_DIR is Hugging Face staging/cache. WEIGHTS_DIR holds directly
loadable checkpoints, separated by model and revision hash. Default revision
main can change upstream; pass a commit SHA for reproducibility. HF resumes
partial downloads; a directory existing is not proof of a complete checkpoint.
EpiAI checks the repository manifest (resolved commit and every file size),
then writes .epiai-checkpoint.json for offline verification. New downloads go
through DOWNLOAD_DIR and are copied into WEIGHTS_DIR; budget disk for both.

```python
from EpiAI.models.tsfm import download_models
paths = download_models()  # all nine; no loading or remote-code execution
# download_models(['chronos_21m'], revision='<commit SHA>')
```

Helper: `python -u scripts/download_tsfm.py`. It retries each model three times,
continues after errors, writes DOWNLOAD_DIR/tsfm_download_status.json, and exits
nonzero if any failed. Successful download is not successful inference.
Explicit model_path loads an existing complete checkpoint without downloading
over it. Use local_files_only=True for offline operation.

## Prediction

```python
import numpy as np
from EpiAI.models import get, list_models
list_models('tsfm')  # automatic registration, no downloads
model = get('chronos_21m')(device='cpu', context_length=52, num_samples=20)
pred = model.predict(np.arange(1, 81, dtype=float), horizon=6)
# shape (1, 6, 1), original units
```

Inputs: (T,), (T,D), (B,T,D). A 2D input means ONE multivariate series, not a
batch; independent univariate batches use (B,T,1). Output always (B,H,D).
Finite, nonempty inputs required; impute beforehand. Unsupported factors raise
ValueError. Optional clip_negative=True; default False.

Chronos/Moirai use sample medians, TimesFM native default median, TimeMoE
deterministic generation with official per-context mean/std normalization and
inverse transform. Constant contexts use a small std floor. No future test data
is used to fit a scaler or a covariate regressor.

Reuse a model instance across regions/diseases to retain weights. Contexts are
supplied per call, not accumulated. There is no process-global GPU cache.
TimesFM rebuilds when patch-aligned context/horizon changes. Its context limit
is 512; TimeMoE context+horizon limit is 4096. TimesFM frequency=0/1/2 is the
native high/medium/low category (default 1, weekly/monthly), not pandas freq.

TimeMoE requires explicit trust_remote_code=True. Review and pin checkpoint
code before use. Downloading alone does not execute checkpoint code.

## Capability-driven experiments

```python
list_models('tsfm', target_dim=1)  # all nine
list_models('tsfm', target_dim='n')  # Moirai only
list_models('tsfm', exogenous=True)  # Moirai only
model = get('moirai_14m')(context_length=52)
pred = model.predict(np.ones((80, 2)), horizon=6,
                     past_covariates=np.ones((80, 3)),
                     future_covariates=np.ones((86, 1)))
```

Past covariates match ORIGINAL history length. Known-future covariates include
BOTH historical values and H future rows, not H alone. Batch dimensions agree.
Truncation aligns all channels. Do not provide future targets or unknown future
weather. patch_size=32 follows the author's Moirai script, not training/tuning.

Distinguish target_dim_supported, past_covariates_supported,
future_covariates_supported and independent batching. All nine can enter
single-factor experiments; only Moirai currently supports joint multi-target
or covariate experiments. Record unsupported combinations as skipped with
capability reasons. No fitted XReg/regressor workaround is included.
