"""Global paths for pretrained TSFM weights and Hugging Face download cache.

Set EPIAI_WEIGHTS_DIR / EPIAI_DOWNLOAD_DIR before importing EpiAI, or assign
these module variables before constructing models. No directories are created
at import time. DOWNLOAD_DIR is the staging/cache root; WEIGHTS_DIR contains
one complete, directly loadable directory per registered model.
"""

import os
from pathlib import Path

WEIGHTS_DIR = Path(os.environ.get("EPIAI_WEIGHTS_DIR", "~/.cache/epiai/weights")).expanduser()
DOWNLOAD_DIR = Path(os.environ.get("EPIAI_DOWNLOAD_DIR", "~/.cache/epiai/downloads")).expanduser()
