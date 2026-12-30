"""
Type aliases shared across the package.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

DimType = int | Sequence[int] | tuple[int, ...]
InputFeatureMode = Literal["all", "exclude_targets", "explicit"]
SplitMode = Literal["cutoff", "indices"]
SplitBy = Literal["time", "city"]


__all__ = ["DimType", "SplitMode", "InputFeatureMode", "SplitBy"]
