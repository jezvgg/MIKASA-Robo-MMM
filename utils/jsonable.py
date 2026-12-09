"""Two conversions the offline tools kept re-implementing.

`jsonable` makes simulator and config values safe for `json.dumps`: tensors,
numpy scalars/arrays, dataclass-ish dicts, `Path`. `scalar_bool` reads the one
boolean out of whatever shape an env's `info["success"]` or a policy's verdict
arrives in (tensor, numpy array, list, python bool).

Both are now shared by the replay/validation tools and the policy clients, which
had drifted: `scalar_bool` used to raise on a two-element array in one copy and
silently take the first element in another.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def jsonable(value: Any):
    """Convert common simulator/config values to JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().tolist()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, Path):
        return str(value)
    return value


def to_numpy(value) -> np.ndarray:
    """Whatever a torch/numpy/python scalar is, as a numpy array (no copy rule)."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu"):
        value = value.cpu().numpy()
    return np.asarray(value)


def scalar_bool(value) -> bool:
    """The first element of ``value`` as a bool (env flags are batched size-1)."""
    return bool(to_numpy(value).reshape(-1)[0])


def info_flag(info: dict, key: str, idx: int = 0) -> bool:
    """`info[key][idx]` as a bool — what every planner's `_b` re-implemented."""
    return bool(to_numpy(info[key]).reshape(-1)[idx])


def info_float(info: dict, key: str, idx: int = 0) -> float:
    """`info[key][idx]` as a float — what every planner's `_f` re-implemented."""
    return float(to_numpy(info[key]).reshape(-1)[idx])
