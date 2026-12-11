"""Bridge pinned OpenPI's LeRobot v2 import path to the installed v3 package.

OpenPI imports ``lerobot.common.datasets.lerobot_dataset`` (the pre-0.4 layout),
while the pinned LeRobot reads v3.0 datasets and ships that module as
``lerobot.datasets.lerobot_dataset``. Both the training entry point
(``utils/openpi_train.py``) and the runtime entry point
(``utils/policies/pi05_runtime.py``) need the same alias, so it lives here.

The benchmark HF repo holds six independent LeRobot datasets, one per task folder
(see the dataset card), so a dataset argument may also be a local directory: it is
passed to LeRobot as ``root``.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path


def local_root(repo_id: str) -> Path | None:
    """`repo_id` as a local dataset root when it names a directory, else None."""
    candidate = Path(repo_id).expanduser()
    return candidate if candidate.is_dir() else None


def _v3_module() -> types.ModuleType:
    module = importlib.import_module("lerobot.datasets.lerobot_dataset")
    version = getattr(module, "CODEBASE_VERSION", None)
    if version != "v3.0":
        raise RuntimeError(f"OpenPI adapter requires LeRobot v3.0, got {version}")
    return module


def alias_lerobot() -> None:
    """Expose the installed LeRobot v3 module under OpenPI's v2 import path."""
    real = _v3_module()
    alias = types.ModuleType("lerobot.common.datasets.lerobot_dataset")
    for attribute in dir(real):
        if not attribute.startswith("_"):
            setattr(alias, attribute, getattr(real, attribute))
    lerobot = importlib.import_module("lerobot")
    common = sys.modules.setdefault("lerobot.common", types.ModuleType("lerobot.common"))
    datasets = sys.modules.setdefault(
        "lerobot.common.datasets", types.ModuleType("lerobot.common.datasets")
    )
    for package in (common, datasets):
        package.__path__ = []
    sys.modules[alias.__name__] = alias
    setattr(lerobot, "common", common)
    setattr(common, "datasets", datasets)
    setattr(datasets, "lerobot_dataset", alias)


def install_lerobot_v3_compat() -> None:
    """Alias LeRobot v3 plus the `tasks` dict that OpenPI's data loader expects."""
    alias_lerobot()
    real = _v3_module()

    class MetadataCompat:
        def __init__(self, repo_id: str, *args, **kwargs):
            root = local_root(repo_id)
            if root is not None:
                kwargs.setdefault("root", root)
            metadata = real.LeRobotDatasetMetadata(repo_id, *args, **kwargs)
            if metadata.tasks is None:
                raise ValueError(f"LeRobot dataset {repo_id!r} has no task metadata")
            self.tasks = {
                int(row["task_index"]): str(task)
                for task, row in metadata.tasks.iterrows()
            }
            self.fps = int(metadata.fps)

    class DatasetCompat:
        def __new__(cls, repo_id: str, *args, **kwargs):
            root = local_root(repo_id)
            if root is not None:
                kwargs.setdefault("root", root)
            return real.LeRobotDataset(repo_id, *args, **kwargs)

    module = sys.modules["lerobot.common.datasets.lerobot_dataset"]
    module.LeRobotDatasetMetadata = MetadataCompat
    module.LeRobotDataset = DatasetCompat
