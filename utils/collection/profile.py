"""Pinned task configuration and simulator provenance."""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib
import importlib.metadata
import json
import os
import textwrap
from pathlib import Path

from .contract import ACTION_NAMES, CAMERAS, read_json

REPO = Path(__file__).resolve().parents[2]
PROFILE = Path(__file__).with_name("cabinet_search5_profile.json")
# The executable profile set is derived from the one task registry
# (utils/task_registry.py): a task is here exactly when it has a profile file.
# This is not the six-dataset inventory — the folder-to-planner dataset scope
# lives in contract.DATASET_TASK_PLANNERS. The cabinet search is the
# five-compartment task only: profile 16 and its dataset are superseded
# (owner, 2026-10-25 and 2026-10-30).
from utils.task_registry import profile_tasks as _profile_tasks

TASKS = _profile_tasks()


def profile_name(name):
    for key, (env_id, _, _) in TASKS.items():
        if name in (key, env_id):
            return key
    raise ValueError(f"Unknown collection profile: {name}")


def json_value(value):
    return json.loads(json.dumps(value, default=lambda v: sorted(v) if isinstance(v, (set, frozenset)) else v.tolist()))


def class_methods_sha(path):
    source = Path(path).read_text()
    lines = [line.rstrip() for line in source.splitlines()]
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DSFetch")
    methods = []
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            methods.append(textwrap.dedent("\n".join(lines[start:node.end_lineno])))
    return hashlib.sha256("\n".join(methods).encode()).hexdigest()


def release(version: str) -> str:
    """A version without its PEP 440 local label: ``2.14.0+cu126`` -> ``2.14.0``.

    The local label names the build of one release (here torch's CUDA 12.6 wheel from
    the PyTorch index, where PyPI's wheel of the same release says plain ``2.14.0``);
    the pinned release is what the profile fixes. The installed string is recorded as
    is in `runtime_signature` ("installed_packages"). Owner's decision 2026-10-17, for
    collecting on the lab's H100 server whose simulator venv has the cu126 build.

    Example:
        >>> release("2.14.0+cu126"), release("3.0.0b22")
        ('2.14.0', '3.0.0b22')
    """
    return str(version).split("+", 1)[0]


def load_profile(name="cabinet_search5"):
    profile = read_json(PROFILE.with_name(profile_name(name) + "_profile.json"))
    overrides = {k: v for k, v in os.environ.items() if k.startswith("MIKASA_")}
    if overrides:
        raise ValueError(f"Pinned collection forbids implicit MIKASA overrides: {sorted(overrides)}")
    for name, expected in profile["runtime_packages"].items():
        actual = importlib.metadata.version(name)
        if release(actual) != expected:
            raise ValueError(f"Runtime requires {name}=={expected}, found {actual}")
    reference = read_json(REPO / "robots/fetch/reference.json")
    if reference["commit"] != profile["robot_reference"]["commit"]:
        raise ValueError("Robot provenance does not match collection profile")
    for relative, expected in reference["assets_sha256"].items():
        path = REPO / "robots/fetch" / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Reference robot asset changed: {relative}")
    source = REPO / "robots/fetch/ds_fetch.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != reference["source_file_sha256"]:
        raise ValueError("DSFetch source differs from the pinned master reference")
    if class_methods_sha(REPO / "robots/fetch/ds_fetch.py") != reference["methods_source_sha256"]:
        raise ValueError("DSFetch methods differ from the original reference")
    return profile


def task_config(profile):
    import my_scenes  # noqa: F401
    _, module, cls = TASKS[profile_name(profile["env_id"])]
    task_cls = getattr(importlib.import_module(module), cls)
    if not hasattr(task_cls, "cfg"):
        # An inherited (legacy) task has no pinned config dataclass. Its profile
        # pins the env for reproducible single episodes; dataset collection and
        # provenance stay refused rather than guessing a config.
        if profile.get("task"):
            raise ValueError(f"{cls} has no cfg; the profile's task block cannot be pinned")
        return {}
    cfg = task_cls.cfg
    cfg.validate()
    for key, expected in profile["task"].items():
        actual = len(cfg.compartments) if key == "num_compartments" else getattr(cfg, key)
        if json_value(actual) != expected:
            raise ValueError(f"Task parameter {key}: {actual!r} != {expected!r}")
    return json_value(dataclasses.asdict(cfg))


def runtime_signature(profile=None):
    profile = load_profile() if profile is None else profile
    files = {}
    for folder in ("my_scenes", "planners", "robots/fetch", "utils"):
        for path in sorted((REPO / folder).rglob("*")):
            if path.name.startswith("test_") or path.suffix not in {".py", ".urdf", ".srdf", ".json", ".png", ".obj"}:
                continue
            if "collection" in path.parts and path.name not in {
                "__init__.py", "pipeline.py", "contract.py", "client.py", "profile.py", "campaign.py", "drawer_balance.py",
                "cabinet_search5_profile.json", "season_dish_profile.json", "same_drawer_profile.json", "depth_recall_profile.json",
            }:
                continue
            files[str(path.relative_to(REPO))] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Pin installed engine contents as well as its version: an editable old fork
    # carrying the same distribution version is not the same simulator.
    import mani_skill
    engine = Path(mani_skill.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(engine.rglob("*.py")):
        digest.update(str(path.relative_to(engine)).encode())
        digest.update(path.read_bytes())
    return {
        "code_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "source_files": files,
        "engine_sha256": digest.hexdigest(),
        "packages": profile["runtime_packages"],
        "installed_packages": {name: importlib.metadata.version(name) for name in profile["runtime_packages"]},
        "task_config": task_config(profile),
        "profile": profile,
    }


def verify_env(env, profile):
    from robots.fetch.ds_fetch import DSFetch
    from mani_skill.agents.registration import REGISTERED_AGENTS

    base = env.unwrapped
    if type(base.agent) is not DSFetch or REGISTERED_AGENTS["ds_fetch"].agent_cls is not DSFetch:
        raise ValueError("Another implementation occupies the ds_fetch registration")
    if base.control_mode != "pd_joint_pos" or env.action_space.shape != (13,):
        raise ValueError("Expected reference 13D pd_joint_pos controller")
    if abs(float(base.control_timestep) - 0.05) > 1e-9:
        raise ValueError("Simulation control must run at 20 Hz")
    joints = [j.name for j in base.agent.robot.get_active_joints()]
    if len(joints) != 15 or joints[:3] != ["root_x_axis_joint", "root_y_axis_joint", "root_z_rotation_joint"]:
        raise ValueError("Proprio/debug split no longer matches joint order")
    controllers = base.agent.controller.controllers
    ordered = list(controllers["arm"].config.joint_names) + ["gripper"]
    ordered += list(controllers["body"].config.joint_names)
    ordered += ["base_forward_velocity", "base_yaw_velocity"]
    if ordered != ACTION_NAMES:
        raise ValueError("Action channel order changed")
    sensors = {cfg.uid: cfg for cfg in base.agent._sensor_configs}
    if set(sensors) != set(CAMERAS) or base._default_sensor_configs:
        raise ValueError("The policy must use exactly the three reference cameras")
    for name, expected in profile["cameras"].items():
        actual = sensors[name]
        for key, value in expected.items():
            if abs(float(getattr(actual, key)) - value) > 1e-6:
                raise ValueError(f"Camera {name} {key} differs from the reference")
    return joints



def profile_instructions(profile):
    """The texts the profile's env can give.

    Its ``instruction_version`` of the task's ``INSTRUCTION_VERSIONS`` when it names
    one (the text a dataset was recorded with), else the task's current INSTRUCTIONS;
    plus any nudge phrasings.
    """
    _, module, _ = TASKS[profile_name(profile["env_id"])]
    task = importlib.import_module(module)
    version = profile["env_kwargs"].get("instruction_version")
    if not hasattr(task, "INSTRUCTIONS"):
        # The three MyRoboCasa scenes never declared language; their datasets carry no
        # prompt. Refuse here rather than handing an empty prompt to a policy.
        raise ValueError(
            f"{profile['env_id']} declares no INSTRUCTIONS: its episodes carry no "
            "language instruction, so the profile cannot be used for language collection"
        )
    texts = task.INSTRUCTIONS if version is None else task.INSTRUCTION_VERSIONS[version]
    return set(texts) | set(getattr(task, "INSTRUCTIONS_NUDGE", ()))


def validate_instructions(profile, tokenizer):
    """Check full language strings with the supplied PaliGemma tokenizer."""
    if tokenizer is None:
        if profile["env_id"] in {"MikasaSeasonDish-v0", "MikasaSameDrawer-v0", "MikasaDepthRecall-v1"}:
            raise ValueError("Collection requires --tokenizer (PaliGemma SentencePiece)")
        return None  # Existing CabinetSearch runs remain resumable.
    import sentencepiece as spm
    texts = profile_instructions(profile)
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    counts = {text: len(sp.encode(text.strip() + "\n", add_bos=True)) for text in sorted(texts)}
    if max(counts.values()) > profile["data"]["max_instruction_tokens"]:
        raise ValueError(f"Instruction exceeds the PaliGemma budget: {counts}")
    return {"tokenizer_sha256": hashlib.sha256(Path(tokenizer).read_bytes()).hexdigest(),
            "sentencepiece_version": spm.__version__,
            "encoding": "stripped instruction + newline, BOS included, no EOS",
            "instruction_tokens": counts}


def profile_env_kwargs(profile, **extra):
    """The profile's env kwargs, with ``assisted_grasp`` explicit.

    The task envs weld by default since 2026-10-18; a profile written before that
    (no ``assisted_grasp`` key) was collected with the friction grasp and keeps it.
    """
    kwargs = {"assisted_grasp": False}
    kwargs.update(profile["env_kwargs"])
    kwargs.update(extra)
    return kwargs


def experiment_env(profile, *, obs_mode="state", **extra):
    """An env from a profile for a single run, without the pinned-runtime checks.

    `make_env` goes through `load_profile`, which refuses any implicit `MIKASA_*`
    override; a single-episode experiment is exactly where those are set on purpose
    (`--ik-backend`, `--ik-chain`). The planner's motion parameters are set here too:
    the tasks read them at reset (`season_dish.compact_initial_and_travel`), so an env
    without them is not the profile's env.
    """
    import gymnasium as gym
    import my_scenes  # noqa: F401

    env = gym.make(profile["env_id"], **profile_env_kwargs(profile, obs_mode=obs_mode, **extra))
    env.unwrapped.motion_parameters = dict(profile["planner"].get("motion_parameters", {}))
    return env


def make_env(run, *, rgb=False, render_backend=None):
    import gymnasium as gym
    import my_scenes  # noqa: F401

    profile = run["signature"]["profile"]
    kwargs = profile_env_kwargs(profile, obs_mode="rgb" if rgb else "state")
    if render_backend is not None and render_backend != kwargs["render_backend"]:
        raise ValueError("Rendering backend differs from the pinned profile")
    env = gym.make(profile["env_id"], **kwargs)
    try:
        verify_env(env, profile)
        parameters = dict(profile["planner"].get("motion_parameters", {}))
        if run.get("motion_parameters"):
            if run.get("purpose") != "development":
                raise ValueError("Motion experiments require development purpose")
            parameters.update(run["motion_parameters"])
        env.unwrapped.motion_parameters = parameters
    except Exception:
        env.close()
        raise
    return env
