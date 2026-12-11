"""The task contract: one registry, one launching path.

These are cheap structural checks (no simulation). They are the guard the plan
asks for: a task that is registered in `my_scenes` but missing from the registry,
a pinned profile whose env id drifted, a planner that kept its private command
line, or a dataset key mapped to a different planner than the registry says.
"""
import importlib
import json

import pytest


def _registry():
    from utils import task_registry

    return task_registry


def test_every_scene_is_in_the_registry():
    import my_scenes  # noqa: F401
    from mani_skill.utils.registration import REGISTERED_ENVS

    registry = _registry()
    mine = {
        name for name, spec in REGISTERED_ENVS.items()
        if getattr(spec.cls, "__module__", "").startswith("my_scenes.")
    }
    declared = {spec.env_id for spec in registry.TASKS.values()}
    assert mine <= declared, f"registered but unlisted: {sorted(mine - declared)}"
    assert declared <= set(REGISTERED_ENVS), f"listed but unregistered: {sorted(declared - set(REGISTERED_ENVS))}"


def test_pinned_profiles_exist_and_match_their_spec(tmp_path, monkeypatch):
    registry = _registry()
    for key, spec in registry.pinned().items():
        path = spec.profile_path()
        assert path.exists(), f"{key}: missing {path}"
        profile = json.loads(path.read_text())
        assert profile["env_id"] == spec.env_id, f"{key}: profile env id drifted"
        assert profile["planner"]["module"] == spec.planner_module, f"{key}: profile planner drifted"


def test_the_profile_layer_derives_from_the_registry():
    from utils.collection import profile
    from utils.collection.contract import DATASET_TASK_PLANNERS

    registry = _registry()
    assert set(profile.TASKS) == set(registry.pinned())
    for key, spec in registry.dataset_keys().items():
        assert DATASET_TASK_PLANNERS[key] == spec.planner_module, f"dataset key {key} points elsewhere"


def test_aliases_resolve_to_one_spec():
    registry = _registry()
    for key, spec in registry.TASKS.items():
        assert registry.spec(key) is spec
        assert registry.spec(spec.env_id) is spec
        assert registry.spec(spec.planner_module) is spec
        if spec.dataset_key:
            assert registry.spec(spec.dataset_key) is spec


def test_planners_export_their_entry_and_share_the_runner():
    registry = _registry()
    for key, spec in registry.TASKS.items():
        module = importlib.import_module(spec.planner_module)
        entry = spec.entry or ("solve" if callable(getattr(module, "solve", None)) else "planning")
        assert callable(getattr(module, entry, None)), f"{key}: no {entry}() in {spec.planner_module}"
        source = module.__loader__.get_source(module.__name__)
        assert "planners.runner" in source, f"{key}: private command line left in {spec.planner_module}"


def test_common_flags_parse_for_every_task():
    import argparse

    from planners.runner import add_common_args

    registry = _registry()
    for key, spec in registry.TASKS.items():
        parser = argparse.ArgumentParser(prog=key)
        add_common_args(parser, spec)
        args = parser.parse_args([])
        assert args.seed == spec.seed == 0
        assert args.blind is False and args.json is False
        parsed = parser.parse_args(["--seed", "7", "--no-video", "--blind",
                                    "--assisted-grasp", "--log-dir", "/tmp/x"])
        assert parsed.seed == 7 and parsed.blind and parsed.assisted_grasp
        assert parsed.no_video and parsed.video_dir is None


def test_legacy_profiles_have_no_invented_task_config():
    from utils.collection.profile import task_config

    registry = _registry()
    for key in ("takeitback", "veggie"):
        spec = registry.spec(key)
        profile = spec.load_profile()
        assert profile["task"] == {}
        assert task_config(profile) == {}
        profile["task"] = {"horizon": 10}
        with pytest.raises(ValueError):
            task_config(profile)


def test_runner_refuses_a_planner_param_it_cannot_honour():
    from planners.runner import call_planner

    def planning(env, seed, debug=False):
        return True

    with pytest.raises(SystemExit):
        call_planner(planning, None, {"seed": 0, "blind": True}, planner_module="x")


def test_runner_drops_env_level_noise_for_a_legacy_planner():
    from planners.runner import call_planner

    seen = {}

    def planning(env, seed, debug=False):
        seen.update(seed=seed)
        return True

    assert call_planner(planning, None, {"seed": 3, "waypoint_noise_m": 0.005,
                                         "waypoint_noise_seed": 4},
                        planner_module="x") is True
    assert seen == {"seed": 3}


def test_planner_sweep_takes_a_task_instead_of_a_scene_and_planner():
    from utils.test_planner import parse_args

    defaults = parse_args([])
    assert (defaults.scene, defaults.planner) == ("MikasaSameDrawer-v0", "same_drawer_planner")
    assert defaults.task is None

    args = parse_args(["--task", "same_drawer"])
    assert args.scene == "MikasaSameDrawer-v0"
    assert args.planner == "planners.same_drawer_planner"
    assert args.scene_idx == 0 and args.assisted_grasp is True
    assert args.control_mode == "pd_joint_pos"

    overridden = parse_args(["--task", "same_drawer", "-p", "season_dish_planner"])
    assert overridden.planner == "season_dish_planner"


def test_unpinned_env_is_built_in_the_shared_control_mode(monkeypatch):
    import argparse
    import types

    import gymnasium

    from planners import runner
    from utils.task_registry import TaskSpec

    seen = {}

    class FakeEnv:
        unwrapped = types.SimpleNamespace(assisted_grasp=None)

        def close(self):
            pass

    def fake_make(env_id, **kwargs):
        seen.update(kwargs)
        seen["env_id"] = env_id
        return FakeEnv()

    monkeypatch.setattr(gymnasium, "make", fake_make)
    # No profiled task is unpinned any more; build one so the unpinned branch of
    # runner.build_env stays covered instead of rotting behind dead registry entries.
    task = TaskSpec(
        key="unpinned",
        env_id="MikasaUnpinned-v0",
        scene_module="my_scenes.same_drawer",
        scene_class="SameDrawerTask",
        planner_module="planners.same_drawer_planner",
    )
    parser = argparse.ArgumentParser()
    runner.add_common_args(parser, task)
    args = parser.parse_args(["--no-video"])
    runner.build_env(task, args)
    assert seen["env_id"] == "MikasaUnpinned-v0"
    assert seen["control_mode"] == "pd_joint_pos"


def test_the_hub_listing_and_the_registry_name_the_same_datasets():
    from utils.collection.contract import DATASET_ORDER, DATASET_TASK_PLANNERS
    from utils.task_registry import dataset_keys

    assert set(DATASET_ORDER) == set(dataset_keys())
    assert tuple(DATASET_TASK_PLANNERS) == DATASET_ORDER


def test_a_crashing_planner_is_not_mistaken_for_a_miss(monkeypatch):
    from planners import runner
    from utils.task_registry import spec

    def boom(*args, **kwargs):
        raise RuntimeError("no grasp")

    monkeypatch.setattr(runner, "run", boom)
    assert runner.EXIT_ERROR != runner.EXIT_MISSED
    assert runner.main(spec("same_drawer"), lambda env, seed: True, ["--no-video"]) == runner.EXIT_ERROR


def test_legacy_profiles_are_not_language_collectable():
    import pytest

    from utils.collection.profile import profile_instructions
    from utils.task_registry import spec

    with pytest.raises(ValueError, match="declares no INSTRUCTIONS"):
        profile_instructions(spec("takeitback").load_profile())
    assert profile_instructions(spec("same_drawer").load_profile())
