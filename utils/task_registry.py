"""One registry for every benchmark task: its scene, its planner, its launch contract.

Before this module each entry point carried its own map of the benchmark. The
profile layer had `utils/collection/profile.py:TASKS` (four tasks), the dataset
contract had `utils/collection/contract.py:DATASET_TASK_PLANNERS` (six keys),
`utils/test_planner.py` had a `--scene`/`--planner` pair with an unrelated
default, and five planners had a private ``__main__`` that built its own env with
its own flags and defaults. A task could therefore be reachable from one entry
point and invisible from another, and the planner command line and the collection
ran *different* environments for the same seed.

This module is the single source of truth. Everything else derives from it:

* ``utils/collection/profile.py`` keeps its ``TASKS`` tuple view (compat);
* ``planners/runner.py`` builds the env and the CLI for every planner;
* ``scripts/collection_episode.py`` and ``utils/test_planner.py`` resolve a task
  by the same key.

A task is pinned when it has a profile under ``utils/collection/``. The profile
fixes env kwargs, motion parameters and the waypoint/execution noise, so a
pinned task's planner command line and its collection run the same env. An
unpinned task has no pinned runtime; its spec's defaults are what the planner's
own command line has always used, and ``--help``/README say so.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

#: The simulation clock every task runs on: the recorded action contract is 10 Hz
#: targets held for two 20 Hz control steps (``utils/collection/contract.py``).
DEFAULT_SIM_CONFIG = {"control_freq": 20, "sim_freq": 100}


@dataclass(frozen=True)
class TaskSpec:
    """What every entry point needs to know about one benchmark task."""

    key: str
    env_id: str
    scene_module: str
    scene_class: str
    planner_module: str
    control_mode: str = "pd_joint_pos"
    #: Profile stem under utils/collection/, or None when the task is unpinned.
    profile: str | None = None
    #: Key in utils/collection/contract.py:DATASET_TASK_PLANNERS, when one exists.
    dataset_key: str | None = None
    #: None means "leave each env's own default" (MyRoboCasa-v1 draws a kitchen).
    scene_idx: int | None = 0
    sim_config: Mapping[str, Any] = field(default_factory=lambda: dict(DEFAULT_SIM_CONFIG))
    sim_backend: str = "cpu"
    render_backend: str = "sapien_cuda"
    obs_mode: str = "state"
    instruction_version: int | None = None
    #: None means "leave the env's default"; True/False is an explicit default.
    assisted_grasp: bool | None = None
    #: The planner entry point when the module exports both; None inspects.
    entry: str | None = None
    #: The one seed default every planner command line shares.
    seed: int = 0
    notes: str = ""

    @property
    def pinned(self) -> bool:
        return self.profile is not None

    def profile_path(self):
        from pathlib import Path

        if not self.pinned:
            return None
        return Path(__file__).with_name("collection") / f"{self.profile}_profile.json"

    def load_profile(self) -> dict | None:
        """The profile JSON, raw: a planner run is allowed MIKASA_* overrides."""
        path = self.profile_path()
        if path is None:
            return None
        import json

        return json.loads(path.read_text())

    def load_planner(self):
        return importlib.import_module(self.planner_module)

    def accepts_scene_idx(self) -> bool:
        from mani_skill.utils.registration import REGISTERED_ENVS

        spec = REGISTERED_ENVS.get(self.env_id)
        if spec is None:
            return False
        import inspect

        return "scene_idx" in inspect.signature(spec.cls.__init__).parameters

    def max_steps(self) -> int | None:
        from mani_skill.utils.registration import REGISTERED_ENVS

        spec = REGISTERED_ENVS.get(self.env_id)
        return None if spec is None else spec.max_episode_steps

    def contract_actions(self) -> bool:
        """True when the task's env is the 13D ds_fetch pd_joint_pos controller."""
        return self.control_mode == "pd_joint_pos"


TASKS: dict[str, TaskSpec] = {
    "same_drawer": TaskSpec(
        key="same_drawer",
        env_id="MikasaSameDrawer-v0",
        scene_module="my_scenes.same_drawer",
        scene_class="SameDrawerTask",
        planner_module="planners.same_drawer_planner",
        entry="solve",
        profile="same_drawer",
        dataset_key="samedrawer",
        assisted_grasp=True,
    ),
    "cabinet_search5": TaskSpec(
        key="cabinet_search5",
        env_id="MikasaCabinetSearch5-v0",
        scene_module="my_scenes.cabinet_search",
        scene_class="CabinetSearch5Task",
        planner_module="planners.cabinet_search_planner",
        entry="solve",
        profile="cabinet_search5",
        dataset_key="cabinetsearch",
        assisted_grasp=True,
    ),
    "season_dish": TaskSpec(
        key="season_dish",
        env_id="MikasaSeasonDish-v0",
        scene_module="my_scenes.season_dish",
        scene_class="SeasonDishTask",
        planner_module="planners.season_dish_planner",
        entry="solve",
        profile="season_dish",
        dataset_key="seasondish",
        assisted_grasp=True,
        instruction_version=3,
    ),
    "depth_recall": TaskSpec(
        key="depth_recall",
        env_id="MikasaDepthRecall-v1",
        scene_module="my_scenes.depth_recall_v1",
        scene_class="DepthRecallV1Task",
        planner_module="planners.depth_recall_v1_planner",
        entry="solve",
        profile="depth_recall",
        dataset_key="depthrecall",
        assisted_grasp=True,
        instruction_version=1,
    ),
    "takeitback": TaskSpec(
        key="takeitback",
        env_id="MyRoboCasa_TakeItBack-v1",
        scene_module="my_scenes.my_robocasa_takeitback",
        scene_class="MyRoboCasaSceneTakeItBack",
        planner_module="planners.myrobocasa_takeit_planner",
        entry="planning",
        profile="takeitback",
        dataset_key="takeitback",
        scene_idx=None,
        notes="fixed fixture seed; no scene_idx parameter",
    ),
    "veggie": TaskSpec(
        key="veggie",
        env_id="MyRoboCasa_FridgeVeggies-v1",
        scene_module="my_scenes.my_robocasa_fridge_veggies",
        scene_class="MyRoboCasaFridgeVeggies",
        planner_module="planners.myrobocasa_fridge_veggies_planner",
        entry="planning",
        profile="veggie",
        dataset_key="veggie",
        scene_idx=None,
        notes="fixed fixture seed; no scene_idx parameter",
    ),
    "my_robocasa": TaskSpec(
        key="my_robocasa",
        env_id="MyRoboCasa-v1",
        scene_module="my_scenes.my_robocasa",
        scene_class="MyRoboCasaScene",
        planner_module="planners.myrobocasa_planner",
        entry="planning",
        scene_idx=None,
        notes="inherited task: no profile and no pinned kitchen; scene_idx=None draws one",
    ),
    "water_plants": TaskSpec(
        key="water_plants",
        env_id="MikasaWaterPlants-v0",
        scene_module="my_scenes.water_plants",
        scene_class="WaterPlantsTask",
        planner_module="planners.water_plants_planner",
        entry="solve",
        scene_idx=0,
    ),
    "cabinet_retrieval": TaskSpec(
        key="cabinet_retrieval",
        env_id="MikasaCabinetRetrieval-v0",
        scene_module="my_scenes.cabinet_retrieval",
        scene_class="CabinetRetrievalTask",
        planner_module="planners.cabinet_retrieval_planner",
        entry="solve",
        scene_idx=0,
    ),
}

#: Everything a user may type where a task key is expected.
_ALIASES: dict[str, str] = {}
for _key, _spec in TASKS.items():
    _ALIASES[_key] = _key
    _ALIASES[_spec.env_id] = _key
    _ALIASES[_spec.planner_module] = _key
    _ALIASES[_spec.planner_module.rsplit(".", 1)[-1]] = _key
    if _spec.dataset_key:
        _ALIASES[_spec.dataset_key] = _key


def spec(name: str) -> TaskSpec:
    """Resolve a task key, env id, planner module or dataset key to its spec.

    Example:
        >>> spec("MikasaSameDrawer-v0").key, spec("samedrawer").key
        ('same_drawer', 'same_drawer')
    """
    try:
        return TASKS[_ALIASES[name]]
    except KeyError:
        known = ", ".join(sorted(TASKS))
        raise KeyError(f"unknown task {name!r}; known: {known}") from None


def by_env_id(env_id: str) -> TaskSpec:
    return spec(env_id)


def by_planner(module: str) -> TaskSpec:
    return spec(module)


def pinned() -> dict[str, TaskSpec]:
    return {k: v for k, v in TASKS.items() if v.pinned}


def dataset_keys() -> dict[str, TaskSpec]:
    return {v.dataset_key: v for v in TASKS.values() if v.dataset_key}


def profile_tasks() -> dict[str, tuple[str, str, str]]:
    """The tuple view `utils/collection/profile.py` published before this registry."""
    return {k: (v.env_id, v.scene_module, v.scene_class) for k, v in pinned().items()}


def registered_env_ids() -> set[str]:
    """Env ids this registry covers that ManiSkill has actually registered."""
    import my_scenes  # noqa: F401
    from mani_skill.utils.registration import REGISTERED_ENVS

    return {v.env_id for v in TASKS.values() if v.env_id in REGISTERED_ENVS}


def with_defaults(spec_: TaskSpec, **overrides: Any) -> TaskSpec:
    """A copy with only the overrides that are not None applied."""
    return replace(spec_, **{k: v for k, v in overrides.items() if v is not None})
