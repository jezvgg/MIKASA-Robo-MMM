"""Fixed-seed scene environments: Kitchen (RoboCasa), Room (ReplicaCAD),
Apartment (AI2THOR RoboTHOR).

Every scene pins one scene-builder configuration and one RNG seed, so the
same env id always rebuilds the same scene.

Registration is lazy on purpose: this package is installed as a gymnasium
plugin (``gymnasium.envs`` entry point, see ``pyproject.toml``), and
gymnasium loads plugins *during* its own import — importing mani_skill (and
therefore registering env classes) that early would hit a circular import.
So ``__init__`` stays dependency-free and:

* :func:`register_scenes` (the plugin hook) registers the twelve
  ``Mikasa*-v0`` ids with plain string entry points; the env classes are
  imported by ``gym.make`` only when an env is actually created.
* ``__getattr__`` keeps ``from scenes import KitchenScene01`` /
  ``scenes.Kitchen`` working for direct (non-plugin) imports.
"""

import importlib

MAX_EPISODE_STEPS = 200

# env id -> importable "module:Class" entry point (loaded lazily by gym.make)
_SCENE_ENTRY_POINTS = (
    ("MikasaKitchen01-v0", "scenes.Kitchen.kitchen_01:KitchenScene01"),
    ("MikasaKitchen02-v0", "scenes.Kitchen.kitchen_02:KitchenScene02"),
    ("MikasaKitchen03-v0", "scenes.Kitchen.kitchen_03:KitchenScene03"),
    ("MikasaKitchen04-v0", "scenes.Kitchen.kitchen_04:KitchenScene04"),
    ("MikasaRoom01-v0", "scenes.Room.room_01:RoomScene01"),
    ("MikasaRoom02-v0", "scenes.Room.room_02:RoomScene02"),
    ("MikasaRoom03-v0", "scenes.Room.room_03:RoomScene03"),
    ("MikasaRoom04-v0", "scenes.Room.room_04:RoomScene04"),
    ("MikasaApartment01-v0", "scenes.Apartment.apartment_01:ApartmentScene01"),
    ("MikasaApartment02-v0", "scenes.Apartment.apartment_02:ApartmentScene02"),
    ("MikasaApartment03-v0", "scenes.Apartment.apartment_03:ApartmentScene03"),
    ("MikasaApartment04-v0", "scenes.Apartment.apartment_04:ApartmentScene04"),
)

# class name -> module path, for lazy attribute access (``scenes.KitchenScene01``)
_SCENE_MEMBERS = {entry.split(":")[1]: entry.split(":")[0] for _, entry in _SCENE_ENTRY_POINTS}
_SCENE_MEMBERS.update({"Kitchen": "scenes.Kitchen", "Room": "scenes.Room", "Apartment": "scenes.Apartment"})

__all__ = [
    "KitchenScene01",
    "KitchenScene02",
    "KitchenScene03",
    "KitchenScene04",
    "RoomScene01",
    "RoomScene02",
    "RoomScene03",
    "RoomScene04",
    "ApartmentScene01",
    "ApartmentScene02",
    "ApartmentScene03",
    "ApartmentScene04",
    "register_scenes",
]


def register_scenes() -> None:
    """Gymnasium plugin hook (``gymnasium.envs`` entry point, ``__root__``).

    Registers the twelve ``Mikasa*-v0`` ids with string entry points so no
    mani_skill import (and no env-class construction) happens while
    gymnasium itself is still initializing. Mirrors the kwargs
    ``mani_skill.utils.registration.register_env`` would use.
    """
    from gymnasium.envs.registration import WrapperSpec, register

    time_limit = WrapperSpec(
        "MSTimeLimit",
        entry_point="mani_skill.utils.registration:TimeLimitWrapper",
        kwargs=dict(max_episode_steps=MAX_EPISODE_STEPS),
    )
    for env_id, entry_point in _SCENE_ENTRY_POINTS:
        register(
            env_id,
            entry_point=entry_point,
            max_episode_steps=MAX_EPISODE_STEPS,
            disable_env_checker=True,
            additional_wrappers=(time_limit,),
        )


def __getattr__(name: str):
    """Lazy attribute access so direct imports keep working."""
    if name in _SCENE_MEMBERS:
        mod = importlib.import_module(_SCENE_MEMBERS[name])
        if name not in mod.__dict__:  # subpackage -> re-export via its __init__
            return mod
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
