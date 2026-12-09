"""Compatibility path for the three MyRoboCasa planners' imports.

This module used to be a full copy of `robots/fetch/utils.py`, frozen at commit
`4119aa4` and differing only by not routing `IK()` through
`robots/fetch/ik_backend.py`. It no longer had a reason to exist: the legacy
planners plan through `robots/fetch/extand_legacy.py`, which subclasses
`robots/fetch/extand.py`, and that module imports `robots.fetch.utils` — so the
copy's `SapienPlannerV2`/`SapienPlanningWorldV2` were never constructed. What the
planners still import here (`attach_object`, `compute_box_grasp_thin_side_info`)
is the same code in both files, so this is a re-export, not a fork.

New code should import from `robots.fetch.utils` directly.
"""
from robots.fetch.utils import *  # noqa: F401,F403
