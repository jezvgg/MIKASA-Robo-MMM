"""Seeded, logged positional noise before collision-checked motion planning."""
from __future__ import annotations

import numpy as np
import sapien


class WaypointNoise:
    """Perturb goals, never recorded actions or the physical simulator state.

    Each call draws independently. A pose used for both a feasibility probe and
    execution must be sampled once and reused. Axes disabled for a goal stay exact.

    `relative=False` draws an absolute offset in metres, capped at 1 cm because
    larger deviations stop being small waypoint corrections. `relative=True`
    draws a fraction of the reference geometry (0..1), which is what the staged
    TakeItBack and vegetable planners feed to their waypoint offsets.
    """

    def __init__(self, seed, amplitude, log, *, relative=False):
        limit = 1.0 if relative else 0.01
        if not 0 <= amplitude <= limit:
            unit = "of the reference" if relative else "metres"
            raise ValueError(
                f"Waypoint noise must be between 0 and {limit} {unit}"
            )
        self.seed = int(seed)
        self.amplitude = float(amplitude)
        self.relative = bool(relative)
        self.rng = np.random.default_rng(self.seed)
        self.log = log
        self.index = 0
        log("waypoint noise configuration", seed=self.seed,
            amplitude=self.amplitude, amplitude_m=self.amplitude_m,
            relative=self.relative,
            distribution="uniform_independent_axes")

    @property
    def amplitude_m(self) -> float | None:
        """Absolute amplitude in metres, or None for a relative amplitude."""
        return None if self.relative else self.amplitude

    def offset(self, label, reference, axes=(True, True, True), amplitude=None):
        """Return the signed offset for `reference` without applying it."""
        amplitude = self.amplitude if amplitude is None else float(amplitude)
        original = np.asarray(reference, dtype=np.float64)
        scale = np.abs(original) if self.relative else 1.0
        draw = self.rng.uniform(-amplitude, amplitude, original.shape)
        delta = draw * scale * np.asarray(axes, dtype=bool)
        self.log("waypoint noise", waypoint=label, sample_index=self.index,
                 original_m=original.tolist(), offset_m=delta.tolist(),
                 goal_m=(original + delta).tolist(), axes=list(axes),
                 amplitude=amplitude, relative=self.relative)
        self.index += 1
        return delta

    def point(self, label, position, axes=(True, True, True)):
        original = np.asarray(position, dtype=np.float64).copy()
        if original.shape != (3,):
            raise ValueError("A waypoint must have three coordinates")
        return original + self.offset(label, original, axes)

    def pose(self, label, pose, axes=(True, True, True)):
        return sapien.Pose(self.point(label, pose.p, axes), pose.q)

    def scalar_offset(self, label, reference):
        """Signed perturbation of a scalar waypoint quantity (metres)."""
        return float(self.offset(label, np.array([reference]), (True,))[0])
