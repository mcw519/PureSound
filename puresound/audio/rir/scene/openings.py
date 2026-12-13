"""Vertical sliding panels represented by subsets of closed scene prisms."""

from dataclasses import dataclass, replace
import math

import numpy as np


@dataclass(frozen=True)
class OpeningKeyframe:
    object_id: str
    time_s: float
    openness: float

    def __post_init__(self):
        if not isinstance(self.object_id, str) or not self.object_id:
            raise ValueError("opening requires an object ID")
        if (
            any(
                type(value) not in (float, int) or not math.isfinite(value)
                for value in (self.time_s, self.openness)
            )
            or not 0 <= self.openness <= 1
        ):
            raise ValueError("opening requires finite time and openness in [0, 1]")


def opening_tracks(spec):
    """Map object IDs to time and aperture knots, with an implicit closed start."""
    tracks = {}
    for key in spec.opening_keyframes:
        if not isinstance(key, OpeningKeyframe):
            raise ValueError("invalid opening keyframe")
        if key.object_id not in tracks:
            if sum(o.object_id == key.object_id for o in spec.room.objects) != 1:
                raise ValueError("opening must reference a unique scene object")
            tracks[key.object_id] = ([0.0], [0.0]) if key.time_s else ([], [])
        times, values = tracks[key.object_id]
        if not 0 <= key.time_s <= spec.duration_s or times and key.time_s <= times[-1]:
            raise ValueError("opening times must increase within the scene")
        times.append(key.time_s)
        values.append(key.openness)
    return tracks


def opening_state(tracks, time):
    return tuple(
        (name, float(np.interp(time, *curve))) for name, curve in tracks.items()
    )


def panel_geometry(objects, state):
    openings = dict(state)
    result = []
    for obj in objects:
        fraction = openings.get(obj.object_id, 0.0)
        if not fraction:
            result.append(obj)
        elif fraction < 1:
            bottom = obj.z_min + fraction * (obj.z_max - obj.z_min)
            if bottom < obj.z_max:
                result.append(replace(obj, z_min=bottom))
    return result
