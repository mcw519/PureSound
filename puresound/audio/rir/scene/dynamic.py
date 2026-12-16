"""Versioned moving-source scenes; independent of rendering and training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any
import warnings

import numpy as np

from puresound.audio.rir.contracts import RIRAlgorithm, validate_rir_algorithm
from puresound.audio.rir.scene.schema import RoomSceneV2
from puresound.audio.rir.scene.openings import OpeningKeyframe, opening_tracks
from puresound.audio.rir.scene.device import DEVICE_PRESETS, DeviceSettings
from puresound.audio.rir.path_events.geometry import segment_intersects_scene_object

DYNAMIC_SCENE_VERSION = "puresound.dynamic_scene.v2"
_V1 = "puresound.dynamic_scene.v1"
# A source's part in evaluation: a talker to keep, another talker, or noise.
ROLES = ("target", "interferer", "noise")
TALKER_ROLES = ("target", "interferer")
# The training pipeline's target_rir_type choices, with its definitions:
# direct sound plus 50 ms (early) or 6 ms (direct), the whole response, or dry.
REFERENCE_RIR_TYPES = ("early", "direct", "full", "anechoic")
MAX_DURATION_S = 30.0
MAX_SPEED_M_S = 2.0
MIN_MIC_DISTANCE_M = 0.2
MAX_KEYFRAMES = 64
NEAR_RADIUS_RANGE_M = (0.2, 10.0)
GAIN_RANGE_DB = (-60.0, 24.0)
MAX_REFLECTION_ORDER = 6
LEGACY_REFLECTION_ORDER = 2
MAX_SOURCES = 8
SOURCE_DIRECTIVITIES = ("omnidirectional", "speech_human", "speech_body_3d", "speech_cardioid", "cardioid", "supercardioid", "hypercardioid", "figure_eight")
MIC_DIRECTIVITIES = ("omnidirectional", "cardioid", "supercardioid", "hypercardioid", "figure_eight")
RENDER_RANGES = {
    "geometry_step_ms": (5, 25, 1),
    "path_filter_step_ms": (20, 100, 1),
    "boundary_tail_ms": (8, 48, 1),
    "mixing_time_ms": (8, 80, 1),
    "transition_ms": (4, 50, 1),
    "admittance_reference_hz": (250, 2000, 1),
    "late_field_order": (1, 3, 1),
    "modal_crossover_hz": (80, 250, 1),
    "modal_limit": (8, 256, 1),
    "late_pose_spacing_m": (0.5, 4, 0.1),
    "late_pose_turn_deg": (30, 90, 1),
}
RENDER_CHOICES = {
    "fdn_delay_lines": (4, 8, 16, 32),
    "fdn_filter_order": (2, 4, 6),
    "air_filter_taps": (65, 129, 257),
    "occlusion": ("fresnel_kirchhoff", "visibility", "interactions", "prism", "none"),
}


@dataclass(frozen=True)
class DynamicRenderSettings:
    """Bounded V2 moving-source settings carried in scene files and jobs."""

    geometry_step_ms: int = 10
    path_filter_step_ms: int = 40
    boundary_tail_ms: int = 24
    mixing_time_ms: int = 24
    transition_ms: int = 16
    admittance_reference_hz: int = 1000
    late_field_order: int = 2
    late_pose_spacing_m: float = 1.0
    late_pose_turn_deg: int = 45
    fdn_delay_lines: int = 16
    fdn_filter_order: int = 4
    air_filter_taps: int = 129
    occlusion: str = "fresnel_kirchhoff"
    air_absorption: bool = True
    directional_decay: bool = False
    adaptive_sampling: bool = False
    band_energy_compensation: bool = False
    spatial_late_correlation: bool = False
    hybrid_modal: bool = False
    modal_crossover_hz: int = 150
    modal_limit: int = 96
    prune_early_paths: bool = True

    def __post_init__(self):
        for name, (low, high, step) in RENDER_RANGES.items():
            value = getattr(self, name)
            types = (int,) if step == 1 else (int, float)
            if type(value) not in types or not low <= value <= high:
                raise ValueError(f"{name} must be in [{low:g}, {high:g}]")
        for name, choices in RENDER_CHOICES.items():
            value = getattr(self, name)
            if type(value) is not type(choices[0]) or value not in choices:
                raise ValueError(f"{name} must be one of {choices}")
        if self.path_filter_step_ms < self.geometry_step_ms:
            raise ValueError("path filter step must be at least the geometry step")
        for name in ("adaptive_sampling", "band_energy_compensation", "spatial_late_correlation", "hybrid_modal", "prune_early_paths"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if type(self.air_absorption) is not bool or type(self.directional_decay) is not bool:
            raise ValueError("air absorption and directional decay must be boolean")


def migrate_render_settings(scene: dict) -> tuple[dict, bool]:
    """Drop only retired scattering settings, reporting a change to V2 physics.

    Old writers included both settings even when scattering was disabled.
    Legacy never used them. Leave callers' scene and nested dictionaries intact.
    """
    settings = scene.get("render_settings", {})
    if not isinstance(settings, dict):
        raise ValueError("render_settings must be an object")
    if "surface_scattering" not in settings and "scattering_branches" not in settings:
        return scene, False
    settings = settings.copy()
    enabled = settings.pop("surface_scattering", False)
    branches = settings.pop("scattering_branches", 4)
    if type(enabled) is not bool:
        raise ValueError("surface_scattering must be boolean")
    if type(branches) is not int or not 1 <= branches <= 8:
        raise ValueError("scattering_branches must be an integer in [1, 8]")
    return {**scene, "render_settings": settings}, enabled and scene.get("rir_algorithm") == "v2"


def scene_limits() -> dict[str, Any]:
    """The limits a scene is validated against, for editors to show."""
    defaults = asdict(DynamicRenderSettings())
    # Presets tune numerical resolution only. Keep the physical scene intact.
    reference = {
        "geometry_step_ms": 5, "path_filter_step_ms": 20,
        "late_pose_spacing_m": 0.5, "late_pose_turn_deg": 30,
        "fdn_delay_lines": 32, "fdn_filter_order": 6, "air_filter_taps": 257,
        "adaptive_sampling": False,
    }
    standard = {key: defaults[key] for key in reference}
    return {
        "duration_s": MAX_DURATION_S,
        "speed_m_s": MAX_SPEED_M_S,
        "min_mic_distance_m": MIN_MIC_DISTANCE_M,
        "keyframes": MAX_KEYFRAMES,
        "near_radius_m": list(NEAR_RADIUS_RANGE_M),
        "gain_db": list(GAIN_RANGE_DB),
        "reflection_order": MAX_REFLECTION_ORDER,
        "sources": MAX_SOURCES,
        "roles": list(ROLES),
        "reference_rir": list(REFERENCE_RIR_TYPES),
        "device_presets": {key: asdict(v) for key, v in DEVICE_PRESETS.items()},
        "renderer": {"defaults": defaults, "ranges": RENDER_RANGES,
                     "quality": {"standard": standard, "reference": reference},
                     "choices": RENDER_CHOICES, "source_directivities": SOURCE_DIRECTIVITIES,
                     "mic_directivities": MIC_DIRECTIVITIES},
    }


@dataclass(frozen=True)
class MotionKeyframe:
    time_s: float
    position_m: tuple[float, float, float]
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0

    def __post_init__(self):
        if (
            len(self.position_m) != 3
            or not np.isfinite(
                [self.time_s, *self.position_m, self.yaw_deg, self.pitch_deg]
            ).all()
        ):
            raise ValueError("keyframes require finite time, xyz and angles")


@dataclass(frozen=True)
class DynamicSource:
    source_id: str
    asset_id: str
    keyframes: tuple[MotionKeyframe, ...]
    role: str = "target"
    gain_db: float = 0.0
    start_s: float = 0.0
    repeat: bool = False
    trajectory: str = "linear"

    def __post_init__(self):
        if self.trajectory not in ("linear", "cubic_hermite", "minimum_jerk"):
            raise ValueError("unsupported source trajectory")

    @property
    def peak_speed_factor(self):
        return {"linear": 1.0, "cubic_hermite": 1.5, "minimum_jerk": 1.875}[self.trajectory]

    def pose_at(self, times):
        knots = np.array([k.time_s for k in self.keyframes])
        poses = np.array(
            [(*k.position_m, k.yaw_deg, k.pitch_deg) for k in self.keyframes]
        )
        poses[:, 3:] = np.rad2deg(np.unwrap(np.deg2rad(poses[:, 3:]), axis=0))
        if self.trajectory == "linear" or len(knots) == 1:
            return np.stack(
                [np.interp(times, knots, poses[:, i]) for i in range(5)], axis=-1
            )
        times = np.asarray(times)
        index = np.clip(np.searchsorted(knots, times, side="right") - 1, 0, len(knots) - 2)
        u = np.clip((times - knots[index]) / (knots[index + 1] - knots[index]), 0, 1)
        if self.trajectory == "cubic_hermite":
            weight = u * u * (3 - 2 * u)
        else:
            weight = u**3 * (10 - 15 * u + 6 * u**2)
        return poses[index] + weight[..., None] * (poses[index + 1] - poses[index])


@dataclass(frozen=True)
class DynamicSceneSpec:
    room: RoomSceneV2
    sources: tuple[DynamicSource, ...]
    duration_s: float = 10.0
    seed: int = 0
    near_radius_m: float = 1.0
    reference_rir: str = "early"
    sample_rate: int = 16000
    max_order: int = 2
    late_reverb: bool = True
    schema_version: str = DYNAMIC_SCENE_VERSION
    rir_algorithm: RIRAlgorithm = "legacy"
    render_settings: DynamicRenderSettings = DynamicRenderSettings()
    receiver_keyframes: tuple[MotionKeyframe, ...] = ()
    device: DeviceSettings = DeviceSettings()
    opening_keyframes: tuple[OpeningKeyframe, ...] = ()

    def receiver_track(self):
        pose = self.room.receivers[0].pose
        first = MotionKeyframe(0, tuple(pose.position_m), *pose.orientation_ypr_deg[:2])
        return DynamicSource("receiver", "receiver", (first, *self.receiver_keyframes))

    def __post_init__(self):
        validate_rir_algorithm(self.rir_algorithm)
        if not isinstance(self.device, DeviceSettings):
            raise ValueError("invalid device settings")
        if self.device != DeviceSettings() and self.rir_algorithm != "v2":
            raise ValueError("device processing requires v2")
        if max(self.device.low_cut_hz, self.device.high_cut_hz) >= self.sample_rate / 2:
            raise ValueError("device cutoff must be below Nyquist")
        if self.schema_version != DYNAMIC_SCENE_VERSION:
            raise ValueError("unsupported dynamic scene version")
        if not math.isfinite(self.duration_s) or not 0 < self.duration_s <= MAX_DURATION_S:
            raise ValueError(f"duration must be in (0, {MAX_DURATION_S:g}] seconds")
        if self.opening_keyframes:
            if (self.rir_algorithm != "v2" or self.render_settings.occlusion == "none"
                    or len(self.opening_keyframes) > MAX_KEYFRAMES):
                raise ValueError("openings require V2, occlusion and at most 64 keys")
            opening_tracks(self)
        order_limit = MAX_REFLECTION_ORDER if self.rir_algorithm == "v2" else LEGACY_REFLECTION_ORDER
        if (
            self.sample_rate != 16000
            or type(self.max_order) is not int
            or not 0 <= self.max_order <= order_limit
        ):
            raise ValueError(
                f"dynamic scenes require 16 kHz and reflection order 0..{order_limit}"
            )
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if type(self.late_reverb) is not bool:
            raise ValueError("late_reverb must be boolean")
        low, high = NEAR_RADIUS_RANGE_M
        if not math.isfinite(self.near_radius_m) or not low <= self.near_radius_m <= high:
            raise ValueError(f"near radius must be in [{low:g}, {high:g}] metres")
        if self.reference_rir not in REFERENCE_RIR_TYPES:
            raise ValueError(f"reference_rir must be one of {', '.join(REFERENCE_RIR_TYPES)}")
        if len(self.room.receivers) != 1:
            raise ValueError("a scene has one receiver")
        if self.room.receivers[0].directivity_id not in MIC_DIRECTIVITIES or any(
            source.directivity_id not in SOURCE_DIRECTIVITIES for source in self.room.sources
        ):
            raise ValueError("unsupported transducer directivity")
        if self.rir_algorithm == "v2" and (
            not -24 <= self.room.receivers[0].calibration_gain_db <= 24
            or any(not 30 <= source.power_db_spl_at_1m <= 110 for source in self.room.sources)
        ):
            raise ValueError("V2 requires microphone gain in [-24, 24] dB and source levels in [30, 110] dB SPL")
        if self.rir_algorithm == "v2" and not 20_000 <= self.room.environment.pressure_pa <= 120_000:
            raise ValueError("V2 requires air pressure in [20000, 120000] Pa")
        if not 1 <= len(self.sources) <= MAX_SOURCES:
            raise ValueError(f"a scene holds 1 to {MAX_SOURCES} sources")
        ids = [s.source_id for s in self.sources]
        if any(
            not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value)
            for s in self.sources
            for value in (s.source_id, s.asset_id)
        ):
            raise ValueError(
                "source and asset IDs require 1..64 letters, digits, underscores or hyphens"
            )
        mic_position = np.array(self.room.receivers[0].pose.position_m)
        if np.any(mic_position <= 0) or np.any(
            mic_position >= np.array(self.room.dimensions_m)
        ):
            raise ValueError("microphone must be inside room walls")
        if len(set(ids)) != len(ids) or set(ids) != {
            s.transducer_id for s in self.room.sources
        }:
            raise ValueError("dynamic and room source IDs must match uniquely")
        mic = np.array(self.room.receivers[0].pose.position_m)
        dims = np.array(self.room.dimensions_m)
        if any(obj.contains_point(mic) for obj in self.room.objects):
            raise ValueError("microphone is inside an obstacle")
        if self.receiver_keyframes:
            if self.rir_algorithm != "v2" or len(self.receiver_keyframes) >= MAX_KEYFRAMES:
                raise ValueError("moving receivers require v2 and at most 63 additional keyframes")
            receiver = self.receiver_track()
            for a, b in zip(receiver.keyframes, receiver.keyframes[1:]):
                if not a.time_s < b.time_s <= self.duration_s:
                    raise ValueError("receiver times must increase strictly within the scene")
                start, stop = np.array(a.position_m), np.array(b.position_m)
                if np.any(stop <= 0) or np.any(stop >= dims):
                    raise ValueError("receiver must remain inside the room")
                # Keep the tolerance in m/s even for very short segments.
                if np.linalg.norm(stop - start) > (MAX_SPEED_M_S + 1e-9) * (b.time_s - a.time_s):
                    raise ValueError("receiver speed exceeds the limit")
                if any(obj.contains_point(stop) or (np.linalg.norm(stop-start) > 1e-10 and segment_intersects_scene_object(start, stop, obj))
                       for obj in self.room.objects):
                    raise ValueError("receiver trajectory crosses an obstacle")
        for source in self.sources:
            if type(source.repeat) is not bool:
                raise ValueError("source repeat must be boolean")
            if source.role not in ROLES:
                raise ValueError(f"source role must be one of {', '.join(ROLES)}")
            if (
                not np.isfinite([source.gain_db, source.start_s]).all()
                or not GAIN_RANGE_DB[0] <= source.gain_db <= GAIN_RANGE_DB[1]
                or not 0 <= source.start_s < self.duration_s
            ):
                raise ValueError("source gain/start is out of range")
            if not 1 <= len(source.keyframes) <= MAX_KEYFRAMES:
                raise ValueError(f"each source needs 1..{MAX_KEYFRAMES} keyframes")
            knots = source.keyframes
            if knots[0].time_s != 0 or any(
                k.time_s < 0 or k.time_s > self.duration_s for k in knots
            ):
                raise ValueError(
                    "keyframes must start at zero and lie inside the duration"
                )
            if any(b.time_s <= a.time_s for a, b in zip(knots, knots[1:])):
                raise ValueError("keyframe times must increase strictly")
            for k in knots:
                point = np.array(k.position_m)
                if np.any(point <= 0) or np.any(point >= dims):
                    raise ValueError("source position must be inside room walls")
                if not self.receiver_keyframes and np.linalg.norm(point - mic) < MIN_MIC_DISTANCE_M - 1e-9:
                    raise ValueError(
                        f"source must stay at least {MIN_MIC_DISTANCE_M:g} m from microphone"
                    )
                if any(obj.contains_point(point) for obj in self.room.objects):
                    raise ValueError("source is inside an obstacle")
            for a, b in zip(knots, knots[1:]):
                p, q = np.array(a.position_m), np.array(b.position_m)
                v = q - p
                if source.peak_speed_factor * np.linalg.norm(v) / (b.time_s - a.time_s) > MAX_SPEED_M_S + 1e-9:
                    raise ValueError(f"source speed exceeds {MAX_SPEED_M_S:g} m/s")
                u = np.clip(np.dot(mic - p, v) / max(np.dot(v, v), 1e-20), 0, 1)
                if not self.receiver_keyframes and np.linalg.norm(p + u * v - mic) < MIN_MIC_DISTANCE_M - 1e-9:
                    raise ValueError("trajectory passes too close to microphone")
                if np.linalg.norm(v) > 1e-10 and any(
                    segment_intersects_scene_object(p, q, obj)
                    for obj in self.room.objects
                ):
                    raise ValueError("trajectory crosses an obstacle")

            if self.receiver_keyframes:
                _check_separation(source, receiver)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "room": self.room.to_dict(),
            "sources": [asdict(s) for s in self.sources],
            "duration_s": self.duration_s,
            "seed": self.seed,
            "near_radius_m": self.near_radius_m,
            "reference_rir": self.reference_rir,
            "sample_rate": self.sample_rate,
            "max_order": self.max_order,
            "late_reverb": self.late_reverb,
            "rir_algorithm": self.rir_algorithm,
            "render_settings": asdict(self.render_settings),
            **({"device": asdict(self.device)} if self.device != DeviceSettings() else {}),
            **({"opening_keyframes": [asdict(k) for k in self.opening_keyframes]}
               if self.opening_keyframes else {}),
            **({"receiver_keyframes": [asdict(k) for k in self.receiver_keyframes]}
               if self.receiver_keyframes else {}),
        }

    @classmethod
    def from_dict(cls, data):
        """Migrate v1 roles and retired renderer settings before validation."""
        if data.get("schema_version") == _V1:
            data = _from_v1(data)
        data, changed = migrate_render_settings(data)
        if changed:
            warnings.warn(
                "surface_scattering was enabled. V2 now uses specular early "
                "reflections, so rendering this scene may produce different audio.",
                UserWarning,
                stacklevel=2,
            )
        sources = []
        for s in data["sources"]:
            knots = tuple(
                MotionKeyframe(**{**k, "position_m": tuple(k["position_m"])})
                for k in s["keyframes"]
            )
            sources.append(DynamicSource(**{**s, "keyframes": knots}))
        return cls(
            **{
                **data,
                "room": RoomSceneV2.from_dict(data["room"]),
                "sources": tuple(sources),
                "device": DeviceSettings(**data.get("device", {})),
                "opening_keyframes": tuple(
                    OpeningKeyframe(**k) for k in data.get("opening_keyframes", ())
                ),
                "receiver_keyframes": tuple(
                    MotionKeyframe(**{**k, "position_m": tuple(k["position_m"])})
                    for k in data.get("receiver_keyframes", ())
                ),
                "render_settings": DynamicRenderSettings(**data.get("render_settings", {})),
            }
        )


def _check_separation(source, receiver):
    """Minimize squared separation on each common polynomial segment."""
    times = sorted({k.time_s for track in (source, receiver) for k in track.keyframes})
    degree = {"linear": 1, "cubic_hermite": 3, "minimum_jerk": 5}[source.trajectory]
    # Chebyshev nodes avoid fitting in large absolute time coordinates.
    nodes = np.polynomial.chebyshev.chebpts2(degree + 1)
    for start, end in zip(times, times[1:]):
        instants = start + (nodes + 1) * (end - start) / 2
        relative = source.pose_at(instants)[:, :3] - receiver.pose_at(instants)[:, :3]
        coeffs = np.polynomial.chebyshev.chebfit(nodes, relative, degree)
        squared = sum(np.polynomial.Chebyshev(c)**2 for c in coeffs.T)
        roots = squared.deriv().roots()
        interior = roots.real[(abs(roots.imag) < 1e-7) & (abs(roots.real) < 1)]
        if np.min(squared(np.r_[-1, interior, 1])) < (MIN_MIC_DISTANCE_M - 1e-9)**2:
            raise ValueError("trajectory passes too close to moving microphone")


def _from_v1(data):
    """v1 named one fixed talker; it becomes the target, other talkers become
    interferers, and the reference keeps v1's early definition."""
    fixed = data.get("fixed_source_id")
    sources = [
        {
            **source,
            "role": "noise"
            if source.get("role") == "noise"
            else "target"
            if source["source_id"] == fixed
            else "interferer",
        }
        for source in data["sources"]
    ]
    converted = {k: v for k, v in data.items() if k != "fixed_source_id"}
    return {
        **converted,
        "sources": sources,
        "reference_rir": "early",
        "schema_version": DYNAMIC_SCENE_VERSION,
    }
