"""Synchronous V2 monitoring buses independent of the mono evaluation path."""

from dataclasses import dataclass, replace

import numpy as np

from puresound.audio.rir.render.binaural import (
    AmbisonicBinauralDecoder,
    analytic_first_order_binaural_decoder,
    render_ambisonic_brir,
)
from puresound.audio.rir.render.dynamic import DynamicSceneRender, render_dynamic_scene
from puresound.audio.rir.scene.device import DeviceSettings
from puresound.audio.rir.scene.dynamic import DynamicSceneSpec
from puresound.audio.rir.scene.schema import TransducerConfig


@dataclass(frozen=True)
class SpatialMonitor:
    """Channel-first, common clock. Only model_input participates in scoring."""

    model_input: DynamicSceneRender
    array: np.ndarray
    labels: tuple[str, ...]
    ambisonic: np.ndarray | None
    binaural: np.ndarray | None
    metadata: dict


def _sensor_scene(spec, sensor):
    """World-fixed array offsets follow the reference microphone translation."""
    origin = spec.room.receivers[0].pose
    offset = np.subtract(sensor.pose.position_m, origin.position_m)
    angles = sensor.pose.orientation_ypr_deg
    keys = tuple(
        replace(
            k,
            position_m=tuple(np.add(k.position_m, offset)),
            yaw_deg=angles[0],
            pitch_deg=angles[1],
        )
        for k in spec.receiver_keyframes
    )
    return replace(
        spec,
        room=replace(spec.room, receivers=[sensor]),
        receiver_keyframes=keys,
        device=DeviceSettings(),
        render_settings=replace(spec.render_settings, spatial_late_correlation=True),
    )


def _rotate(foa, track, rate, roll_deg=0):
    """Rotate world ACN/SN3D pressure components into listener coordinates."""
    poses = track.pose_at(np.arange(foa.shape[1]) / rate)
    yaw, pitch = np.deg2rad(poses[:, 3:5]).T
    w, y, z, x = foa
    front = np.cos(yaw) * x + np.sin(yaw) * y
    left = -np.sin(yaw) * x + np.cos(yaw) * y
    up = np.cos(pitch) * z - np.sin(pitch) * front
    roll = np.deg2rad(roll_deg)
    return np.stack(
        [
            w,
            np.cos(roll) * left + np.sin(roll) * up,
            np.cos(roll) * up - np.sin(roll) * left,
            np.cos(pitch) * front + np.sin(pitch) * z,
        ]
    )


def render_spatial_monitor(
    spec: DynamicSceneSpec,
    assets: dict[str, np.ndarray],
    *,
    sensors: tuple[TransducerConfig, ...] = (),
    headphones: bool = True,
    decoder: AmbisonicBinauralDecoder | None = None,
    progress=None,
) -> SpatialMonitor:
    """Render a calibrated ideal array and optional listener FOA/binaural.

    Sensors are in caller order. A decoder's causal FIR tail is retained.
    Monitor channels share a limiter, without changing the evaluation render.
    """
    if spec.rir_algorithm != "v2":
        raise ValueError("spatial monitoring requires V2")
    if decoder is not None and (
        not headphones or decoder.sample_rate != spec.sample_rate
    ):
        raise ValueError("decoder needs headphone monitoring at the scene sample rate")
    labels = tuple(sensor.transducer_id for sensor in sensors)
    if len(set(labels)) != len(labels) or any(s.kind != "receiver" for s in sensors):
        raise ValueError("unique receiver IDs required")
    scenes = [_sensor_scene(spec, sensor) for sensor in sensors]
    total = 1 + len(scenes) + 4 * int(headphones)
    index = 0

    def run(scene):
        nonlocal index

        def notify(fraction, phase):
            if progress:
                progress((index + fraction) / total, phase)

        result = render_dynamic_scene(scene, assets, progress=notify)
        index += 1
        return result

    model = run(spec)

    def raw(scene):
        render = run(scene)
        return render.mixture.astype(float) / render.metadata["input_gain"]

    array = (
        np.stack([raw(scene) for scene in scenes])
        if scenes
        else np.empty((0, len(model.mixture)))
    )
    metadata = {
        "sample_rate": spec.sample_rate,
        "array_channels": labels,
        "array_world_offsets_m": [
            np.subtract(s.pose.position_m, spec.room.mic_pos).tolist() for s in sensors
        ],
    }
    foa = ears = None
    if headphones:
        listener = spec.room.receivers[0]
        channels = []
        for pattern, yaw, pitch in (
            ("omnidirectional", 0, 0),
            ("figure_eight", 90, 0),
            ("figure_eight", 0, 90),
            ("figure_eight", 0, 0),
        ):
            sensor = replace(
                listener,
                directivity_id=pattern,
                pose=replace(listener.pose, orientation_ypr_deg=[yaw, pitch, 0]),
            )
            channels.append(raw(_sensor_scene(spec, sensor)))
        foa = _rotate(
            np.stack(channels),
            spec.receiver_track(),
            spec.sample_rate,
            listener.pose.orientation_ypr_deg[2],
        )
        decoded = render_ambisonic_brir(
            foa,
            spec.sample_rate,
            decoder or analytic_first_order_binaural_decoder(spec.sample_rate),
        )
        ears = decoded.brir
        metadata["binaural"] = decoded.metadata
        metadata["ambisonic"] = "listener ACN/SN3D W,Y,Z,X"
    peak = max(
        float(np.max(np.abs(x), initial=0)) for x in (array, foa, ears) if x is not None
    )
    gain = min(1.0, 0.95 / max(peak, 1e-12))
    metadata["monitor_gain"] = gain

    def scaled(x):
        return None if x is None else (x * gain).astype(np.float32)

    return SpatialMonitor(
        model, scaled(array), labels, scaled(foa), scaled(ears), metadata
    )


def decoder_from_hrirs(directions, hrirs, *, sample_rate, reference_id, provenance):
    """Fit a first-order HRTF decoder to aligned head-relative measurements.

    Directions point towards the sources in Cartesian front/left/up coordinates.
    HRIR shape is [directions, ears, samples]. Measurements must share a time
    origin. Least squares gives each direction equal weight.
    """
    unit = np.asarray(directions, dtype=float)
    data = np.asarray(hrirs, dtype=float)
    if (
        unit.ndim != 2
        or unit.shape[1] != 3
        or len(unit) < 4
        or not np.allclose(np.linalg.norm(unit, axis=1), 1, rtol=1e-6)
    ):
        raise ValueError("expected at least four unit source directions")
    if (
        data.ndim != 3
        or data.shape[:2] != (len(unit), 2)
        or not data.shape[2]
        or not np.isfinite(data).all()
    ):
        raise ValueError("expected finite HRIRs with two ears per direction")
    basis = np.column_stack((np.ones(len(unit)), unit[:, [1, 2, 0]]))
    coefficients, _, rank, _ = np.linalg.lstsq(
        basis, data.reshape(len(unit), -1), rcond=1e-6
    )
    if rank < 4:
        raise ValueError("HRIR directions must span the first-order basis")
    error = basis @ coefficients - data.reshape(len(unit), -1)
    return AmbisonicBinauralDecoder(
        sample_rate,
        coefficients.reshape(4, 2, -1).transpose(1, 0, 2),
        reference_id,
        {
            **provenance,
            "directions": len(unit),
            "fit_rmse": float(np.sqrt(np.mean(error**2))),
        },
    )
