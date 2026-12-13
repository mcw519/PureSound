"""Acoustic World frozen-pose diagnostics using the actual moving renderer."""

from dataclasses import replace

import numpy as np
from scipy.signal import fftconvolve

from puresound.audio.rir.metrics.report import analyze_rir
from puresound.audio.rir.path_events.directivity import (
    FREQUENCY_DEPENDENT_DIRECTIVITIES,
    directivity_band_gain,
    directivity_pressure_gain,
)
from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.audio.rir.scene.device import DeviceSettings
from puresound.audio.rir.scene.dynamic import MotionKeyframe
from puresound.audio.rir.scene.openings import (
    OpeningKeyframe,
    opening_state,
    opening_tracks,
)
from puresound.audio.rir.scene.schema import Pose


def _freeze(spec, time_s, source_id):
    if (
        spec.rir_algorithm != "v2"
        or type(time_s) not in (float, int)
        or not 0 <= time_s <= spec.duration_s
    ):
        raise ValueError("analysis requires V2 and an in-scene time")
    source = next((s for s in spec.sources if s.source_id == source_id), None)
    if source is None:
        raise ValueError("unknown analysis source")
    speaker = next(s for s in spec.room.sources if s.transducer_id == source_id)
    source_pose = source.pose_at([time_s])[0]
    receiver_pose = spec.receiver_track().pose_at([time_s])[0]

    def freeze(sensor, pose):
        return replace(sensor, pose=Pose(pose[:3].tolist(), [*pose[3:], 0]))

    room = replace(
        spec.room,
        sources=[freeze(speaker, source_pose)],
        receivers=[freeze(spec.room.receivers[0], receiver_pose)],
    )
    openings = tuple(
        OpeningKeyframe(name, 0, value)
        for name, value in opening_state(opening_tracks(spec), time_s)
    )
    fixed = replace(
        source,
        start_s=0,
        repeat=False,
        keyframes=(MotionKeyframe(0, tuple(source_pose[:3]), *source_pose[3:]),),
    )
    return replace(
        spec,
        room=room,
        sources=(fixed,),
        duration_s=0.04,
        device=DeviceSettings(),
        receiver_keyframes=(),
        opening_keyframes=openings,
    )


def _pattern(sensor, frequency):
    values = []
    for angle in np.deg2rad(np.arange(0, 360, 5)):
        args = (
            sensor.directivity_id,
            sensor.pose.orientation_ypr_deg,
            [np.cos(angle), np.sin(angle), 0.0],
        )
        if sensor.directivity_id in FREQUENCY_DEPENDENT_DIRECTIVITIES:
            band = directivity_band_gain(*args)
            value = np.interp(frequency, band.frequencies_hz, band.magnitude)
        else:
            value = directivity_pressure_gain(*args)
        values.append(abs(float(value)))
    return values


def _curves(signal, rate):
    # Retain a signed peak per bin. Compute both energy curves before thinning.
    energy = signal**2
    reverse = np.cumsum(energy[::-1])[::-1]
    stride = max(1, (len(signal) + 799) // 800)
    blocks = np.pad(abs(signal), (0, (-len(signal)) % stride)).reshape(-1, stride)
    indices = np.arange(len(blocks)) * stride + blocks.argmax(axis=1)

    def db(x):
        return (
            10 * np.log10(np.maximum(x[indices] / max(float(x.max()), 1e-30), 1e-12))
        ).tolist()

    return dict(
        time_s=(indices / rate).tolist(),
        rir=signal[indices].tolist(),
        etc_db=db(energy),
        edc_db=db(reverse),
    )


def _metrics(signal, rate, direct):
    if not np.any(signal[direct:]):
        return dict.fromkeys(
            ("rt60_s", "rt60_method", "edt_s", "c50_db", "c80_db", "d50")
        )
    values = analyze_rir(signal, rate, direct_index=direct, rir_algorithm="v2")
    method = next(
        (key for key in ("t30", "t20") if values[key + "_s"] is not None), None
    )
    energy = signal[direct:] ** 2
    return dict(
        rt60_s=values[method + "_s"] if method else None,
        rt60_method=method,
        edt_s=values["edt_s"],
        c50_db=values["c50_db"],
        c80_db=values["c80_db"],
        d50=float(energy[: round(0.05 * rate)].sum() / energy.sum())
        if energy.sum()
        else None,
    )


def acoustic_snapshot(
    spec, time_s, source_id, frequency_hz, *, event_id=None, dry=None
):
    """Return a frozen report, or convolve one captured early path for audition."""
    if (
        type(frequency_hz) not in (float, int)
        or not 0 < frequency_hz < spec.sample_rate / 2
    ):
        raise ValueError("frequency must be positive and below Nyquist")
    frozen = _freeze(spec, time_s, source_id)
    rate = spec.sample_rate
    paths = []
    selected = None

    def collect(event, wave):
        nonlocal selected
        if event_id is not None:
            if event.event_id == event_id:
                selected = wave.copy()
            return
        paths.append(
            dict(
                event_id=event.event_id,
                path_type=event.path_type,
                points_m=[
                    event.source_position_m,
                    *event.interaction_points_m,
                    event.receiver_position_m,
                ],
                delay_ms=event.delay_s * 1000,
                level_db=10 * np.log10(max(float(wave @ wave), 1e-30)),
                surface_ids=event.surface_ids,
            )
        )

    source = frozen.sources[0]
    result = render_dynamic_scene(
        frozen, {source.asset_id: np.ones(1)}, path_observer=collect
    )
    if event_id is not None:
        if selected is None or dry is None or not len(dry):
            raise ValueError("path or source audio unavailable")
        original = next(s for s in spec.sources if s.source_id == source_id)
        start = round((time_s - original.start_s) * rate)
        if original.repeat:
            start = max(0, start) % len(dry)
        if not np.any(selected):
            raise ValueError("selected path has no energy")
        start = min(max(0, start), max(0, len(dry) - 3 * rate))
        clip = fftconvolve(dry[start : start + 3 * rate], np.trim_zeros(selected, "b"))
        return clip * (0.8 / max(np.max(abs(clip)), 1e-12))
    signal = result.mixture.astype(float) / result.metadata["input_gain"]
    paths.sort(key=lambda path: path["delay_ms"])
    origin = round(paths[0]["delay_ms"] * rate / 1000) if paths else 0
    a, b = frozen.room.sources[0], frozen.room.receivers[0]
    return dict(
        time_s=time_s,
        source_id=source_id,
        frequency_hz=frequency_hz,
        paths=paths,
        source_m=a.pose.position_m,
        receiver_m=b.pose.position_m,
        source_pattern=_pattern(a, frequency_hz),
        receiver_pattern=_pattern(b, frequency_hz),
        curves=_curves(signal, rate),
        metrics=_metrics(signal, rate, origin),
    )
