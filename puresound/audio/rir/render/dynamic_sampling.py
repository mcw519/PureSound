"""Bounded adaptive emission-time grids for the moving-source renderer."""

import numpy as np

from puresound.audio.rir.path_events.geometry import segment_intersects_scene_object
from puresound.audio.rir.scene.openings import opening_tracks, panel_geometry


def adaptive_grid(spec):
    """Keep keyframes exact and refine intervals where linear delay is inaccurate.

    The shared grid bounds memory independently of source count. The screen
    test detects direct-ray visibility transitions at the ends or midpoint
    of an interval. A thinner shadow between probes can still be missed.
    """
    settings = spec.render_settings
    mic = np.asarray(spec.room.mic_pos)
    receiver = spec.receiver_track() if spec.receiver_keyframes else None
    objects = spec.room.objects if settings.occlusion != "none" else ()
    # Use the finest supported regular geometry resolution while moving.
    # Keep idle stretches on the requested grid and preserve every key time.
    step = settings.geometry_step_ms / 1000
    dense = np.arange(0, spec.duration_s, 0.005)
    active = np.zeros(dense.size, dtype=bool)
    for track in (*spec.sources, *((receiver,) if receiver else ())):
        for a, b in zip(track.keyframes, track.keyframes[1:]):
            if (a.position_m, a.yaw_deg, a.pitch_deg) != (
                b.position_m,
                b.yaw_deg,
                b.pitch_deg,
            ):
                active |= (dense >= a.time_s) & (dense <= b.time_s)
    openings = opening_tracks(spec)
    for knots, fractions in openings.values():
        for i in range(1, len(knots)):
            if fractions[i] != fractions[i - 1]:
                active |= (dense >= knots[i - 1]) & (dense <= knots[i])
    regular = np.arange(0, spec.duration_s, step)
    if dense.size:
        regular = regular[
            ~active[np.minimum(np.searchsorted(dense, regular), dense.size - 1)]
        ]
    times = np.unique(
        np.r_[
            regular,
            dense[active],
            spec.duration_s,
            [k.time_s for k in spec.receiver_keyframes],
            [k.time_s for k in spec.opening_keyframes],
            [k.time_s for s in spec.sources for k in s.keyframes],
        ]
    )
    crossings = {s.source_id: set() for s in spec.sources}
    # Subdivide down to about 2 ms. The sample error is measured on the
    # physical distance, including curvature during eased motion.
    for _ in range(5):
        left = np.flatnonzero(np.diff(times) > 0.002)
        if not left.size:
            break
        probes = np.column_stack(
            (times[left], (times[left] + times[left + 1]) / 2, times[left + 1])
        )
        refine = np.zeros(len(left), dtype=bool)
        mic_positions = np.broadcast_to(mic, (*probes.shape, 3))
        if receiver:
            mic_poses = receiver.pose_at(probes.ravel()).reshape(-1, 3, 5)
            mic_positions = mic_poses[:, :, :3]
            refine |= (
                np.max(np.abs(mic_poses[:, 2, 3:] - mic_poses[:, 0, 3:]), axis=1) > 3
            )
        for source in spec.sources:
            if not openings and not receiver and len(source.keyframes) == 1:
                continue
            poses = source.pose_at(probes.ravel()).reshape(-1, 3, 5)
            xyz = poses[:, :, :3]
            relative = xyz - mic_positions
            distance = np.linalg.norm(relative, axis=2)
            midpoint_error = np.abs(
                distance[:, 1] - (distance[:, 0] + distance[:, 2]) / 2
            )
            refine |= (
                midpoint_error
                * spec.sample_rate
                / spec.room.environment.sound_speed_m_s
                > 0.01
            )
            refine |= np.linalg.norm(relative[:, 2] - relative[:, 0], axis=1) > 0.02
            refine |= np.max(np.abs(poses[:, 2, 3:] - poses[:, 0, 3:]), axis=1) > 3
            for obj in objects:
                pairs = zip(mic_positions.reshape(-1, 3), xyz.reshape(-1, 3))
                if obj.object_id in openings:
                    fractions = np.interp(probes.ravel(), *openings[obj.object_id])
                    blocked = [
                        any(
                            segment_intersects_scene_object(origin, pos, panel)
                            for panel in panel_geometry([obj], [(obj.object_id, value)])
                        )
                        for (origin, pos), value in zip(pairs, fractions)
                    ]
                else:
                    blocked = [
                        segment_intersects_scene_object(origin, pos, obj)
                        for origin, pos in pairs
                    ]
                visible = np.array(blocked).reshape(-1, 3)
                edge = np.any(visible[:, :1] != visible[:, 1:], axis=1)
                refine |= edge
                crossings[source.source_id].update(probes[edge].ravel())
        if not refine.any():
            break
        times = np.sort(np.r_[times, probes[refine, 1]])
    return times, crossings


def filter_frames(context, source):
    """Bound displacement and turn per kernel and retain screen crossings."""
    times = context.times
    poses = source.pose_at(times)
    required = {k.time_s for k in source.keyframes} | context.crossings[
        source.source_id
    ]
    if getattr(context, "receiver", None):
        mic = context.receiver.pose_at(times)
        required.update(k.time_s for k in context.receiver.keyframes)
    else:
        mic = np.zeros_like(poses)
        mic[:, :3] = context.mic
    maximum = context.settings.path_filter_step_ms / 1000
    frames = [0]
    for j in range(1, len(times)):
        last = frames[-1]
        # Look one grid point ahead and stop before exceeding the limits.
        nxt = min(j + 1, len(times) - 1)
        delta = poses[nxt] - poses[last]
        distance = np.linalg.norm(poses[last, :3] - mic[last, :3])
        motion = mic[nxt] - mic[last]
        if (
            times[j] in required
            or j == len(times) - 1
            or times[nxt] - times[last] > maximum + 1e-9
            or (
                times[nxt] - times[last] > 0.005 + 1e-9
                and (np.any(delta) or np.any(motion))
            )
            or np.linalg.norm(delta[:3]) + np.linalg.norm(motion[:3])
            > min(0.04, 0.03 * distance)
            or np.max(np.abs(delta[3:])) + np.max(np.abs(motion[3:])) > 5
        ):
            frames.append(j)
    return np.asarray(frames)


def resolve_screen_filters(times, kernels, crossings, key_times):
    """Retain fine geometry but interpolate smooth filters across a screen edge.

    Use the regular motion grid as anchors. Accept a straight FIR trajectory only
    when every intermediate kernel is within -80 dB relative L2 error. A shadow
    transition with a missing path or a sharp spectral change keeps the measured
    filters. Keyframes and the ends of a track are always anchors.
    """
    if not crossings:
        return
    extra = np.array([t in crossings and t not in key_times for t in times])
    extra &= np.abs(times * 200 - np.rint(times * 200)) > 1e-8
    extra[[0, -1]] = False
    changes = np.diff(extra.astype(int))
    for lo, hi in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) + 1):
        middle = kernels[lo + 1 : hi]
        u = (times[lo + 1 : hi] - times[lo]) / (times[hi] - times[lo])
        estimated = kernels[lo] + u[:, None] * (kernels[hi] - kernels[lo])
        scale = np.linalg.norm(middle, axis=1)
        if np.all(scale > 0) and np.all(
            np.linalg.norm(middle - estimated, axis=1) <= 1e-4 * scale
        ):
            middle[:] = estimated
