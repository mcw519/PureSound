"""Optional moving analytic modal tail for the dynamic Hybrid RIR renderer."""

from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.path_events.directivity import directivity_pressure_gain
from puresound.audio.rir.render.crossover import hybrid_crossover
from puresound.audio.rir.render.low_frequency.modal_damping import material_modal_decay_rates

MODAL_MODEL_VERSION = "moving_analytic_modal.v2"


@dataclass(frozen=True)
class ModalBank:
    indices: np.ndarray
    frequencies: np.ndarray
    decay: np.ndarray
    amplitudes: np.ndarray
    dimensions: np.ndarray
    truncated: bool

    def shapes(self, points):
        """Evaluate rigid rectangular eigenfunctions at successive poses."""
        axes = np.pi * self.indices / self.dimensions
        shape = np.ones((len(points), len(self.indices)))
        for axis in range(3):
            shape *= np.cos(points[:, axis, None] * axes[None, :, axis])
        return shape

    def dipoles(self, points, axes):
        """Negative directional derivative divided by wave number for cosine quadrature."""
        waves = np.pi * self.indices / self.dimensions
        result = np.zeros((len(points), len(waves)))
        for axis in range(3):
            value = np.sin(points[:, axis, None] * waves[:, axis]) * waves[:, axis]
            for other in range(3):
                if other != axis:
                    value *= np.cos(points[:, other, None] * waves[:, other])
            result += value * axes[:, axis, None]
        return result / np.linalg.norm(waves, axis=1)


def modal_bank(room, crossover_hz, limit):
    """Enumerate low modes through the crossover overlap, excluding DC."""
    c = room.environment.sound_speed_m_s
    dims = np.asarray(room.dimensions_m)
    upper = 1.3 * crossover_hz
    # The nonnegative mode lattice is monotone along each axis. Visit only
    # the lowest modes and one extra shell to detect a truncated spectrum.
    pending = [(0.0, (0, 0, 0))]
    visited = {(0, 0, 0)}
    selected = []
    while pending and len(selected) <= limit:
        frequency, index = heappop(pending)
        if frequency > 0:
            selected.append((frequency, index))
        for axis in range(3):
            neighbor = list(index)
            neighbor[axis] += 1
            neighbor = tuple(neighbor)
            if neighbor not in visited:
                visited.add(neighbor)
                hz = c / 2 * np.linalg.norm(neighbor / dims)
                if hz <= upper:
                    heappush(pending, (hz, neighbor))
    truncated = len(selected) > limit
    if truncated:
        # Never split a degenerate shell, which would privilege one room axis.
        cutoff = selected[-1][0]
        selected = [(f, index) for f, index in selected if f < cutoff - 1e-10]
    modes = np.asarray([index for _, index in selected], dtype=int).reshape(-1, 3)
    hz = np.asarray([f for f, _ in selected])
    rates = material_modal_decay_rates(
        room, *modes.T, omega_rad_s=2 * np.pi * hz, sound_speed=c, rir_algorithm="v2"
    )
    # Rigid-box Green's function for a path of unit amplitude at 1 m:
    # (4 pi c^2 / V) eps_n sin(w_n t) / w_n. A linear stem allows no per-source
    # normalization or signal-dependent matching, so the level is absolute.
    norm = 2.0 ** np.count_nonzero(modes, axis=1)
    amplitudes = 2.0 * c**2 * norm / (np.prod(dims) * hz)
    return ModalBank(modes, hz, rates, amplitudes, dims, truncated)


def moving_modal_tail(context, source, excitation, emission_samples, window, notify):
    """Weight each drive at emission and each modal response at reception.

    Only one mode's audio is live at once. Both reference channels truncate
    the actual impulse kernel, not the emitted utterance or the resulting tail.
    """
    bank = context.modal
    sr, length = context.sr, context.length
    poses = context.times
    source_shapes = bank.shapes(source.pose_at(poses)[:, :3])
    track = context.receiver.pose_at(poses) if context.receiver else None
    receivers = track[:, :3] if track is not None else context.mic[None, :]
    sensor = context.spec.room.receivers[0] if hasattr(context, "spec") else None
    # A perpendicular ray has no dipole component. Reuse the same pressure
    # coefficient as the coherent and diffuse renderers for every pattern.
    alpha = 1.0 if sensor is None else directivity_pressure_gain(
        sensor.directivity_id, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    )
    components = []
    if alpha > 0:
        components.append((alpha * bank.shapes(receivers), np.sin))
    if alpha < 1:
        angles = track[:, 3:5] if track is not None else np.array([sensor.pose.orientation_ypr_deg[:2]])
        yaw, pitch = np.deg2rad(angles).T
        axes = np.column_stack((np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)))
        components.append(((1.0 - alpha) * bank.dipoles(receivers, axes), np.cos))
    offsets = np.arange(min(length, int(np.ceil(max(context.rt60.values()) * sr)) + context.taps))
    envelope = np.sqrt(np.maximum(0, 1 - context.early_weight(offsets) ** 2))
    time = offsets / sr
    sample_grid = poses * sr
    samples = np.arange(length)
    result = np.zeros((3, length))
    near = np.any(excitation[1])
    for i, (frequency, gamma, amplitude) in enumerate(zip(bank.frequencies, bank.decay, bank.amplitudes)):
        if i % 8 == 0:
            notify(i / len(bank.frequencies))
        src = np.interp(emission_samples, sample_grid, source_shapes[:, i])
        # Residues are per second; the drive is a sample sequence.
        decay = amplitude / sr * envelope * np.exp(-gamma * time)
        phase = 2 * np.pi * frequency * time
        drive = excitation[0] * src
        for shapes, quadrature in components:
            mic = (np.interp(samples, sample_grid, shapes[:, i])
                   if track is not None else shapes[0, i])
            kernel = decay * quadrature(phase)
            full = fftconvolve(drive, kernel)[:length] * mic
            result[0] += full
            if window is None:
                result[1] += full
                reference = kernel
            else:
                reference = windowed_kernel(kernel, context, window, low=True)
                if not np.any(reference):
                    continue
                result[1] += fftconvolve(drive, reference)[:length] * mic
            if near:
                result[2] += fftconvolve(excitation[1] * src, reference)[:length] * mic
    return result


@lru_cache(maxsize=32)
def _lr4_sections(sr, crossover, low):
    sections = butter(2, crossover, btype="lowpass" if low else "highpass", fs=sr, output="sos")
    return np.vstack((sections, sections))


def windowed_kernel(kernel, context, window, *, low):
    """Apply causal LR4 before limiting the response of each emission.

    Coherent paths enter both branches (low=None). Their excess propagation
    delay is accounted for separately by the caller.
    """
    count = round(window * context.sr)
    data = kernel[..., :count]
    if not count or not np.any(data):
        return data
    if data.shape[-1] < count:
        padding = [(0, 0)] * (data.ndim - 1) + [(0, count - data.shape[-1])]
        data = np.pad(data, padding)
    branches = (True, False) if low is None else (low,)
    return sum(
        sosfilt(_lr4_sections(context.sr, context.settings.modal_crossover_hz, branch), data)
        for branch in branches
    )


def blend_hybrid(context, early, modal, diffuse):
    """Share coherent pressure across both sides of the existing LR4 crossover."""
    # Finite references already passed through LR4 at kernel level.
    finite = context.spec.reference_rir != "full"
    channels = 1 if finite else len(early)
    cfg = HybridRIRConfig(
        sample_rate=context.sr, duration=context.length / context.sr,
        num_near_sources=0, num_far_sources=channels,
        sound_speed=context.sound_speed, crossover_hz=context.settings.modal_crossover_hz,
        match_crossover_energy=False, tail_fade_ms=0, output_mode="calibrated", rir_algorithm="v2",
    )
    output = early + modal
    output[:channels] = hybrid_crossover(
        output[:channels], early[:channels] + diffuse[:channels], cfg
    )
    if finite:
        output[1:] += diffuse[1:]
    return output
