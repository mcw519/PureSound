"""Room-averaged energy transport for an empty rectangular room."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.stats import qmc

from puresound.audio.rir.path_events.schema import NormalizedAdmittanceModel
from puresound.audio.rir.physics.propagation import atmospheric_absorption_db_per_m
from puresound.audio.rir.render.multiband_fdn import fdn_band_power_weights
from puresound.audio.rir.scene.schema import RoomSceneV2


_FACES = ("west", "east", "south", "north", "floor", "ceiling")


@dataclass(frozen=True)
class DirectionalDecay:
    """Room-averaged pressure power of each FDN band over time."""

    time_s: np.ndarray
    band_power: np.ndarray


def _reflection_power(cosine: np.ndarray, admittance: np.ndarray) -> np.ndarray:
    denominator = cosine + admittance
    ratio = np.divide(
        cosine - admittance, denominator, out=np.ones_like(admittance), where=denominator != 0,
    )
    return np.minimum(1.0, np.abs(ratio)**2)


def _diffuse_cosines(admittance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample the reciprocal diffuse lobe R(mu) * mu by Lambert rejection."""
    cosine = np.empty(admittance.size)
    pending = np.arange(cosine.size)
    twice_real = 2.0 * admittance.real
    magnitude_squared = admittance.real**2 + admittance.imag**2
    while pending.size > 1:
        cosine_squared = rng.random(pending.size)
        candidate = np.sqrt(cosine_squared)
        threshold = rng.random(pending.size)
        diagonal = cosine_squared + magnitude_squared[pending]
        cross = candidate * twice_real[pending]
        # Compare the proposal with R = (diagonal - cross) /
        # (diagonal + cross) without a complex division or square root.
        accepted = ((1 - threshold) * diagonal > (1 + threshold) * cross) | (diagonal == 0)
        cosine[pending[accepted]] = candidate[accepted]
        pending = pending[~accepted]
    if pending.size:
        # The last ray can spend many trials near an absorption maximum.
        # Draw in the same order without constructing one-element arrays.
        index = pending[0]
        real = float(twice_real[index])
        modulus = float(magnitude_squared[index])
        while True:
            cosine_squared = rng.random()
            candidate = math.sqrt(cosine_squared)
            threshold = rng.random()
            diagonal = cosine_squared + modulus
            cross = candidate * real
            if (1 - threshold) * diagonal > (1 + threshold) * cross or diagonal == 0:
                cosine[index] = candidate
                break
    return cosine


def trace_room_energy(
    dimensions: np.ndarray,
    source: np.ndarray,
    admittance: np.ndarray,
    scattering: np.ndarray,
    distances: np.ndarray,
    *,
    ray_power: int = 11,
    seed: int = 0,
) -> np.ndarray:
    """Estimate survival at each distance for isotropic broadband emission."""
    frequency_count = admittance.shape[1]
    ray_count = 2**ray_power
    vertical, azimuth = qmc.Sobol(2, scramble=True, seed=seed).random_base2(ray_power).T
    vertical = 2.0 * vertical - 1.0
    azimuth *= 2.0 * np.pi
    horizontal = np.sqrt(1.0 - vertical**2)
    unit = np.stack((horizontal * np.cos(azimuth), horizontal * np.sin(azimuth), vertical))
    directions = np.tile(unit, frequency_count)
    positions = np.broadcast_to(source[:, None], directions.shape).copy()
    frequencies = np.repeat(np.arange(frequency_count), ray_count)
    power = np.ones(directions.shape[1])
    survival = np.empty((frequency_count, distances.size))
    survival[:, 0] = 1.0
    rng = np.random.default_rng(seed)
    can_scatter = np.any(scattering > 0, axis=0)
    # Uniform distances are the production case. Leave arbitrary sample
    # grids on the general exact bin search.
    spacing = np.diff(distances)
    inverse_step = 0.0
    if spacing.size and spacing[0] > 0 and np.allclose(spacing, spacing[0], rtol=1e-12, atol=0):
        inverse_step = 1.0 / spacing[0]
    for start in range(0, distances.size - 1, 32):
        stop = min(start + 32, distances.size - 1)
        edges = distances[start + 1 : stop + 1]
        removed = np.zeros((frequency_count, len(edges)))
        positions, directions, power = _advance_rays(
            dimensions, admittance, scattering, edges, positions, directions,
            power, frequencies, distances[start], inverse_step, removed, rng,
        )
        band_powers = power.reshape(frequency_count, ray_count)
        remaining = band_powers.sum(axis=1)
        # Future absorption plus the survivors avoids cancelling large
        # numbers when reconstructing a quiet late tail.
        survival[:, start + 1 : stop + 1] = remaining[:, None] / ray_count
        survival[:, start + 1 : stop] += np.cumsum(removed[:, :0:-1], axis=1)[:, ::-1] / ray_count
        if stop == distances.size - 1:
            break

        for band, selected in _systematic_resample(band_powers, can_scatter, rng):
            block = slice(band * ray_count, (band + 1) * ray_count)
            positions[:, block] = positions[:, selected]
            directions[:, block] = directions[:, selected]
            power[block] = remaining[band] / ray_count
    return survival.T


def _systematic_resample(band_powers, can_scatter, rng):
    """Return each band to resample with the flat index every new ray copies.

    Systematic resampling is unbiased in expectation and preserves each
    frequency's total power exactly. Repeat only when the effective
    population is less than half the original ray count.
    """
    ray_count = band_powers.shape[1]
    remaining = band_powers.sum(axis=1)
    concentrated = remaining**2 < 0.5 * ray_count * np.sum(band_powers**2, axis=1)
    resampled = []
    for band in np.flatnonzero(can_scatter & concentrated):
        cumulative = np.cumsum(band_powers[band])
        levels = cumulative[-1] * (np.arange(ray_count) + rng.random()) / ray_count
        # (k + u) / N rounds to 1 for u within an ulp of 1. A level equal to
        # the total would select past the band's last ray, so hold every
        # level below it; side="right" then lands on a ray with power.
        levels = np.minimum(levels, np.nextafter(cumulative[-1], 0.0))
        resampled.append((band, band * ray_count + np.searchsorted(cumulative, levels, side="right")))
    return resampled


def _advance_rays(
    dimensions, admittance, scattering, edges, positions, directions, power,
    frequencies, initial_distance, inverse_step, removed, rng,
):
    """Advance to the slab end and accumulate the absorption at each wall hit."""
    arrived_positions = np.empty_like(positions)
    arrived_directions = np.empty_like(directions)
    arrived_power = np.empty_like(power)
    indices = np.arange(power.size)
    distance = np.full(power.size, initial_distance)
    while distance.size:
        travel = np.where(directions > 0.0, dimensions[:, None], 0.0)
        travel -= positions
        with np.errstate(divide="ignore", invalid="ignore"):
            travel /= directions
        travel[directions == 0.0] = np.inf
        # Three contiguous axes avoid copying the full table for an argmin
        # over its strided dimension. Keep the first axis when distances tie.
        y_first = travel[1] < travel[0]
        step = np.where(y_first, travel[1], travel[0])
        z_first = travel[2] < step
        step = np.where(z_first, travel[2], step)
        hit = distance + step
        active = np.flatnonzero(hit <= edges[-1])
        if not active.size:
            arrived_positions[:, indices] = positions + (edges[-1] - distance) * directions
            arrived_directions[:, indices] = directions
            arrived_power[indices] = power
            break

        waiting = np.flatnonzero(hit > edges[-1])
        destination = indices[waiting]
        parked_directions = np.take(directions, waiting, axis=1, mode="clip")
        arrived_positions[:, destination] = (
            np.take(positions, waiting, axis=1, mode="clip")
            + (edges[-1] - distance[waiting]) * parked_directions
        )
        arrived_directions[:, destination] = parked_directions
        arrived_power[destination] = power[waiting]
        indices = indices[active]
        directions = np.take(directions, active, axis=1, mode="clip")
        positions = np.take(positions, active, axis=1, mode="clip") + step[active] * directions
        distance = hit[active]
        axis = np.where(z_first[active], 2, y_first[active])
        frequencies = frequencies[active]
        power = power[active]
        rows = np.arange(len(axis))
        normal = directions[axis, rows]
        positive = normal > 0
        face = 2 * axis + positive
        y = admittance[face, frequencies]
        reflectivity = _reflection_power(abs(normal), y)
        absorbed = power * (1.0 - reflectivity)
        if inverse_step:
            # The uniform-grid estimate can straddle an edge by roundoff.
            # Use the stored edge and check the corrected bin once more.
            left = np.maximum(0.0, (distance - edges[0]) * inverse_step).astype(np.intp)
            sample = left + (distance > edges[left])
            sample += distance > edges[sample]
        else:
            sample = np.searchsorted(edges, distance, side="left")
        removed += np.bincount(
            frequencies * edges.size + sample, weights=absorbed, minlength=removed.size,
        ).reshape(removed.shape)
        power *= reflectivity

        positions[axis, rows] = np.where(positive, dimensions[axis], 0.0)
        np.clip(positions, 0, dimensions[:, None], out=positions)
        directions[axis, rows] = -normal
        diffuse = np.flatnonzero(rng.random(rows.size) < scattering[face, frequencies])
        diffuse_axis = axis[diffuse]
        cosine = _diffuse_cosines(y[diffuse], rng)
        radius = np.sqrt(1.0 - cosine**2)
        angle = rng.uniform(0, 2 * np.pi, cosine.size)
        directions[diffuse_axis, diffuse] = -np.sign(normal[diffuse]) * cosine
        directions[(diffuse_axis + 1) % 3, diffuse] = radius * np.cos(angle)
        directions[(diffuse_axis + 2) % 3, diffuse] = radius * np.sin(angle)

    np.clip(arrived_positions, 0.0, dimensions[:, None], out=arrived_positions)
    return arrived_positions, arrived_directions, arrived_power


def estimate_directional_decay(
    scene: RoomSceneV2,
    *,
    sample_rate: int,
    duration_s: float,
    centers_hz: tuple[float, ...],
    filter_order: int,
    minimum_center_hz: float = 0.0,
    source_index: int = 0,
    surface_models: Mapping[str, NormalizedAdmittanceModel],
    include_scattering: bool,
    air_absorption: bool,
) -> DirectionalDecay:
    """Integrate ray energy from one source with six face-specific materials.

    Wall hits use physical flight distances and incidence. A reflected packet
    retains its energy when it chooses a reciprocal diffuse outgoing direction
    instead of the specular direction. Frequencies use separate scattering histories.
    """
    dimensions = np.asarray(scene.room_dim, dtype=np.float64)
    air = scene.environment
    frequency = np.geomspace(62.5, 0.5 * sample_rate, 25)
    models = {surface.boundary: surface_models[surface.surface_id] for surface in scene.surfaces}
    admittance = np.array([
        [models[face].normalized_admittance(f) for f in frequency] for face in _FACES
    ])

    scattering = np.zeros_like(admittance.real)
    if include_scattering:
        materials = scene.effective_boundary_materials()
        scattering = np.array([
            [materials[face].scattering.at(f) for f in frequency] for face in _FACES
        ])
    step_s = 1e-3
    times = step_s * np.arange(int(np.ceil(duration_s / step_s)) + 1)
    survival = trace_room_energy(
        dimensions, np.asarray(scene.source_pos[source_index]), admittance, scattering,
        times * air.sound_speed_m_s,
    )
    if air_absorption:
        attenuation = atmospheric_absorption_db_per_m(
            frequency, temperature_c=air.temperature_c,
            relative_humidity_percent=air.relative_humidity_percent, pressure_pa=air.pressure_pa,
        )
        survival *= np.exp(
            -np.log(10) / 10 * times[:, None] * air.sound_speed_m_s * attenuation
        )

    bins, band_weights = fdn_band_power_weights(sample_rate, centers_hz, filter_order)
    # Integrate the piecewise-linear spectrum into the FDN partition once.
    basis = np.array([np.interp(bins, frequency, row) for row in np.eye(frequency.size)])
    integrated_weights = band_weights @ basis.T
    integrated_weights[np.asarray(centers_hz) < minimum_center_hz] = 0.0
    # Normalization for an isotropic impulse with pressure 1/r. The
    # spherical image density cancels the r^-2 pressure power spread.
    initial_power = 4 * np.pi * air.sound_speed_m_s / (np.prod(dimensions) * sample_rate)
    return DirectionalDecay(times, initial_power * (survival @ integrated_weights.T))


def apply_directional_decay(
    diffuse: np.ndarray,
    fdn_bands: Mapping[float, np.ndarray],
    decay: DirectionalDecay,
    *,
    sample_rate: int,
    transition_start: int,
    transition_end: int,
    mixing_time_s: float,
    band_gains: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Shape each FDN band to the transported power after the transition."""
    # The late crossfade weight is one at and after its endpoint.
    bands = np.asarray(band_gains, dtype=np.float64)[:, None] * np.stack(
        list(fdn_bands.values())
    )[:, transition_end:]
    width = max(1, round(mixing_time_s * sample_rate))
    blocks = np.array_split(bands, 1 + (bands.shape[1] - 1) // width, axis=-1)
    lengths = np.array([block.shape[1] for block in blocks])
    centers = np.cumsum(lengths) - (lengths + 1) / 2
    block_power = np.stack([np.mean(block**2, axis=-1) for block in blocks], axis=-1)
    offset = np.arange(bands.shape[1])
    tiny = np.finfo(np.float64).tiny
    # An exponential decay is linear in log power between block centers.
    log_carrier = np.array([
        np.interp(offset, centers, np.log(np.maximum(row, tiny))) for row in block_power
    ])
    wanted = np.array([
        np.interp((transition_end + offset) / sample_rate, decay.time_s, power)
        for power in decay.band_power.T
    ])
    fraction = np.clip(offset / max(1, transition_end - transition_start), 0.0, 1.0)
    ramp = np.sin(0.5 * np.pi * fraction) ** 2
    # Blend in decibels from the energy-matched FDN to the transported level.
    active = np.any(decay.band_power > 0, axis=0) & np.any(bands != 0, axis=1)
    log_ratio = np.log(np.maximum(wanted, tiny)) - log_carrier
    gain = np.exp(np.where(active[:, None], 0.5 * ramp * log_ratio, 0.0))
    correction = np.sum(bands * (gain - 1.0), axis=0)
    if not np.any(correction):
        return diffuse, 0.0

    # Time-dependent gains and overlapping FDN bands can both leak through
    # the lower edge. Project only the correction and restore its onset taper.
    first_center = next(center for center, enabled in zip(fdn_bands, active) if enabled)
    cutoff = first_center / np.sqrt(2.0)
    width = min(0.25 * cutoff, 1.0 / mixing_time_s)
    fft_size = next_fast_len(2 * correction.size)
    frequency = rfftfreq(fft_size, 1.0 / sample_rate)
    phase = np.clip((frequency - cutoff + width) / (2 * width), 0.0, 1.0)
    highpass = 0.5 * (1.0 - np.cos(np.pi * phase))
    correction = irfft(rfft(correction, n=fft_size) * highpass, n=fft_size)[: correction.size]
    adjusted = diffuse.copy()
    adjusted[transition_end + 1:] += (ramp * correction)[1:]
    return adjusted, float(20 * np.log10(gain.max()))
