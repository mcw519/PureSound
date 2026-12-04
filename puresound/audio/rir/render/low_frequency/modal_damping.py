"""Per-mode damping derived from frequency-dependent surface materials.

Shared by the pytARD and analytic modal backends. Neither loss law is
validated against measured modal decay.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from puresound.audio.rir.contracts import (
    HybridRIRConfig,
    RIRAlgorithm,
    validate_rir_algorithm,
)
from puresound.audio.rir.scene.schema import RoomSceneV2


def _spectrum_values_at(
    spectrum: Any,
    frequencies_hz: np.ndarray,
) -> np.ndarray:
    centers = np.asarray(spectrum.center_frequencies_hz, dtype=np.float64)
    values = np.asarray(spectrum.values, dtype=np.float64)
    safe_frequency = np.maximum(np.asarray(frequencies_hz, dtype=np.float64), centers[0])
    return np.interp(
        np.log2(safe_frequency),
        np.log2(centers),
        values,
        left=float(values[0]),
        right=float(values[-1]),
    )


def material_modal_decay_rates(
    scene: RoomSceneV2,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    omega_rad_s: np.ndarray,
    sound_speed: float,
    loss_scale: float = 1.0,
    *,
    rir_algorithm: RIRAlgorithm = "legacy",
) -> np.ndarray:
    """Return modal amplitude decay rates from the wall losses.

    For the rigid-wall cosine eigenfunctions, the volume norm along one axis is
    ``L`` for index zero and ``L/2`` otherwise. The surface-to-volume
    participation of each opposing wall pair is ``(loss_minus + loss_plus) /
    norm``. For a mode with all three indices positive, this is twice the
    room's equivalent loss area per unit volume.

    The legacy renderer uses that participation, so an index of zero halves
    the loss of its wall pair. v2 gives every mode the participation of a mode
    with three positive indices: the diffuse Sabine rate ``c A / (8 V)`` at
    the mode's frequency, with absorption and outward transmission both
    counted as wall loss. The halved loss belongs to an empty room with
    uniform walls; the scenes are furnished, and the late field above the
    crossover decays at the same Sabine rate.
    """
    validate_rir_algorithm(rir_algorithm)
    if loss_scale < 0.0:
        raise ValueError("material modal loss scale cannot be negative")
    effective = scene.effective_boundary_materials()
    frequency_hz = np.asarray(omega_rad_s, dtype=np.float64) / (2.0 * math.pi)
    surface_loss = {
        boundary: _spectrum_values_at(material.absorption, frequency_hz)
        for boundary, material in effective.items()
    }
    if rir_algorithm == "v2":
        for boundary, material in effective.items():
            surface_loss[boundary] = np.minimum(
                surface_loss[boundary] + _spectrum_values_at(material.transmission, frequency_hz),
                1.0,
            )
    lx, ly, lz = (float(value) for value in scene.room_dim)
    grazing = rir_algorithm == "legacy"
    norm_x = np.where(grazing & (np.asarray(nx) == 0), lx, 0.5 * lx)
    norm_y = np.where(grazing & (np.asarray(ny) == 0), ly, 0.5 * ly)
    norm_z = np.where(grazing & (np.asarray(nz) == 0), lz, 0.5 * lz)
    participation = (
        (surface_loss["west"] + surface_loss["east"]) / norm_x
        + (surface_loss["south"] + surface_loss["north"]) / norm_y
        + (surface_loss["floor"] + surface_loss["ceiling"]) / norm_z
    )
    gamma = (
        float(loss_scale)
        * float(sound_speed)
        * np.maximum(participation, 0.0)
        / (8.0 if rir_algorithm == "legacy" else 16.0)
    )
    # Cap the decay below omega so the modal recurrence stays underdamped.
    # Very low/DC modes are outside the propagating acoustic range and receive
    # no damping here.
    omega = np.asarray(omega_rad_s, dtype=np.float64)
    gamma = np.minimum(gamma, 0.95 * np.maximum(omega, 0.0))
    gamma = np.where(omega <= 1e-7, 0.0, gamma)
    return np.asarray(gamma, dtype=np.float64)


def material_modal_damping_metadata(
    scene: RoomSceneV2,
    config: HybridRIRConfig,
    max_mode_index: int = 16,
    max_modes: int = 128,
    loss_scale: float = 1.0,
) -> dict[str, Any]:
    """Summarize the material-derived low-frequency modal decay distribution."""
    model = (
        "surface_participation_sabine"
        if config.rir_algorithm == "legacy"
        else "diffuse_sabine"
    )
    indices: list[tuple[int, int, int]] = []
    frequencies: list[float] = []
    room = np.asarray(scene.room_dim, dtype=np.float64)
    c = float(config.sound_speed)
    for nx in range(max_mode_index + 1):
        for ny in range(max_mode_index + 1):
            for nz in range(max_mode_index + 1):
                if nx == ny == nz == 0:
                    continue
                frequency = 0.5 * c * math.sqrt(
                    (nx / room[0]) ** 2
                    + (ny / room[1]) ** 2
                    + (nz / room[2]) ** 2
                )
                if config.low_fmin_hz <= frequency <= config.low_fmax_hz:
                    indices.append((nx, ny, nz))
                    frequencies.append(float(frequency))
    order = np.argsort(np.asarray(frequencies, dtype=np.float64))[:max_modes]
    indices = [indices[int(index)] for index in order]
    frequencies_array = np.asarray(
        [frequencies[int(index)] for index in order], dtype=np.float64
    )
    if not indices:
        return {
            "model": model,
            "material_modal_loss_scale": float(loss_scale),
            "mode_count": 0,
            "modes": [],
        }
    nx = np.asarray([index[0] for index in indices], dtype=np.int64)
    ny = np.asarray([index[1] for index in indices], dtype=np.int64)
    nz = np.asarray([index[2] for index in indices], dtype=np.int64)
    omega = 2.0 * math.pi * frequencies_array
    gamma = material_modal_decay_rates(
        scene,
        nx,
        ny,
        nz,
        omega,
        c,
        loss_scale=loss_scale,
        rir_algorithm=config.rir_algorithm,
    )
    rt60 = math.log(1000.0) / np.maximum(gamma, 1e-12)
    quality_factor = omega / np.maximum(2.0 * gamma, 1e-12)
    modes = [
        {
            "indices": [int(nx[i]), int(ny[i]), int(nz[i])],
            "frequency_hz": float(frequencies_array[i]),
            "amplitude_decay_rate_per_s": float(gamma[i]),
            "rt60_s": float(rt60[i]),
            "quality_factor": float(quality_factor[i]),
        }
        for i in range(len(indices))
    ]
    return {
        "model": model,
        "material_modal_loss_scale": float(loss_scale),
        "mode_count": len(modes),
        "global_rt60_envelope_applied": False,
        "rt60_s": {
            "minimum": float(np.min(rt60)),
            "median": float(np.median(rt60)),
            "maximum": float(np.max(rt60)),
        },
        "quality_factor": {
            "minimum": float(np.min(quality_factor)),
            "median": float(np.median(quality_factor)),
            "maximum": float(np.max(quality_factor)),
        },
        "modes": modes,
    }


__all__ = ["material_modal_damping_metadata", "material_modal_decay_rates"]
