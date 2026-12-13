"""Frequency-resolved early reflection partition and stable branch phases."""

from functools import lru_cache

import numpy as np
from scipy.signal import lfilter

from .schema import PathBandGain

SCATTER_MODEL = "puresound.spectral_surface.v1"


def surface_profiles(scene):
    """Diffuse fraction of *reflected* power, including area patches."""
    profiles = {}
    for wall in scene.surfaces:
        parts = [(p.area_fraction, scene.materials[p.material_id]) for p in wall.patches]
        parts.append((1 - sum(w for w, _ in parts), scene.materials[wall.material_id]))
        knots = sorted({
            f for _, material in parts
            for spectrum in (material.absorption, material.transmission, material.scattering)
            for f in spectrum.center_frequencies_hz
        })
        grid = [float(f) for a, b in zip(knots, knots[1:]) for f in np.geomspace(a, b, 12, endpoint=False)]
        grid.append(knots[-1])
        diffuse = np.zeros(len(grid))
        reflected = np.zeros(len(grid))
        for area, material in parts:
            if area <= 0:
                continue
            power = np.full(len(grid), area, dtype=float)
            def sample(spectrum):
                return np.interp(np.log2(grid), np.log2(spectrum.center_frequencies_hz), spectrum.values)
            power *= np.maximum(0, 1 - sample(material.absorption) - sample(material.transmission))
            reflected += power
            diffuse += power * sample(material.scattering)
        share = np.divide(diffuse, reflected, out=np.zeros_like(diffuse), where=reflected > 0)
        profiles[wall.surface_id] = (tuple(grid), tuple(np.clip(share, 0, 1)))
    return profiles


@lru_cache(maxsize=256)
def partition(profiles, diffuse=False):
    """Factor power as a scalar mean and a relative pressure spectrum.

    The scalar mean avoids division by a null at any one reference frequency.
    Each higher-order encounter retains its own specular share.
    """
    grid = sorted({f for frequencies, _ in profiles for f in frequencies})
    power = np.ones(len(grid))
    for frequencies, values in profiles:
        share = np.interp(np.log2(grid), np.log2(frequencies), values)
        power *= share if diffuse else 1 - share
    mean = float(power.mean())
    if mean == 0 or np.all(power == power[0]):
        return float(power[0]), None
    return mean, PathBandGain(grid, np.sqrt(power / mean).tolist(), SCATTER_MODEL)


@lru_cache(maxsize=64)
def _phase_kernel(branch, rate):
    # H(z) = (a + z^-m)/(1 + a z^-m) has unit magnitude for real |a| < 1.
    # Keep the same causal phase response as a branch moves between poses.
    delay = max(1, round(rate * (0.00043 + 0.00091 * ((branch * 0.61803398875) % 1))))
    a = 0.38 if branch % 2 else -0.38
    b = np.zeros(delay + 1)
    b[0], b[-1] = a, 1
    impulse = np.zeros(16 * delay + 1)
    impulse[0] = 1
    return lfilter(b, b[::-1], impulse)


def scatter_phase(response, event_id, sample_rate):
    branch = int(event_id.split(":scatter:")[-1].split(":")[0])
    return np.convolve(response, _phase_kernel(branch, sample_rate))
