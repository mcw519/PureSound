"""Build the six procedural Acoustic World noise clips shipped with PureSound.

Run with `uv run python -m tools.build_world_noise_samples`.
Every clip is made with a fixed seed and uses the pipeline sample format.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from tools.build_pipeline_samples import RATE, SECONDS, TARGET, at_level

Clip = np.ndarray


def band_noise(rng: np.random.Generator, time: Clip, low: float, high: float) -> Clip:
    """Unit-RMS noise between two frequencies."""
    sos = butter(2, (low, high), btype="bandpass", fs=RATE, output="sos")
    noise = sosfilt(sos, rng.standard_normal(len(time) + 512))[512:]
    return noise / np.sqrt(np.mean(noise**2))


def strike(
    time: Clip, frequency: float, decay: float, modes: tuple[tuple[float, float], ...]
) -> Clip:
    """Damped modes with a short attack to avoid a discontinuity."""
    tone = sum(amplitude * np.sin(2 * np.pi * frequency * ratio * time) for ratio, amplitude in modes)
    return tone * np.exp(-time / decay) * np.minimum(1, time / 0.0015)


def add_event(out: Clip, at: float, event: Clip) -> None:
    first = int(at * RATE)
    count = min(len(event), len(out) - first)
    if count > 0:
        out[first : first + count] += event[:count]


def rain(rng: np.random.Generator, time: Clip) -> Clip:
    wash = (0.35 + 0.11 * np.sin(2 * np.pi * 0.36 * time)) * band_noise(rng, time, 480, 4700)
    drop_time = time[: int(0.040 * RATE)]
    drops = (0.015, ((1.0, 0.75), (1.62, 0.22)))
    for at in rng.uniform(0, SECONDS, 190):
        tap = strike(drop_time, rng.uniform(900, 3400), *drops)
        add_event(wash, at, rng.uniform(0.08, 0.65) * tap)
    return wash


def keyboard(rng: np.random.Generator, time: Clip) -> Clip:
    out = 0.018 * band_noise(rng, time, 180, 4800)
    tap_time = time[: int(0.060 * RATE)]
    for phrase_start, presses in ((0.19, 9), (2.04, 7), (3.65, 7)):
        at = phrase_start
        for press in range(presses):
            frequency = rng.uniform(470, 880) if press < presses - 1 else rng.uniform(230, 340)
            body = strike(tap_time, frequency, 0.012, ((1.0, 0.4), (2.81, 0.22), (4.91, 0.12)))
            snap = 0.23 * band_noise(rng, tap_time, 1400, 6400) * np.exp(-tap_time / 0.004)
            force = rng.uniform(0.55, 1.2)
            add_event(out, at, force * (body + snap))
            add_event(out, at + rng.uniform(0.040, 0.076), 0.26 * force * (body + snap))
            at += rng.uniform(0.079, 0.174)
    return out


def traffic(rng: np.random.Generator, time: Clip) -> Clip:
    out = 0.16 * band_noise(rng, time, 60, 380)
    for centre, width, fundamental in ((1.3, 0.51, 69), (3.75, 0.65, 98)):
        passing = time - centre
        envelope = np.exp(-0.5 * (passing / width) ** 2)
        doppler = 1 - 0.17 * np.tanh(passing / 0.32)
        phase = 2 * np.pi * np.cumsum(fundamental * doppler) / RATE
        engine = sum(np.sin(harmonic * phase) / harmonic for harmonic in (1, 2, 3, 5))
        tires = band_noise(rng, time, 200, 1800)
        out += envelope * (0.35 * engine + 0.31 * tires)
    return out


def cafe_dishes(rng: np.random.Generator, time: Clip) -> Clip:
    out = 0.027 * band_noise(rng, time, 210, 3300)
    tap_time = time[: int(0.37 * RATE)]
    for start, strikes in ((0.13, 4), (1.67, 4), (3.31, 6)):
        at = start
        for _ in range(strikes):
            modes = ((1.0, 0.65), (1.51, 0.44), (2.39, 0.36), (3.78, 0.18))
            clink = strike(tap_time, rng.uniform(850, 1560), rng.uniform(0.031, 0.074), modes)
            contact = 0.16 * band_noise(rng, tap_time, 1600, 6800) * np.exp(-tap_time / 0.009)
            add_event(out, at, rng.uniform(0.35, 1.1) * (clink + contact))
            at += rng.uniform(0.09, 0.27)
    return out


def phone_ring(rng: np.random.Generator, time: Clip) -> Clip:
    out = 0.012 * band_noise(rng, time, 300, 4400)
    ring_time = time[: int(0.46 * RATE)]
    for pair, frequency in ((0.28, 740), (2.75, 880)):
        ring = sum(weight * np.sin(2 * np.pi * frequency * ratio * ring_time)
                   for ratio, weight in ((1, 0.66), (1.5, 0.34), (2, 0.14), (3, 0.055)))
        tremolo = 0.76 + 0.24 * np.cos(2 * np.pi * 18 * ring_time)
        ramp = np.clip(np.minimum(ring_time / 0.012, (ring_time[-1] - ring_time) / 0.04), 0, 1)
        for offset in (0, 0.56):
            add_event(out, pair + offset, ring * tremolo * ramp)
    return out


def footsteps(rng: np.random.Generator, time: Clip) -> Clip:
    out = 0.018 * band_noise(rng, time, 90, 1200)
    step_time = time[: int(0.24 * RATE)]
    for idx, at in enumerate((0.29, 0.86, 1.41, 2.00, 2.52, 3.09, 3.61, 4.19)):
        thump = strike(step_time, rng.uniform(59, 86), 0.045, ((1, 0.92), (1.83, 0.28)))
        tread = 0.22 * band_noise(rng, step_time, 240, 2800) * np.exp(-step_time / 0.032)
        strength = rng.uniform(0.74, 1.08) * (0.54 + 0.46 * np.sin(np.pi * idx / 7))
        add_event(out, at, strength * (thump + tread))
        add_event(out, at + rng.uniform(0.047, 0.083), 0.44 * strength * (thump + tread))
    return out


SAMPLES: tuple[tuple[str, int, Callable[[np.random.Generator, Clip], Clip]], ...] = (
    ("rain", 762, rain),
    ("keyboard", 831, keyboard),
    ("traffic", 942, traffic),
    ("cafe-dishes", 219, cafe_dishes),
    ("phone-ring", 570, phone_ring),
    ("footsteps", 485, footsteps),
)


def main() -> None:
    folder = TARGET / "noise"
    folder.mkdir(parents=True, exist_ok=True)
    time = np.arange(int(SECONDS * RATE)) / RATE
    edge = np.maximum(0, np.minimum(time, time[-1] - time))
    fade = np.minimum(1, edge / 0.015)
    for name, seed, synthesize in SAMPLES:
        audio = synthesize(np.random.default_rng(seed), time)
        audio = at_level((audio - np.mean(audio)) * fade) * (fade > 0)
        sf.write(folder / f"{name}.wav", audio, RATE, subtype="PCM_16")


if __name__ == "__main__":
    main()
