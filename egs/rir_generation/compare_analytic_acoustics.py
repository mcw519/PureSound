#!/usr/bin/env python
"""Score the moving-source renderer's direct path against analytic references.

This complements ``compare_bank_acoustics.py`` with a comparison that needs no
measured data: ``legacy`` and ``v2`` render a multitone with direct sound only
(``max_order=0``, no late reverb) through ``render_dynamic_scene``, and
``puresound.audio.rir.validation`` scores the result against its closed form.

* Moving source: a source walking at 1 m/s straight towards the microphone,
  scored against the reference with the renderer's own air absorption (none
  for ``legacy``): best lag, SNR, and per-tone envelope ripple.
* Static source: level error per tone against ``1/r`` and ISO 9613-1 at
  distances whose delays have different fractional parts.

Usage:
  uv run python egs/rir_generation/compare_analytic_acoustics.py \\
      --output egs/rir_generation/exp/analytic_acoustics.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.audio.rir.scene.dynamic import DynamicRenderSettings, DynamicSource, MotionKeyframe
from puresound.audio.rir.scene.world_presets import world_preset
from puresound.audio.rir.validation import (
    DirectSoundCase,
    Multitone,
    score_moving_source,
    static_gain_error_db,
)

ALGORITHMS = ("legacy", "v2")
SCENE = world_preset("approach")
MICROPHONE = tuple(SCENE.room.receivers[0].pose.position_m)
TAIL_S = 0.15

MOVING_TONES = Multitone((1000.0, 4000.0, 5500.0, 7000.0), 0.2)
MOVING_SECONDS = 4.0
MOVING_WINDOW_S = (0.3, 3.3)
# (time, distance in front of the microphone): 4 m to 0.5 m at 1 m/s.
APPROACH = ((0.0, 4.0), (3.5, 0.5))

STATIC_TONES = Multitone((1000.0, 4000.0, 6000.0, 7000.0), 0.2)
STATIC_SECONDS = 1.0
STATIC_WINDOW_S = (0.3, 0.8)
STATIC_DISTANCES_M = (3.37, 4.0, 4.01)


def make_source(track: tuple[tuple[float, float], ...]) -> DynamicSource:
    x, y, z = MICROPHONE
    keyframes = tuple(MotionKeyframe(t, (x + d, y, z)) for t, d in track)
    return DynamicSource("speaker-a", "tones", keyframes)


def render(
    source: DynamicSource,
    tones: Multitone,
    seconds: float,
    algorithm: str,
    air_absorption: bool = True,
) -> np.ndarray:
    transducer = replace(SCENE.room.sources[0], directivity_id="omnidirectional")
    spec = replace(
        SCENE,
        room=replace(SCENE.room, sources=[transducer]),
        sources=(source,),
        duration_s=seconds + TAIL_S,
        max_order=0,
        late_reverb=False,
        rir_algorithm=algorithm,
        render_settings=DynamicRenderSettings(air_absorption=air_absorption),
    )
    sample_rate = spec.sample_rate
    dry = tones(np.arange(round(seconds * sample_rate)) / sample_rate)
    result = render_dynamic_scene(spec, {source.asset_id: dry})
    return result.stems[source.source_id] / result.metadata["input_gain"]


def row(label: str, *cells: object) -> str:
    return f"{label:<10}" + "".join(f"{cell!s:>9}" for cell in cells)


def ripple_cell(tones) -> str:
    ripples = [tone.envelope_ripple_db for tone in tones if tone.envelope_ripple_db is not None]
    return f"{max(ripples):.3f}" if ripples else "N/A"


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output", type=Path, help="Also write the scores as JSON (non-finite values become null)."
    )
    args = parser.parse_args()
    sample_rate = SCENE.sample_rate
    environment = SCENE.room.environment

    moving_source = make_source(APPROACH)
    moving, rendered = {}, {}
    for algorithm in ALGORITHMS:
        rendered[algorithm] = render(moving_source, MOVING_TONES, MOVING_SECONDS, algorithm)
        case = DirectSoundCase(
            MOVING_TONES, moving_source, MICROPHONE, environment, air_absorption=algorithm == "v2"
        )
        moving[algorithm] = score_moving_source(
            rendered[algorithm],
            case,
            sample_rate=sample_rate,
            window_s=MOVING_WINDOW_S,
            max_lag_samples=8,
        )
    v2_without_air = render(moving_source, MOVING_TONES, MOVING_SECONDS, "v2", air_absorption=False)

    static = {algorithm: {} for algorithm in ALGORITHMS}
    for distance in STATIC_DISTANCES_M:
        source = make_source(((0.0, distance),))
        case = DirectSoundCase(STATIC_TONES, source, MICROPHONE, environment, air_absorption=True)
        for algorithm in ALGORITHMS:
            signal = render(source, STATIC_TONES, STATIC_SECONDS, algorithm)
            static[algorithm][distance] = static_gain_error_db(
                signal, case, sample_rate=sample_rate, window_s=STATIC_WINDOW_S
            )

    print("Moving source, 1 m/s approach: SNR (dB) against the analytic direct sound")
    print(row("algorithm", "lag", "overall", *map(int, MOVING_TONES.frequencies_hz), "ripple"))
    for algorithm, score in moving.items():
        snrs = [f"{snr:.1f}" for snr in (score.snr_db, *(tone.snr_db for tone in score.tones))]
        print(row(algorithm, f"{score.lag_samples:.3f}", *snrs, ripple_cell(score.tones)))
    difference = np.max(np.abs(rendered["legacy"] - v2_without_air))
    print(f"max |legacy - v2 without air absorption| = {difference:.3g}")

    print("\nStatic source: level error (dB) against 1/r x ISO 9613-1")
    print(row("algorithm", "distance", "delay", *map(int, STATIC_TONES.frequencies_hz)))
    for algorithm, errors in static.items():
        for distance, error in errors.items():
            delay = distance / environment.sound_speed_m_s * sample_rate
            print(row(algorithm, f"{distance:.2f}", f"{delay:.2f}", *(f"{e:.2f}" for e in error)))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "moving": {algorithm: asdict(score) for algorithm, score in moving.items()},
            "legacy_vs_v2_without_air_max_abs": float(difference),
            "static_error_db": {
                algorithm: {str(d): error.tolist() for d, error in errors.items()}
                for algorithm, errors in static.items()
            },
        }
        args.output.write_text(
            json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
