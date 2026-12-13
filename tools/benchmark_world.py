"""Capture or compare a deterministic Acoustic World render. See tools/README.md."""

import argparse
import cProfile
from dataclasses import replace
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import numpy as np
import scipy

from puresound.audio.rir.render import dynamic
from puresound.audio.rir.scene.world_presets import world_preset
from puresound.audio.rir.scene.dynamic import DynamicSceneSpec

SCENES = ("static", "approach", "turn", "occlusion", "busy")
ATOL = 1e-6
RTOL = 1e-5


def fixture(name, algorithm):
    seed = 42
    spec = world_preset("turn" if name == "static" else name, duration_s=4, seed=seed)
    if name == "static":
        src = spec.sources[0]
        spec = replace(
            spec,
            sources=(replace(src, keyframes=src.keyframes[:1]),),
            room=replace(spec.room, sources=spec.room.sources[:1]),
        )
    spec = replace(spec, rir_algorithm=algorithm)
    rng = np.random.default_rng(seed)
    assets = {
        src.asset_id: rng.normal(
            0, 0.05, int(spec.sample_rate * spec.duration_s)
        ).astype(np.float32)
        for src in spec.sources
    }
    return spec, assets


def benchmark(spec, assets, repeats):
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        result = dynamic.render_dynamic_scene(spec, assets)
        elapsed.append(perf_counter() - start)
        if len(elapsed) < repeats:
            del result
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    seconds = float(np.median(elapsed))
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "renderer": result.metadata["renderer"],
        "scene": spec.to_dict(),
        "assets": result.metadata["asset_hashes"],
        "elapsed_s": elapsed,
        "median_s": seconds,
        "rtf": seconds / spec.duration_s,
        "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
    }
    # Inclusive times from a separate pass. Nested calls may overlap.
    profile = cProfile.Profile()
    profile.runcall(dynamic.render_dynamic_scene, spec, assets)
    stats = {entry.code: entry.totaltime for entry in profile.getstats()}
    functions = {
        "geometry": dynamic._RenderContext.events_at,
        "path_events": dynamic.render_path_events,
        "fdn_coupling": dynamic.couple_path_event_rir_with_fdn,
        "fft_convolution": dynamic.fftconvolve,
        "segment_filter": dynamic._SegmentFilter.apply,
    }
    report["profile_cumulative_s"] = {
        k: stats.get(f.__code__, 0.0) for k, f in functions.items()
    }
    audio = result.audio()
    if not all(np.isfinite(x).all() for x in audio.values()):
        raise ValueError("non-finite render")
    # Normalize tuples and numeric map keys for comparisons with stored JSON.
    return json.loads(json.dumps(report, allow_nan=False)), audio


def compare(path, report, audio):
    with np.load(path, allow_pickle=False) as baseline:
        old = json.loads(baseline["report"].item())
        # Replay schema defaults for older baselines before comparing inputs.
        old["scene"] = json.loads(json.dumps(
            DynamicSceneSpec.from_dict(old["scene"]).to_dict(), allow_nan=False
        ))
        if any(old[key] != report[key] for key in ("scene", "assets")):
            raise ValueError("scene or source inputs differ")
        if set(baseline.files) != set(audio) | {"report"}:
            raise ValueError("audio tracks differ")
        errors = {}
        for name, samples in audio.items():
            ref = baseline[name]
            if ref.shape != samples.shape or not np.isfinite(ref).all():
                raise ValueError(f"invalid reference or shape mismatch: {name}")
            delta = samples.astype(np.float64) - ref
            errors[name] = {
                "max_abs": float(np.max(np.abs(delta))),
                "rmse": float(np.sqrt(np.mean(delta**2))),
                "passed": bool(np.allclose(samples, ref, atol=ATOL, rtol=RTOL)),
            }
    return {
        "tracks": errors,
        "passed": all(v["passed"] for v in errors.values()),
        "baseline": {
            k: old[k]
            for k in (
                "platform",
                "python",
                "numpy",
                "scipy",
                "renderer",
                "elapsed_s",
                "profile_cumulative_s",
            )
        },
        "change": {
            k: report[k] - old[k] for k in ("median_s", "rtf", "peak_rss_bytes")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("--algorithm", choices=("legacy", "v2"), default="legacy")
    parser.add_argument("--repeats", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", type=Path)
    mode.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    report, audio = benchmark(*fixture(args.scene, args.algorithm), args.repeats)
    if args.save:
        with args.save.open("xb") as output:
            np.savez(output, report=json.dumps(report), **audio)
    if args.compare:
        report["comparison"] = compare(args.compare, report, audio)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(bool(args.compare and not report["comparison"]["passed"]))


if __name__ == "__main__":
    sys.exit(main())
