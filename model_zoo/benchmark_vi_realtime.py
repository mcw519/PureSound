"""Compare portable and native VI with one 160-sample packet every 10 ms."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from puresound.inference import ModelZoo, load_model  # noqa: E402
from puresound.inference.benchmark import machine_info  # noqa: E402

SAMPLE = ROOT / "puresound/web/static/samples/near-and-far.wav"
HOP_SAMPLES = 160
HOP_SECONDS = 0.01
WARMUP_HOPS = 40


def measure(stream, packets, *, paced, diagnostics=None):
    stream.reset()
    using_pcm = stream.native_vi_pcm_enabled
    chunks, timings = [], []
    start = time.perf_counter_ns()
    interval_ns = round(HOP_SECONDS * 1e9)
    for index, packet in enumerate(packets):
        release = start + index * interval_ns
        if paced:
            remaining = release - time.perf_counter_ns()
            if remaining > 0:
                time.sleep(remaining / 1e9)
        cpu_start = time.thread_time_ns()
        tick = time.perf_counter_ns()
        output = stream.process_samples(packet)
        done = time.perf_counter_ns()
        cpu_ms = (time.thread_time_ns() - cpu_start) / 1e6
        elapsed_ms = (done - tick) / 1e6
        if index >= WARMUP_HOPS and output.size:
            timings.append(elapsed_ms)
            if diagnostics is not None:
                diagnostics.append((
                    index,
                    elapsed_ms,
                    cpu_ms,
                    (tick - release) / 1e6 if paced else None,
                ))
        chunks.append(output)
    counts = [chunk.size for chunk in chunks]
    chunks.append(stream.flush())
    if stream.frame_block_hops:
        raise AssertionError("a 10 ms stream must run only single-hop graphs")
    if using_pcm and not stream.native_vi_pcm_enabled:
        raise AssertionError("the PCM path fell back during a single-hop trial")
    return timings, counts, np.concatenate(chunks)


def summary(timings):
    median, p95, p99 = np.percentile(timings, [50, 95, 99])
    return {
        "timed_hops": len(timings),
        "median_ms": float(median),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "over_10_ms": sum(ms > 10.0 for ms in timings),
    }


def timing_diagnostics(events, *, paced):
    wake = [row[3] for row in events] if paced else []
    return {
        "caller_cpu_median_ms": float(np.median([row[2] for row in events])),
        "wake_lateness_p95_ms": float(np.percentile(wake, 95)) if paced else None,
        "past_scheduled_deadline": sum(row[1] + row[3] > 10.0 for row in events) if paced else None,
        "over_10_ms_events": [
            {"packet": index, "wall_ms": wall, "caller_cpu_ms": cpu, "wake_lateness_ms": late}
            for index, wall, cpu, late in events if wall > 10.0
        ],
    }


def benchmark(library, repeats, *, paced=True, model_id=None, reference_library=None, seconds=None, sample=None):
    zoo = ModelZoo.default()
    sample = Path(sample or SAMPLE).resolve()
    samples, rate = sf.read(sample, dtype="float32")
    if rate != 16000 or samples.ndim != 1 or len(samples) % HOP_SAMPLES:
        raise ValueError("the benchmark requires mono 16 kHz audio with whole 160-sample hops")
    if seconds is not None:
        if not math.isfinite(seconds) or seconds <= WARMUP_HOPS * HOP_SECONDS:
            raise ValueError("the benchmark duration must be finite and longer than the warm-up")
        samples = np.resize(samples, round(seconds / HOP_SECONDS) * HOP_SAMPLES)
    packets = samples.reshape(-1, HOP_SAMPLES)
    if len(packets) <= WARMUP_HOPS:
        raise ValueError("the benchmark needs more packets than its warm-up")
    models = [zoo.get(model_id)] if model_id else zoo.list(task="voice_isolation")
    if any(model.task != "voice_isolation" for model in models):
        raise ValueError("the live benchmark requires a VI model")
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": machine_info(),
        "provider": "CPUExecutionProvider",
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "sample": str(sample.relative_to(ROOT) if sample.is_relative_to(ROOT) else sample),
        "sample_sha256": hashlib.sha256(sample.read_bytes()).hexdigest(),
        "sample_seconds": len(samples) / rate,
        "packet_samples": HOP_SAMPLES,
        "packet_interval_ms": HOP_SECONDS * 1000 if paced else None,
        "warmup_hops_excluded": WARMUP_HOPS,
        "repeats": repeats,
        "timing": "One stream at a time. Rotated backend order. Absolute release schedule; timings exclude sleep.",
        "models": {},
    }
    if reference_library is not None:
        report["reference_library_sha256"] = hashlib.sha256(reference_library.read_bytes()).hexdigest()
    key = "PURESOUND_VI_FRAME_LIBRARY"
    previous = os.environ.get(key)
    try:
        for model in models:
            os.environ.pop(key, None)
            portable = load_model(model.id, provider="cpu", zoo=zoo).open_stream()
            os.environ[key] = str(library)
            native = load_model(model.id, provider="cpu", zoo=zoo).open_stream()
            if not native.native_vi_frame_enabled:
                raise RuntimeError(f"native VI frame did not load for {model.id}")
            streams = {"portable": portable, "native": native}
            if reference_library is not None:
                os.environ[key] = str(reference_library)
                reference = load_model(model.id, provider="cpu", zoo=zoo).open_stream()
                if not reference.native_vi_frame_enabled:
                    raise RuntimeError(f"reference VI frame did not load for {model.id}")
                streams["previous_native"] = reference
            totals = {name: [] for name in streams}
            trials = {name: [] for name in streams}
            max_error = 0.0
            max_reference_error = 0.0
            names = list(streams)
            for repeat in range(repeats):
                offset = repeat % len(names)
                order = names[offset:] + names[:offset]
                diagnostic = {name: [] for name in names}
                results = {
                    name: measure(streams[name], packets, paced=paced, diagnostics=diagnostic[name])
                    for name in order
                }
                for name, (timings, _, _) in results.items():
                    totals[name].extend(timings)
                    trials[name].append({**summary(timings), **timing_diagnostics(diagnostic[name], paced=paced)})
                _, portable_counts, expected = results["portable"]
                _, native_counts, actual = results["native"]
                for name in names[1:]:
                    _, counts, output = results[name]
                    if portable_counts != counts:
                        raise AssertionError(f"{name} and portable emission schedules differ")
                    np.testing.assert_allclose(output, expected, atol=2e-6, rtol=2e-5)
                max_error = max(max_error, float(np.max(np.abs(actual - expected))))
                if reference_library is not None:
                    reference_output = results["previous_native"][2]
                    np.testing.assert_allclose(actual, reference_output, atol=2e-6, rtol=2e-5)
                    max_reference_error = max(max_reference_error, float(np.max(np.abs(actual - reference_output))))
            record = {name: {**summary(times), "trials": trials[name]} for name, times in totals.items()}
            if paced:
                for name in names:
                    record[name]["past_scheduled_deadline"] = sum(
                        trial["past_scheduled_deadline"] for trial in trials[name]
                    )
            record.update(
                native_pcm=native.native_vi_pcm_enabled,
                median_speedup=record["portable"]["median_ms"] / record["native"]["median_ms"],
                p95_speedup=record["portable"]["p95_ms"] / record["native"]["p95_ms"],
                first_output_packet=next(i for i, n in enumerate(native_counts, 1) if n),
                lookahead_samples=native.dry_delay,
                output_samples=len(actual),
                max_abs_waveform_error=max_error,
            )
            if reference_library is not None:
                record["max_abs_waveform_error_vs_previous_native"] = max_reference_error
                record["median_speedup_vs_previous_native"] = (
                    record["previous_native"]["median_ms"] / record["native"]["median_ms"]
                )
                record["p95_speedup_vs_previous_native"] = (
                    record["previous_native"]["p95_ms"] / record["native"]["p95_ms"]
                )
            report["models"][model.id] = record
            print(f"{model.id}: {record['median_speedup']:.2f}x median, {record['p95_speedup']:.2f}x p95",
                  file=sys.stderr, flush=True)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--model", help="measure one VI model")
    parser.add_argument("--reference-library", type=Path, help="also time a previous native library")
    parser.add_argument("--sample", type=Path, help="use a mono 16 kHz WAV with whole 160-sample hops")
    parser.add_argument("--seconds", type=float, help="repeat or trim the clip to this duration")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--unpaced", action="store_true", help="measure throughput with the same packet size")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.seconds is not None and (
        not math.isfinite(args.seconds) or args.seconds <= WARMUP_HOPS * HOP_SECONDS
    ):
        parser.error("--seconds must be finite and longer than the warm-up")
    output = json.dumps(benchmark(
        args.library.resolve(), args.repeats, paced=not args.unpaced, model_id=args.model,
        reference_library=args.reference_library.resolve() if args.reference_library else None,
        seconds=args.seconds, sample=args.sample,
    ), indent=2)
    if args.json:
        args.json.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
