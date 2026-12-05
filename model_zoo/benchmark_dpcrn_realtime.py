"""Compare DPCRN engines with one 160-sample packet every 10 ms."""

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
from puresound.inference.benchmark import WARMUP_HOPS, machine_info  # noqa: E402

SAMPLES = ROOT / "puresound/web/static/samples"
TASKS = {"voice_isolation": "near-and-far.wav", "noise_suppression": "noisy-speech.wav"}
FRAME_LIBRARY = "PURESOUND_DPCRN_FRAME_LIBRARY"
VI_LIBRARY = "PURESOUND_VI_FRAME_LIBRARY"
SSM_LIBRARY = "PURESOUND_ORT_SSM_LIBRARY"
HOP_SAMPLES = 160
HOP_SECONDS = 0.01


def measure(stream, packets, *, paced, diagnostics=None):
    stream.reset()
    using_pcm = stream.native_pcm_enabled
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
    if using_pcm and not stream.native_pcm_enabled:
        raise AssertionError("the PCM path fell back during a single-hop trial")
    return timings, counts, np.concatenate(chunks)


def summary(timings):
    mean = float(np.mean(timings))
    median, p95, p99 = np.percentile(timings, [50, 95, 99])
    maximum = float(np.max(timings))
    over_hop_budget = int(np.count_nonzero(np.asarray(timings) > HOP_SECONDS * 1000))
    return {
        "timed_hops": len(timings),
        "mean_hop_ms": float(mean),
        "p50_hop_ms": float(median),
        "p95_hop_ms": float(p95),
        "p99_hop_ms": float(p99),
        "max_hop_ms": maximum,
        "over_hop_budget": over_hop_budget,
        "rtf": float(mean) / (HOP_SECONDS * 1000),
        "median_ms": float(median),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "over_10_ms": over_hop_budget,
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


class TorchFrameSession:
    """Run the eager PyTorch frame model through the same PCM stream loop as ORT."""

    def __init__(self, frame_model):
        self.frame_model = frame_model
        self.input_names = ("noisy_frame", *frame_model.state_input_names)

    def get_providers(self):
        return ["PyTorchCPU"]

    def run(self, _output_names, inputs):
        import torch

        with torch.inference_mode():
            tensors = [torch.from_numpy(inputs[name]) for name in self.input_names]
            outputs = self.frame_model(*tensors)
            return [tensor.numpy() for tensor in outputs]


def torch_stream(model, zoo):
    from puresound.streaming import StreamingOrt, load_streaming_dpcrn_model

    frame = load_streaming_dpcrn_model(zoo.path_for(model.source_config), zoo.path_for(model.source_checkpoint))
    session = TorchFrameSession(frame)
    stream = StreamingOrt(zoo.artifact_path(model.id), provider="cpu", session=session)
    if list(session.input_names) != stream.manifest["input_names"]:
        raise ValueError(f"PyTorch checkpoint ports differ from the ONNX manifest for {model.id}")
    return stream


def benchmark(library, repeats, *, paced=True, task=None, model_id=None, reference_library=None,
              seconds=None, sample=None, pytorch=False, int8=False):
    zoo = ModelZoo.default()
    task = task or (zoo.get(model_id).task if model_id else "voice_isolation")
    models = [zoo.get(model_id)] if model_id else zoo.list(task=task)
    if task not in TASKS or any(model.task != task for model in models):
        raise ValueError("the live benchmark requires a DPCRN voice isolation or noise suppression model")
    is_ns = task == "noise_suppression"
    sample = Path(sample or SAMPLES / TASKS[task]).resolve()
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
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "process_samples_one_manifest_hop_v1",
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
    keys = (FRAME_LIBRARY, VI_LIBRARY, SSM_LIBRARY)
    previous = {key: os.environ.get(key) for key in keys}
    torch_threads = None
    if pytorch:
        import torch

        torch_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        report["pytorch"] = {"version": str(torch.__version__), "device": "cpu", "intra_op_threads": 1}
    try:
        for model in models:
            for key in keys:
                os.environ.pop(key, None)
            portable = load_model(model.id, provider="cpu", zoo=zoo).open_stream()
            if int8:
                flash = load_model(model.id, variant="flash", provider="cpu", zoo=zoo).open_stream()
                if (flash.manifest.get("quantization") or {}).get("type") != "dynamic_int8":
                    raise RuntimeError(f"flash did not load an INT8 graph for {model.id}")
            os.environ[FRAME_LIBRARY] = str(library)
            native = load_model(model.id, provider="cpu", zoo=zoo).open_stream()
            if native.selection.native_frame != ("mamba" if is_ns else "vi"):
                raise RuntimeError(f"native DPCRN frame did not load for {model.id}")
            streams = {"portable": portable, "native": native}
            if int8:
                streams["int8"] = flash
            if pytorch:
                streams["pytorch"] = torch_stream(model, zoo)
            if reference_library is not None:
                os.environ.pop(FRAME_LIBRARY, None)
                os.environ[SSM_LIBRARY if is_ns else FRAME_LIBRARY] = str(reference_library)
                reference = load_model(model.id, provider="cpu", zoo=zoo).open_stream()
                if not (reference.native_ssm_enabled if is_ns else reference.native_vi_frame_enabled):
                    raise RuntimeError(f"reference native library did not load for {model.id}")
                streams["previous_native"] = reference
            totals = {name: [] for name in streams}
            trials = {name: [] for name in streams}
            max_error = 0.0
            max_reference_error = 0.0
            max_torch_error = 0.0
            max_torch_mismatches = 0
            max_int8_error = 0.0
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
                    if name not in {"int8", "pytorch"}:
                        np.testing.assert_allclose(output, expected, atol=2e-6, rtol=2e-5, err_msg=name)
                max_error = max(max_error, float(np.max(np.abs(actual - expected))))
                if int8:
                    flash_output = results["int8"][2]
                    if not np.isfinite(flash_output).all():
                        raise AssertionError(f"INT8 returned non-finite audio for {model.id}")
                    max_int8_error = max(max_int8_error, float(np.max(np.abs(flash_output - expected))))
                if pytorch:
                    torch_output = results["pytorch"][2]
                    max_torch_error = max(max_torch_error, float(np.max(np.abs(torch_output - expected))))
                    matches = np.isclose(torch_output, expected, atol=2e-6, rtol=2e-5)
                    max_torch_mismatches = max(max_torch_mismatches, int(matches.size - matches.sum()))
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
                native_pcm=native.native_pcm_enabled,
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
            if pytorch:
                record["max_abs_waveform_error_pytorch_vs_portable"] = max_torch_error
                record["max_pytorch_samples_outside_waveform_tolerance"] = max_torch_mismatches
                record["median_speedup_vs_pytorch"] = record["pytorch"]["median_ms"] / record["native"]["median_ms"]
            if int8:
                record["max_abs_waveform_error_int8_vs_portable"] = max_int8_error
                record["median_speedup_vs_int8"] = record["int8"]["median_ms"] / record["native"]["median_ms"]
            report["models"][model.id] = record
            message = (f"{model.id}: {record['median_speedup']:.2f}x median, "
                       f"{record['p95_speedup']:.2f}x p95 vs portable")
            if reference_library is not None:
                message += f", {record['median_speedup_vs_previous_native']:.2f}x median vs reference native"
            if pytorch:
                message += f", {record['median_speedup_vs_pytorch']:.2f}x median vs PyTorch"
                if max_torch_mismatches:
                    message += f", PyTorch waveform outside ONNX tolerance at {max_torch_mismatches} samples"
            if int8:
                message += f", {record['median_speedup_vs_int8']:.2f}x median vs INT8"
            print(message, file=sys.stderr, flush=True)
    finally:
        if torch_threads is not None:
            torch.set_num_threads(torch_threads)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--task", choices=TASKS, help="measure all models for the given task")
    parser.add_argument("--model", help="measure one DPCRN model")
    parser.add_argument("--reference-library", type=Path, help="compare a prior VI or native SSM library")
    parser.add_argument("--pytorch", action="store_true", help="also time the eager CPU PyTorch checkpoint")
    parser.add_argument("--int8", action="store_true", help="also time the Model Zoo flash INT8 graph")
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
        args.library.resolve(), args.repeats, paced=not args.unpaced, task=args.task, model_id=args.model,
        reference_library=args.reference_library.resolve() if args.reference_library else None,
        seconds=args.seconds, sample=args.sample, pytorch=args.pytorch, int8=args.int8,
    ), indent=2)
    if args.json:
        args.json.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
