"""Per-hop latency and real-time factor for streaming catalog artifacts.

The timed unit is one ``process_samples`` call with exactly one manifest hop
(normally 160 samples / 10 ms). Calls are made back-to-back without sleeping,
as in common open-source streaming RTF loops. Session creation is reported
separately; each fresh stream processes 50 unmeasured warm-up hops, then timing
continues on that stream. Raw per-hop times are retained for auditability.
"""

from __future__ import annotations

import os
import platform
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

STREAMING_PROCESSOR = "stft_frame_ort"
SCHEMA_VERSION = 2
WARMUP_HOPS = 50
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
NATIVE_ENGINES = {
    "native-ssm": "PURESOUND_ORT_SSM_LIBRARY",
    "native-frame": "PURESOUND_DPCRN_FRAME_LIBRARY",
}
_NATIVE_ENV = (*NATIVE_ENGINES.values(), "PURESOUND_VI_FRAME_LIBRARY")
#: A packaged speech-in-noise clip, so a run needs no data of its own.
SAMPLE_CLIP = Path(__file__).resolve().parents[1] / "web/static/samples/noisy-speech.wav"


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _engine(engine: str, libraries: dict[str, Path]):
    """Create a runtime with exactly the selected engine enabled."""
    saved = {name: os.environ.pop(name, None) for name in _NATIVE_ENV}
    try:
        if engine != "portable":
            os.environ[NATIVE_ENGINES[engine]] = str(libraries[engine])
        yield
    finally:
        for name in _NATIVE_ENV:
            os.environ.pop(name, None)
            if saved[name] is not None:
                os.environ[name] = saved[name]


def _summarize_hops(timings_ns: Sequence[int], hop_ms: float) -> dict[str, Any]:
    """Summarize individual streaming-call timings using the hop as RTF unit."""
    values_ms = np.asarray(timings_ns, dtype=np.float64) / 1e6
    if values_ms.size == 0 or hop_ms <= 0 or np.any(values_ms < 0):
        raise ValueError("hop timings and hop duration must be positive")
    p50, p95, p99 = np.percentile(values_ms, [50, 95, 99])
    mean_ms = float(values_ms.mean())
    return {
        "timed_hops": int(values_ms.size),
        "mean_hop_ms": mean_ms,
        "p50_hop_ms": float(p50),
        "p95_hop_ms": float(p95),
        "p99_hop_ms": float(p99),
        "max_hop_ms": float(values_ms.max()),
        "over_hop_budget": int(np.count_nonzero(values_ms > hop_ms)),
        "rtf": mean_ms / hop_ms,
    }


def _measure_stream(runtime, samples: np.ndarray, repeats: int) -> dict[str, Any]:
    """Measure one hop per call without pacing, matching open-source RTF loops."""
    hop = int(runtime.hop_length)
    rate = int(runtime.sample_rate)
    count = samples.size // hop * hop
    if count < hop * (WARMUP_HOPS + 1):
        raise ValueError(f"benchmark audio must contain more than {WARMUP_HOPS} complete hops")
    samples = np.ascontiguousarray(samples[:count], dtype=np.float32)
    packets = [samples[start:start + hop] for start in range(0, count, hop)]
    hop_ms = 1000.0 * hop / rate

    trial_summaries = []
    raw_timings = []
    cpu_per_audio = []
    cold_start = None
    warmup_hops = WARMUP_HOPS
    timed_packets = packets[warmup_hops:]
    timed_audio_seconds = len(timed_packets) * hop / rate
    stream = None
    for _ in range(repeats):
        setup_started = time.perf_counter_ns()
        stream = runtime.open_stream()
        setup_seconds = (time.perf_counter_ns() - setup_started) / 1e9
        if cold_start is None:
            cold_start = setup_seconds
        for packet in packets[:warmup_hops]:
            stream.process_samples(packet)

        timings_ns = []
        cpu_started = time.process_time_ns()
        for packet in timed_packets:
            tick = time.perf_counter_ns()
            stream.process_samples(packet)
            timings_ns.append(time.perf_counter_ns() - tick)
        cpu_per_audio.append((time.process_time_ns() - cpu_started) / 1e9 / timed_audio_seconds)
        trial_summaries.append(_summarize_hops(timings_ns, hop_ms))
        raw_timings.append(timings_ns)

    pooled = [value for trial in raw_timings for value in trial]
    summary = _summarize_hops(pooled, hop_ms)
    try:
        session_options = stream.session.get_session_options()
        intra_op_threads = int(session_options.intra_op_num_threads)
        inter_op_threads = int(session_options.inter_op_num_threads)
    except AttributeError:
        intra_op_threads = inter_op_threads = None
    return {
        **summary,
        "rtf_repeats": [trial["rtf"] for trial in trial_summaries],
        "trial_summaries": trial_summaries,
        "hop_latency_ns_repeats": raw_timings,
        "cpu_per_audio": statistics.mean(cpu_per_audio),
        "cold_start_seconds": cold_start,
        "provider": ",".join(stream.providers),
        "execution_graph": stream.execution_path.name,
        "native_ssm": bool(stream.native_ssm_enabled),
        "native_vi_frame": bool(stream.native_vi_frame_enabled),
        "native_mamba_frame": bool(stream.native_mamba_frame_enabled),
        "native_pcm": bool(stream.native_pcm_enabled),
        "intra_op_threads": intra_op_threads,
        "inter_op_threads": inter_op_threads,
        "hop_samples": hop,
        "hop_duration_ms": hop_ms,
        "audio_seconds": count / rate,
        "timed_audio_seconds": timed_audio_seconds,
        "warmup_hops": warmup_hops,
        "frame_block_hops": int(stream.frame_block_hops),
        "frame_block_graph": (
            stream.frame_block.spec.path.name if stream.frame_block is not None else None
        ),
        "frame_block_size": (
            int(stream.frame_block.spec.hops) if stream.frame_block is not None else None
        ),
        "frame_block_intra_op_threads": (
            int(stream.frame_block.threads) if stream.frame_block is not None else None
        ),
        "latency_ms": 1000.0 * float(stream.dry_delay) / rate,
        "pacing": "none",
    }


def _engaged(engine: str, details: dict[str, Any]) -> bool:
    if engine == "native-ssm":
        return bool(details.get("native_ssm"))
    if engine == "native-frame":
        return bool(details.get("native_vi_frame") or details.get("native_mamba_frame"))
    return True


def _supports_native_engine(zoo, artifact, engine: str) -> bool:
    """Whether this artifact declares the companion graph an engine needs."""
    if engine == "portable":
        return True
    manifest_path = zoo.path_for(artifact.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    optimization = manifest.get("cpu_optimization") or {}
    if engine == "native-frame":
        return any(optimization.get(f"{kind}_frame_sha256") for kind in ("vi", "mamba"))
    if engine == "native-ssm":
        return bool(optimization.get("native_graph"))
    raise ValueError(f"unknown benchmark engine: {engine}")


def _worktree_dirty() -> bool | None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parents[2],
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(result.stdout.strip())


def streaming_artifacts(
    zoo,
    models: Sequence[str] | None = None,
    variants: Sequence[str] | None = None,
) -> list[tuple[Any, Any]]:
    """``(model, artifact)`` pairs to measure, by model id.

    A model asked for by id without a streaming artifact, or a variant no
    artifact has, raises instead of selecting nothing: an empty run would
    publish no numbers and still look like a success.
    """
    chosen = [zoo.get(model_id) for model_id in models] if models else zoo.list()
    pairs = [
        (model, artifact)
        for model in chosen
        for artifact in model.artifacts
        if artifact.processor == STREAMING_PROCESSOR
        and (not variants or artifact.variant in variants)
    ]
    for model in chosen if models else ():
        if not any(artifact.processor == STREAMING_PROCESSOR for artifact in model.artifacts):
            raise ValueError(f"model {model.id!r} has no streaming artifact to benchmark")
    known = {artifact.variant for _, artifact in pairs}
    missing = sorted(set(variants or ()) - known)
    if missing:
        raise ValueError("no streaming artifact has variant(s): " + ", ".join(missing))
    return pairs


def benchmark_clip(seconds: float, sample_rate: int = 16000) -> np.ndarray:
    """The sample clip repeated to ``seconds``, at ``sample_rate``."""
    from puresound.inference.processors.base import load_audio

    clip, _ = load_audio(SAMPLE_CLIP, sample_rate=sample_rate)
    count = max(1, int(round(seconds * sample_rate)))
    return np.resize(clip, count).astype(np.float32)


def flash_deviation(zoo, model, seconds: float = 2.5) -> float | None:
    """How far a model's flash (int8) graph lands from its float graph, on this CPU.

    The relative RMS difference of the enhanced spectra, frame for frame, over
    the sample clip: the graphs alone, before any post-processing. int8 kernels
    differ by instruction set, so this is a property of the machine as much as
    of the model. None when the model has no flash artifact.
    """
    import json

    import onnxruntime as ort

    artifacts = {artifact.variant: artifact for artifact in model.artifacts}
    if "flash" not in artifacts or "default" not in artifacts:
        return None
    manifest = json.loads(zoo.path_for(artifacts["default"].manifest).read_text(encoding="utf-8"))
    window = np.hanning(manifest["win_length"] + 1)[:-1].astype(np.float32)
    clip = benchmark_clip(seconds, int(manifest["sample_rate"]))
    frames = []
    for start in range(0, clip.size - manifest["win_length"], manifest["hop_length"]):
        spectrum = np.fft.rfft(clip[start:start + manifest["win_length"]] * window, n=manifest["fft_length"])
        frames.append(np.stack([spectrum.real, spectrum.imag], -1).reshape(1, -1, 2).astype(np.float32))
    first_state = 1 + len(manifest.get("extra_output_names", []))

    def enhanced(variant: str) -> np.ndarray:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(zoo.path_for(artifacts[variant].path)), options,
                                       providers=["CPUExecutionProvider"])
        state = {name: np.zeros(shape, np.float32) for name, shape in manifest["state_shapes"].items()}
        out = []
        for frame in frames:
            result = session.run(manifest["output_names"], {"noisy_frame": frame, **state})
            out.append(result[0].reshape(-1))
            state.update(zip(manifest["state_input_names"], result[first_state:]))
        return np.concatenate(out)

    reference = enhanced("default")
    return float(np.linalg.norm(enhanced("flash") - reference) / np.linalg.norm(reference))


def run_benchmark(
    zoo,
    *,
    models: Sequence[str] | None = None,
    variants: Sequence[str] | None = None,
    provider: str = "cpu",
    seconds: float = 10.0,
    repeats: int = 3,
    native_libraries: dict[str, str | Path] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Measure selected artifacts per hop and return a JSON-ready record.

    Portable is always measured. Supplying a native library adds another row
    for each artifact whose manifest declares that companion engine.
    """
    from puresound.inference.runtime import load_model

    if seconds <= 0 or repeats < 1:
        raise ValueError("seconds must be positive and repeats at least one")
    native_libraries = {name: Path(path) for name, path in (native_libraries or {}).items()}
    unknown_engines = set(native_libraries) - set(NATIVE_ENGINES)
    if unknown_engines:
        raise ValueError("unknown native engine(s): " + ", ".join(sorted(unknown_engines)))
    missing_libraries = sorted(name for name, path in native_libraries.items() if not path.is_file())
    if missing_libraries:
        raise FileNotFoundError("native benchmark library not found: " + ", ".join(missing_libraries))
    pairs = streaming_artifacts(zoo, models, variants)
    # Import the runtime up front, so the first artifact's cold start is session
    # creation alone, as every later one's is, and not the process's imports.
    import onnxruntime  # noqa: F401
    import puresound.streaming  # noqa: F401
    clips: dict[int, np.ndarray] = {}
    flash_errors: dict[str, float | None] = {}
    results = []
    for model, artifact in pairs:
        artifact_path = zoo.path_for(artifact.path)
        artifact_sha = _sha256_file(artifact_path)
        declared_sha = getattr(artifact, "sha256", None)
        if declared_sha and artifact_sha.lower() != str(declared_sha).lower():
            raise ValueError(
                f"artifact SHA256 mismatch for {model.id} [{artifact.variant}]: "
                f"catalog={declared_sha}, actual={artifact_sha}"
            )
        manifest_path = zoo.path_for(artifact.manifest)
        manifest_sha = _sha256_file(manifest_path)
        engines = ["portable"] + [
            engine for engine in native_libraries
            if _supports_native_engine(zoo, artifact, engine)
        ]
        for engine in engines:
            if progress is not None:
                progress(f"{model.id} [{artifact.variant}] ({engine})")
            with _engine(engine, native_libraries):
                runtime = load_model(model.id, provider=provider, zoo=zoo, variant=artifact.variant)
                rate = int(runtime.sample_rate)
                if rate not in clips:
                    clips[rate] = benchmark_clip(seconds, rate)
                samples = clips[rate]
                timing = _measure_stream(runtime, samples, repeats)
            if not _engaged(engine, timing):
                raise RuntimeError(
                    f"requested benchmark engine {engine!r} was not active for "
                    f"{model.id} [{artifact.variant}]"
                )
            if artifact.variant == "flash":
                if model.id not in flash_errors:
                    flash_errors[model.id] = flash_deviation(zoo, model)
                flash_error = flash_errors[model.id]
            else:
                flash_error = None
            library = native_libraries.get(engine)
            results.append({
                "model_id": model.id,
                "task": model.task,
                "variant": artifact.variant,
                "engine": engine,
                **timing,
                "artifact_path": artifact.path,
                "artifact_sha256": artifact_sha,
                "artifact_catalog_sha256": declared_sha,
                "manifest_path": artifact.manifest,
                "manifest_sha256": manifest_sha,
                "input_source_path": str(SAMPLE_CLIP.relative_to(REPOSITORY_ROOT)),
                "input_source_sha256": _sha256_file(SAMPLE_CLIP),
                "input_samples_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
                "native_library_path": str(library) if library else None,
                "native_library_sha256": _sha256_file(library) if library else None,
                "int8_relative_error": flash_error,
            })
    measured = {model.id: model for model, _ in pairs}
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "revision": _revision(),
        "title": _revision_title(),
        "trigger": os.environ.get("GITHUB_EVENT_NAME"),
        "worktree_dirty": _worktree_dirty(),
        "repository": _repository(),
        "benchmark_script": str(Path(__file__).resolve().relative_to(REPOSITORY_ROOT)),
        "benchmark_script_sha256": _sha256_file(__file__),
        "input_source_sha256": _sha256_file(SAMPLE_CLIP),
        "machine": machine_info(),
        "settings": {
            "provider": provider,
            "seconds": seconds,
            "repeats": repeats,
            "protocol": "process_samples_one_manifest_hop_v1",
            "pacing": "none",
            "warmup_hops": WARMUP_HOPS,
            "engines": ["portable", *native_libraries],
            "clip": "puresound/web/static/samples/noisy-speech.wav, repeated",
            "ort_frame_block": os.environ.get("PURESOUND_ORT_FRAME_BLOCK", "auto"),
            "frame_block_policy": "not prepared; one-hop calls do not fill the multi-hop block buffer",
        },
        "models": {model_id: model_card(zoo, model) for model_id, model in measured.items()},
        "results": results,
    }


def model_card(zoo, model) -> dict[str, Any]:
    """The catalog's account of a model, as of this revision, beside its timings.

    A record then reads on its own: which model each number belongs to, what it
    is for, and how big each streaming artifact is to download.
    """
    return {
        "display_name": model.display_name,
        "task": model.task,
        "lifecycle": model.lifecycle,
        "roles": list(model.roles),
        "description": model.description,
        "recommended_inference": dict(model.recommended_inference),
        # The first README among the references is the model card.
        "card": next((ref for ref in model.benchmark_references if ref.endswith("README.md")), None),
        "artifacts": {
            artifact.variant: {
                "file": Path(artifact.path).name,
                "description": artifact.description,
                "size_bytes": zoo.path_for(artifact.path).stat().st_size,
            }
            for artifact in model.artifacts
            if artifact.processor == STREAMING_PROCESSOR
        },
    }


def _repository() -> str | None:
    """The repository's web address under GitHub Actions, for links to the cards."""
    server, name = os.environ.get("GITHUB_SERVER_URL"), os.environ.get("GITHUB_REPOSITORY")
    return f"{server}/{name}" if server and name else None


def machine_info() -> dict[str, Any]:
    """What a benchmark ran on: enough to tell two runs' machines apart."""
    import onnxruntime

    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "onnxruntime": onnxruntime.__version__,
        "numpy": np.__version__,
        # GitHub-hosted runners name their image; elsewhere this is None.
        "ci_image": " ".join(
            filter(None, (os.environ.get("ImageOS"), os.environ.get("ImageVersion")))
        ) or None,
    }


def _cpu_name() -> str:
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif sys.platform == "darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        elif sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return platform.processor() or "unknown"


def _revision() -> str | None:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def revision_title(message: str | None, head: str | None = None) -> str | None:
    """Return the commit subject, using the PR title for GitHub merge commits."""
    lines = [line.strip() for line in (message or "").splitlines() if line.strip()]
    if not lines:
        return None
    merge = re.match(r"Merge pull request (#\d+)", lines[0])
    if merge:
        named = lines[1:] or [line.strip() for line in (head or "").splitlines() if line.strip()]
        if named:
            return f"{merge.group(1)} {named[0]}"
    return lines[0]


def _git_log(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "log", *args], capture_output=True, text=True, check=True,
            cwd=REPOSITORY_ROOT,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _revision_title() -> str | None:
    revision = os.environ.get("GITHUB_SHA") or "HEAD"
    return revision_title(
        _git_log("-1", "--format=%B", revision),
        _git_log("--reverse", "--format=%s", f"{revision}^1..{revision}^2"),
    )


def format_table(record: dict[str, Any]) -> str:
    """The results as an aligned text table, one row per artifact."""
    rows = [("model", "variant", "engine", "RTF", "mean hop", "p95 hop", "over / calls", "cold start")]
    for item in record["results"]:
        rows.append((
            item["model_id"], item["variant"], item["engine"], f"{item['rtf']:.4f}",
            f"{item['mean_hop_ms']:.3f} ms", f"{item['p95_hop_ms']:.3f} ms",
            f"{item['over_hop_budget']}/{item['timed_hops']}",
            f"{item['cold_start_seconds']:.2f} s",
        ))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]
    machine = record["machine"]
    lines.append(
        f"{machine['cpu']} ({machine['system']} {machine['machine']}), "
        f"onnxruntime {machine['onnxruntime']}, {record['settings']['seconds']:g} s clip, "
        f"{record['settings']['repeats']} repeats, one hop per call, no pacing"
    )
    return "\n".join(lines)


__all__ = [
    "SAMPLE_CLIP",
    "STREAMING_PROCESSOR",
    "benchmark_clip",
    "format_table",
    "machine_info",
    "run_benchmark",
    "streaming_artifacts",
]
