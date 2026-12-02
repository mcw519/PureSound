"""Real-time factor of the catalog's streaming artifacts on this machine.

Each artifact is measured the two ways an application runs it:

``stream``
    Frame by frame, as a live session does: ``load_model(...).open_stream()``
    fed one hop (10 ms) at a time. Nothing is batched and the manifest's thread
    count (one) is used, so this is the figure a realtime budget is held to.
``clip``
    The whole clip at once through ``load_model(...).infer()``. A float artifact
    with a frame-block companion runs several hops per graph call once the
    look-ahead has filled.

Every row is held to one ONNX Runtime thread, the companion's included, so
variants and machines compare. An application's ``infer()`` runs the companion
on up to its own thread count (4); that figure is recorded beside the clip row
as a ``parallel`` reference row. ``cpu_per_audio`` (process CPU time over audio
time) shows what each spent.

Each is measured with the portable ONNX graphs (``engine: portable``) and,
when its library is given, with an optional native engine: ``native-ssm`` (the
custom-op SSM companion, Linux and macOS) or ``native-frame`` (the single-hop
DPCRN kernels, Apple Silicon). A native row is kept only when the engine was
actually engaged; native frame is a single-hop engine, so a whole clip that the
multi-frame companion runs has no native-frame row. Native frame also splits
each hop's recurrent layers across two workers, so it is not one thread. The RTF is the facade's own -- STFT, graph, overlap-add --
over the clip divided by its length; creating the ONNX Runtime session is
reported on its own, as the cold-start time.

Only streaming (``stft_frame_ort``) artifacts are measured: they are the ones
with a per-frame budget. A shared CI machine or a laptop on battery moves these
numbers by tens of percent, so compare runs from one machine, or read a trend.
"""

from __future__ import annotations

import os
import platform
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

STREAMING_PROCESSOR = "stft_frame_ort"
SCHEMA_VERSION = 2
#: How an artifact is driven: hop by hop like a live session, or a whole clip.
MODES = ("stream", "clip")
#: The optional native engines, each with the variable that hands it its library.
NATIVE_ENGINES = {
    "native-ssm": "PURESOUND_ORT_SSM_LIBRARY",
    "native-frame": "PURESOUND_DPCRN_FRAME_LIBRARY",
}
ENGINES = ("portable", *NATIVE_ENGINES)
#: Every variable that switches a native engine on; cleared for the portable runs.
_NATIVE_ENV = (*NATIVE_ENGINES.values(), "PURESOUND_VI_FRAME_LIBRARY")
#: Hops fed to a fresh stream before it is timed.
_STREAM_WARMUP_HOPS = 50
#: A packaged speech-in-noise clip, so a run needs no data of its own.
SAMPLE_CLIP = Path(__file__).resolve().parents[1] / "web/static/samples/noisy-speech.wav"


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


def native_libraries(
    ssm: str | Path | None = None, frame: str | Path | None = None,
) -> dict[str, Path]:
    """The native engines to measure: the libraries given, else from the environment."""
    chosen = {"native-ssm": ssm or os.environ.get(NATIVE_ENGINES["native-ssm"]),
              "native-frame": frame or os.environ.get(NATIVE_ENGINES["native-frame"])
              or os.environ.get("PURESOUND_VI_FRAME_LIBRARY")}
    return {engine: Path(path) for engine, path in chosen.items() if path}


@contextmanager
def _engine(engine: str, libraries: dict[str, Path]) -> Iterator[None]:
    """Sessions created inside see only this engine's library, or none."""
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


def _engaged(engine: str, details: dict[str, Any]) -> bool:
    if engine == "native-ssm":
        return bool(details.get("native_ssm"))
    if engine == "native-frame":
        # On a whole clip the multi-frame companion takes every hop past the
        # look-ahead, so the single-hop kernels barely run: not this engine's figure.
        return bool(details.get("native_vi_frame") or details.get("native_mamba_frame")) and not details.get(
            "frame_block_hops")
    return True


def _measure_clip(runtime, samples: np.ndarray, repeats: int) -> dict[str, Any]:
    # The first call creates the session; it is the cold start, not a repeat.
    first = runtime.infer({"audio": samples})
    duration = samples.size / float(runtime.sample_rate)
    rtfs, cpus = [], []
    for _ in range(repeats):
        cpu = time.process_time()
        rtfs.append(float(runtime.infer({"audio": samples}).rtf))
        cpus.append((time.process_time() - cpu) / duration)
    metadata = first.metadata
    return {
        "rtf": statistics.median(rtfs),
        "rtf_repeats": rtfs,
        "cpu_per_audio": statistics.median(cpus),
        "cold_start_seconds": float(metadata.get("setup_seconds", 0.0)),
        "provider": first.provider,
        "execution_graph": metadata.get("execution_graph"),
        "native_ssm": metadata.get("native_ssm"),
        "native_vi_frame": metadata.get("native_vi_frame"),
        "native_mamba_frame": metadata.get("native_mamba_frame"),
        "intra_op_threads": metadata.get("intra_op_threads"),
        "frame_block_graph": metadata.get("frame_block_graph"),
        "frame_block_size": metadata.get("frame_block_size"),
        "frame_block_hops": metadata.get("frame_block_hops", 0),
        "frame_block_intra_op_threads": metadata.get("frame_block_intra_op_threads"),
        "latency_ms": metadata.get("latency_ms"),
    }


def _measure_stream(runtime, samples: np.ndarray, repeats: int) -> dict[str, Any]:
    """One hop per call, as a live session feeds it; each repeat is a fresh stream."""
    hop = int(runtime.hop_length)
    rate = float(runtime.sample_rate)
    started = time.perf_counter()
    stream = runtime.open_stream()
    cold_start = time.perf_counter() - started
    for start in range(0, min(samples.size - hop + 1, _STREAM_WARMUP_HOPS * hop), hop):
        stream.process_samples(samples[start:start + hop])
    count = (samples.size // hop) * hop
    duration = count / rate
    rtfs, cpus = [], []
    for _ in range(repeats):
        # A new stream shares the session but starts from silence, like a new call.
        stream = runtime.open_stream()
        cpu, wall = time.process_time(), time.perf_counter()
        for start in range(0, count, hop):
            stream.process_samples(samples[start:start + hop])
        rtfs.append((time.perf_counter() - wall) / duration)
        cpus.append((time.process_time() - cpu) / duration)
    try:
        threads = int(stream.session.get_session_options().intra_op_num_threads)
    except AttributeError:
        threads = None
    return {
        "rtf": statistics.median(rtfs),
        "rtf_repeats": rtfs,
        "cpu_per_audio": statistics.median(cpus),
        "cold_start_seconds": cold_start,
        "provider": ",".join(stream.providers),
        "execution_graph": stream.execution_path.name,
        "native_ssm": bool(stream.native_ssm_enabled),
        "native_vi_frame": stream.native_vi_frame_enabled,
        "native_mamba_frame": stream.native_mamba_frame_enabled,
        "intra_op_threads": threads,
        "hop_samples": hop,
        "latency_ms": 1000.0 * float(stream.dry_delay) / rate,
    }


def _measure(model, artifact, engine, mode, native, provider, zoo, clips, seconds, repeats, *,
             threads: int | None) -> dict[str, Any]:
    from puresound.inference.runtime import load_model

    with _engine(engine, native):
        runtime = load_model(model.id, provider=provider, zoo=zoo, variant=artifact.variant)
        # Before the first call: the session, and the companion's, take this count.
        runtime.intra_op_num_threads = threads
        rate = int(runtime.sample_rate)
        samples = clips.setdefault(rate, benchmark_clip(seconds, rate))
        measure = _measure_stream if mode == "stream" else _measure_clip
        return measure(runtime, samples, repeats)


def run_benchmark(
    zoo,
    *,
    models: Sequence[str] | None = None,
    variants: Sequence[str] | None = None,
    modes: Sequence[str] = MODES,
    native: dict[str, Path] | None = None,
    provider: str = "cpu",
    seconds: float = 10.0,
    repeats: int = 3,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Measure every selected artifact, each mode and engine; a JSON-ready record.

    Every row runs ONNX Runtime on one thread, the multi-frame companion
    included, so rows compare across variants and machines. A whole-clip row
    whose artifact has a companion gets a second, ``parallel`` row on the
    companion's own thread count: what ``infer()`` gives an application here.

    ``native`` maps a native engine (``native-ssm``, ``native-frame``) to its
    library; the portable engine is always measured, with every native library
    variable cleared, so its rows mean the same on every machine.
    """
    if seconds <= 0 or repeats < 1:
        raise ValueError("seconds must be positive and repeats at least one")
    unknown = set(modes) - set(MODES)
    if unknown or not modes:
        raise ValueError(f"modes must be among {', '.join(MODES)}")
    native = dict(native or {})
    if set(native) - set(NATIVE_ENGINES):
        raise ValueError(f"native engines are {', '.join(NATIVE_ENGINES)}")
    for engine, library in native.items():
        if not Path(library).is_file():
            raise FileNotFoundError(f"{engine} library not found: {library}")
    pairs = streaming_artifacts(zoo, models, variants)
    # Import the runtime up front, so the first artifact's cold start is session
    # creation alone, as every later one's is, and not the process's imports.
    import onnxruntime  # noqa: F401
    import puresound.streaming  # noqa: F401
    clips: dict[int, np.ndarray] = {}
    deviations: dict[str, float | None] = {}
    results = []
    engines = ["portable", *(engine for engine in NATIVE_ENGINES if engine in native)]
    for model, artifact in pairs:
        if artifact.variant == "flash" and model.id not in deviations:
            # The flash graph's distance from its float graph on this machine.
            deviations[model.id] = flash_deviation(zoo, model)
        for engine in engines:
            for mode in modes:
                if progress is not None:
                    progress(f"{model.id} [{artifact.variant}, {engine}, {mode}]")
                details = _measure(model, artifact, engine, mode, native, provider, zoo, clips,
                                   seconds, repeats, threads=1)
                if not _engaged(engine, details):
                    continue
                row = {
                    "model_id": model.id,
                    "task": model.task,
                    "variant": artifact.variant,
                    "engine": engine,
                    "mode": mode,
                    "parallel": False,
                    "int8_relative_error": (
                        deviations.get(model.id) if artifact.variant == "flash" else None
                    ),
                }
                results.append({**row, **details})
                if mode != "clip" or not details.get("frame_block_hops"):
                    continue
                # What an application's infer() gets on this machine: the multi-frame
                # companion on its own thread count. A reference, not the trend.
                if progress is not None:
                    progress(f"{model.id} [{artifact.variant}, {engine}, clip, parallel]")
                parallel = _measure(model, artifact, engine, mode, native, provider, zoo, clips,
                                    seconds, repeats, threads=None)
                if (parallel.get("frame_block_intra_op_threads") or 1) > 1 and _engaged(engine, parallel):
                    results.append({**row, "parallel": True, **parallel})
    measured = {model.id: model for model, _ in pairs}
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "revision": _revision(),
        "title": _revision_title(),
        "trigger": os.environ.get("GITHUB_EVENT_NAME"),
        "repository": _repository(),
        "machine": machine_info(),
        "settings": {"provider": provider, "seconds": seconds, "repeats": repeats, "threads": 1,
                     "modes": list(modes), "engines": engines,
                     "clip": "puresound/web/static/samples/noisy-speech.wav, repeated"},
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
    """A commit message's one-line title; a pull request's merge gives the PR's.

    GitHub's merge commit reads "Merge pull request #27 from owner/branch" with
    the PR title as its first body line, so that becomes "#27 <title>"; with no
    body, the first line of ``head`` (the PR's first commit subject) stands in.
    """
    lines = [line.strip() for line in (message or "").splitlines() if line.strip()]
    if not lines:
        return None
    merge = re.match(r"Merge pull request (#\d+)", lines[0])
    if merge:
        # A merge with no body: the pull request's first commit, ``head``, names it.
        named = lines[1:] or [line.strip() for line in (head or "").splitlines() if line.strip()]
        if named:
            return f"{merge.group(1)} {named[0]}"
    return lines[0]


def _git_log(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "log", *args], capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _revision_title() -> str | None:
    revision = os.environ.get("GITHUB_SHA") or "HEAD"
    # A merge's pull request is named by its first commit, the oldest on its side.
    return revision_title(_git_log("-1", "--format=%B", revision),
                          _git_log("--reverse", "--format=%s", f"{revision}^1..{revision}^2"))


def format_table(record: dict[str, Any]) -> str:
    """The results as an aligned text table, one row per artifact, engine and mode."""
    rows = [("model", "variant", "engine", "mode", "RTF", "CPU/audio", "cold start", "graph")]
    for item in record["results"]:
        graph = "frame + block" if item.get("frame_block_hops") else "frame"
        mode = item["mode"] + (" (parallel)" if item.get("parallel") else "")
        rows.append((item["model_id"], item["variant"], item["engine"], mode,
                     f"{item['rtf']:.4f}", f"{item['cpu_per_audio']:.4f}",
                     f"{item['cold_start_seconds']:.2f} s", graph))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]
    machine = record["machine"]
    lines.append(
        f"{machine['cpu']} ({machine['system']} {machine['machine']}), "
        f"onnxruntime {machine['onnxruntime']}, {record['settings']['seconds']:g} s clip, "
        f"median of {record['settings']['repeats']}, one thread; stream = one hop per call, "
        f"clip = whole clip (batches hops); parallel = clip on the companion's own threads"
    )
    return "\n".join(lines)


__all__ = [
    "ENGINES",
    "MODES",
    "NATIVE_ENGINES",
    "SAMPLE_CLIP",
    "STREAMING_PROCESSOR",
    "benchmark_clip",
    "format_table",
    "machine_info",
    "native_libraries",
    "revision_title",
    "run_benchmark",
    "streaming_artifacts",
]
