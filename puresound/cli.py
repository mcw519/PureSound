"""Dependency-light ``puresound`` command-line entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from puresound.inference import (
    InferenceError,
    ModelZoo,
    ModelZooError,
    PROVIDER_CHOICES,
    COREML_PROVIDER,
    CPU_PROVIDER,
    CUDA_PROVIDER,
    available_providers,
    load_model,
)


def _assignment(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=VALUE")
    name, item = value.split("=", 1)
    if not name:
        raise argparse.ArgumentTypeError("NAME must not be empty")
    return name, item


def _parameter(value: str) -> tuple[str, Any]:
    name, raw = _assignment(value)
    lowered = raw.strip().lower()
    if lowered in {"true", "false"}:
        parsed: Any = lowered == "true"
    else:
        try:
            parsed = float(raw) if any(char in raw for char in ".eE") else int(raw)
        except ValueError:
            parsed = raw
    return name, parsed


def _port(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _model_payload(model, zoo: ModelZoo) -> dict[str, Any]:
    payload = model.model_dump(mode="json")
    payload["artifacts"] = [
        {
            **artifact.model_dump(mode="json"),
            "resolved_path": str(zoo.path_for(artifact.path)),
            "resolved_manifest": (
                str(zoo.path_for(artifact.manifest)) if artifact.manifest else None
            ),
        }
        for artifact in model.artifacts
    ]
    if model.source_checkpoint:
        payload["resolved_source_checkpoint"] = str(zoo.path_for(model.source_checkpoint))
    if model.source_config:
        payload["resolved_source_config"] = str(zoo.path_for(model.source_config))
    return payload


def _save_outputs(outputs: dict[str, Any], destinations: dict[str, str], sample_rate: int | None) -> None:
    for name, destination in destinations.items():
        if name not in outputs:
            raise ValueError(f"runtime did not return output {name!r}")
        value = outputs[name]
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        array = np.asarray(value)
        if name == "audio" and path.suffix.lower() not in {".npy", ".npz"}:
            if sample_rate is None:
                raise ValueError("audio output has no sample rate metadata")
            import torch
            from puresound.audio.io import AudioIO

            AudioIO.save(torch.from_numpy(array.astype(np.float32)).view(1, -1), str(path), int(sample_rate))
        else:
            if path.suffix.lower() == ".npz":
                np.savez(str(path), output=array)
            else:
                np.save(str(path), array)


def _default_history_dir() -> Path:
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "puresound" / "web"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="puresound", description="PureSound model-zoo and ONNX inference tools")
    subparsers = parser.add_subparsers(dest="command", required=True)

    models = subparsers.add_parser("models", help="inspect and validate the local model zoo")
    model_sub = models.add_subparsers(dest="models_command", required=True)
    listing = model_sub.add_parser("list", help="list runnable logical models")
    listing.add_argument("--task", help="filter by task name")
    listing.add_argument("--include-empty", action="store_true", help="include reserved models without artifacts")
    inspect = model_sub.add_parser("inspect", help="show one model and artifact contract")
    inspect.add_argument("model_id")
    validate = model_sub.add_parser("validate", help="verify paths, hashes, sidecars and ONNX I/O")
    validate.add_argument("--no-hash", action="store_true", help="skip SHA256 checks")
    validate.add_argument("--no-graph", action="store_true", help="skip ONNX Runtime graph loading")
    bench = model_sub.add_parser(
        "benchmark", help="measure the real-time factor of the streaming artifacts on this machine"
    )
    bench.add_argument("--model", dest="models", action="append", metavar="MODEL_ID",
                       help="measure only this model (repeatable; default: every streaming model)")
    bench.add_argument("--variant", dest="variants", action="append", metavar="VARIANT",
                       help="measure only this artifact variant (repeatable; default: all)")
    bench.add_argument("--provider", choices=PROVIDER_CHOICES, default="cpu",
                       help="ONNX Runtime provider (default: cpu)")
    bench.add_argument("--seconds", type=float, default=10.0, help="clip length per run (default: 10)")
    bench.add_argument("--repeats", type=int, default=3,
                       help="timed runs per artifact after a warm-up run; the median is reported (default: 3)")
    bench.add_argument("--mode", dest="modes", action="append", choices=("stream", "clip"),
                       help="stream: one 10 ms hop per call, as a live session; clip: the whole clip "
                       "through infer(), which may batch hops on several threads (repeatable; default: both)")
    bench.add_argument("--native-ssm-library", type=Path, metavar="PATH",
                       help="also measure the native SSM engine with this library "
                       "(default: PURESOUND_ORT_SSM_LIBRARY)")
    bench.add_argument("--native-frame-library", type=Path, metavar="PATH",
                       help="also measure the Apple Silicon native frame engine with this library "
                       "(default: PURESOUND_DPCRN_FRAME_LIBRARY)")
    bench.add_argument("--json", type=Path, metavar="PATH", help="also write the full record as JSON")

    infer = subparsers.add_parser("infer", help="run a catalog model")
    infer.add_argument("model_id")
    infer.add_argument("--variant", help="artifact variant (defaults to the model's default variant)")
    infer.add_argument(
        "--provider",
        choices=PROVIDER_CHOICES,
        default="auto",
        help="ONNX Runtime provider: auto, cpu, cuda, coreml, or mps (CoreML alias)",
    )
    infer.add_argument("--input", dest="inputs", action="append", type=_assignment, default=[], metavar="NAME=PATH")
    infer.add_argument("--output", dest="outputs", action="append", type=_assignment, default=[], metavar="NAME=PATH")
    infer.add_argument("--param", dest="parameters", action="append", type=_parameter, default=[], metavar="NAME=VALUE")

    subparsers.add_parser("providers", help="show ONNX Runtime providers available in this environment")

    web = subparsers.add_parser("web", help="serve the local Model Zoo web workspace")
    web.add_argument(
        "--host",
        "--ip",
        dest="host",
        default="127.0.0.1",
        help="bind IP or hostname (default: 127.0.0.1)",
    )
    web.add_argument("--port", type=_port, default=7860, help="bind port (default: 7860)")
    web.add_argument(
        "--static-dir",
        default=None,
        help="override the directory containing the browser client",
    )
    web.add_argument(
        "--allow-local-paths",
        action="store_true",
        help="allow API inputs to reference local paths (for trusted local clients)",
    )
    web.add_argument(
        "--max-upload-mb",
        type=int,
        default=64,
        help="maximum upload size in MiB; the audio may decode to at most 16 times "
        "this as 16-bit samples (default: 64)",
    )
    web.add_argument(
        "--allow-host",
        dest="allowed_hosts",
        action="append",
        default=None,
        metavar="NAME",
        help="another host name the server may be reached by, e.g. a reverse proxy's "
        "public name (repeatable; adds to $PURESOUND_ALLOWED_HOSTS)",
    )
    web.add_argument(
        "--history-dir",
        default=None,
        help="where run history and its audio outputs are kept across restarts "
        "(default: $XDG_CACHE_HOME/puresound/web, else ~/.cache/puresound/web)",
    )
    web.add_argument(
        "--https",
        action="store_true",
        help="serve over HTTPS with a self-signed certificate (made once with openssl and kept "
        "beside the history); browsers only allow the microphone on HTTPS or localhost",
    )
    web.add_argument("--tls-cert", default=None, help="serve over HTTPS with this certificate (PEM)")
    web.add_argument("--tls-key", default=None, help="private key for --tls-cert (PEM)")
    web.add_argument(
        "--pipeline-root",
        default=None,
        help="repository whose egs/*/config/ training recipes the Pipeline screen offers "
        "(default: the current directory when it has an egs/ folder)",
    )
    web.add_argument(
        "--no-history",
        action="store_true",
        help="keep run history in memory only; it is gone when the server stops",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        zoo = ModelZoo.default()
        if args.command == "models":
            if args.models_command == "list":
                models = zoo.list(task=args.task, runnable_only=not args.include_empty)
                print(_json_dump([_model_payload(model, zoo) for model in models]))
                return 0
            if args.models_command == "inspect":
                print(_json_dump(_model_payload(zoo.get(args.model_id), zoo)))
                return 0
            if args.models_command == "benchmark":
                from puresound.inference.benchmark import (
                    MODES, format_table, native_libraries, run_benchmark,
                )

                record = run_benchmark(
                    zoo, models=args.models, variants=args.variants, provider=args.provider,
                    modes=args.modes or MODES,
                    native=native_libraries(args.native_ssm_library, args.native_frame_library),
                    seconds=args.seconds, repeats=args.repeats,
                    progress=lambda label: print(f"measuring {label}", file=sys.stderr, flush=True),
                )
                print(format_table(record))
                if args.json:
                    args.json.parent.mkdir(parents=True, exist_ok=True)
                    args.json.write_text(_json_dump(record) + "\n", encoding="utf-8")
                return 0
            report = zoo.validate(
                verify_hash=not args.no_hash,
                check_graph=not args.no_graph,
                raise_on_error=False,
            )
            if not report.ok:
                for error in report.errors:
                    print(error, file=sys.stderr)
                return 1
            print(
                f"Model Zoo valid: {report.models} logical models, "
                f"{report.artifacts} ONNX artifacts"
            )
            return 0

        if args.command == "web":
            from puresound.web import run

            if bool(args.tls_cert) != bool(args.tls_key):
                parser.error("--tls-cert and --tls-key go together")
            tls = None
            if args.tls_cert:
                tls = (args.tls_cert, args.tls_key)
            elif args.https:
                from puresound.web import self_signed_certificate

                tls = self_signed_certificate(Path(args.history_dir or _default_history_dir()) / "tls", args.host)
            run(
                host=args.host,
                port=args.port,
                static_dir=args.static_dir,
                max_upload_bytes=max(1, args.max_upload_mb) * 1024 * 1024,
                allow_local_paths=args.allow_local_paths,
                history_dir=None if args.no_history else (args.history_dir or _default_history_dir()),
                tls=tls,
                pipeline_root=args.pipeline_root or (str(Path.cwd()) if (Path.cwd() / "egs").is_dir() else None),
                allowed_hosts=args.allowed_hosts,
            )
            return 0

        if args.command == "providers":
            installed = available_providers()
            print(
                _json_dump(
                    {
                        "available": installed,
                        "capabilities": {
                            "cpu": CPU_PROVIDER in installed,
                            "cuda": CUDA_PROVIDER in installed,
                            "coreml": COREML_PROVIDER in installed,
                        },
                        "mps_alias": "coreml",
                        "auto_order": ["cuda", "coreml", "cpu"],
                        # One hop per call: CoreML dispatch outweighs the frame.
                        "auto_order_streaming": ["cuda", "cpu"],
                    }
                )
            )
            return 0

        inputs = dict(args.inputs)
        parameters = dict(args.parameters)
        runtime = load_model(args.model_id, provider=args.provider, zoo=zoo, variant=args.variant)
        result = runtime.infer(inputs=inputs, parameters=parameters)
        _save_outputs(dict(result.outputs), dict(args.outputs), result.sample_rate)
        print(_json_dump(result.as_dict()))
        return 0
    except (KeyError, ValueError, InferenceError, ModelZooError, OSError) as exc:
        print(f"puresound: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
