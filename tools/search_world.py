"""Find reproducible acoustic failures using local catalog models."""

import argparse
from dataclasses import replace
from html import escape
import json
from pathlib import Path

import numpy as np

from puresound.audio.rir.scene.world_presets import world_preset
from puresound.evaluation.world_search import (
    REPLAY_MODES,
    RendererDriftError,
    WorldCase,
    replay,
    search_extremes,
    search_room,
    upgrade_case,
)
from puresound.inference import load_model
from puresound.web.measurements import align_streaming_output
from puresound.web.world import load_assets


def catalog_model(version):
    runtime = load_model(version, provider="cpu")
    if runtime.sample_rate != 16000 or runtime.model.task not in (
        "noise_suppression",
        "voice_isolation",
    ):
        raise ValueError("select a 16 kHz enhancement model")

    def enhance(samples, rate):
        result = runtime.infer(inputs={"audio": samples}, parameters={})
        return align_streaming_output(
            np.asarray(result.outputs["audio"]).reshape(-1),
            latency_samples=int(result.metadata.get("latency_samples", 0) or 0),
            target_samples=len(samples),
        )

    return enhance


def map_svg(report, dims):
    """Only draw sampled points and threshold brackets, with shared axes."""
    width, depth = dims[:2]
    scale = 360 / max(width, depth)
    columns = len(report["worst"])
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {420 * columns} 480" font-family="sans-serif" font-size="12">',
        '<rect width="100%" height="100%" fill="#f7fafc"/>',
        f'<text x="24" y="23">Output SNR (dB) · {escape(report["policy"])} · orange below {report["threshold_db"]:g} dB · grey invalid · dashed threshold bracket</text>',
    ]
    for i, name in enumerate(report["worst"]):
        elements.extend(
            [
                f'<g transform="translate({i * 420 + 28},70)">',
                f'<text y="-18" font-weight="bold">{escape(name)}</text>',
                f'<rect width="{width * scale}" height="{depth * scale}" fill="white" stroke="#475569"/>',
            ]
        )
        for edge in report["boundaries"]:
            if name in edge["models"]:
                a, b = edge["a"], edge["b"]
                elements.append(
                    f'<path d="M{a[0] * scale},{(depth - a[1]) * scale} L{b[0] * scale},{(depth - b[1]) * scale}" stroke="#9a3412" stroke-dasharray="4 3"/>'
                )
        for row in report["points"]:
            x, y = row["x_m"], row["y_m"]
            v = row["scores"].get(name)
            color = (
                "#64748b"
                if v is None
                else "#c2410c"
                if v < report["threshold_db"]
                else "#0f766e"
            )
            label = "—" if v is None else f"{v:.1f}"
            elements.append(
                f'<g transform="translate({x * scale},{(depth - y) * scale})"><title>({x:g}, {y:g}) m · {label} dB</title><circle r="5" fill="{color}"/>'
            )
            if len(report["points"]) <= 25:
                elements.append(f'<text y="-9" text-anchor="middle">{label}</text>')
            elements.append("</g>")
        elements.append(
            f'<text y="{depth * scale + 23}">{width:g} × {depth:g} m · origin at lower left</text></g>'
        )
    return "\n".join(elements + ["</svg>"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--preset", default="approach")
    parser.add_argument(
        "--policy", choices=("target", "speech", "near"), default="target"
    )
    parser.add_argument("--budget", type=int, default=21)
    parser.add_argument("--threshold", type=float, default=3)
    parser.add_argument("--seed", type=int, default=42)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--replay", type=Path, help="score a v2 recording or verify and reconstruct v1"
    )
    action.add_argument(
        "--upgrade",
        type=Path,
        metavar="V1_CASE",
        help="verify a v1 input and save a new v2 baseline with the selected models",
    )
    parser.add_argument(
        "--replay-mode",
        choices=REPLAY_MODES,
        help="score stored audio only, compare reconstruction (default), or require exact audio",
    )
    args = parser.parse_args()
    if args.replay_mode and not args.replay:
        parser.error("--replay-mode requires --replay")
    models = {v: catalog_model(v) for v in args.models}
    if args.upgrade:
        try:
            upgrade_case(args.upgrade, args.output, models)
        except (ValueError, FileExistsError) as exc:
            parser.exit(1, f"Upgrade failed: {exc}\n")
        return
    if args.replay:
        failure = None
        try:
            result = replay(args.replay, models, mode=args.replay_mode or "compare")
        except RendererDriftError as exc:
            failure = str(exc)
            result = exc.report
        except ValueError as exc:
            parser.exit(1, f"Replay failed: {exc}\n")
        with args.output.open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
        if failure:
            parser.exit(1, f"{failure}. Report saved to {args.output}\n")
        return
    scene = replace(
        world_preset(args.preset, duration_s=5, seed=args.seed), rir_algorithm="v2"
    )
    assets = load_assets(
        scene, {}, Path(__file__).resolve().parents[1] / "puresound/web/static", None
    )
    case = WorldCase(scene, assets, "playground-samples")
    args.output.mkdir(parents=True, exist_ok=False)
    report = search_room(
        case,
        models,
        policy=args.policy,
        threshold_db=args.threshold,
        budget=args.budget,
        directory=args.output / "room",
    )
    (args.output / "room" / "map.svg").write_text(
        map_svg(report, scene.room.dimensions_m)
    )
    search_extremes(
        [case], models, policy=args.policy, directory=args.output / "stress"
    )


if __name__ == "__main__":
    main()
