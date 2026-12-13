"""Deterministic Acoustic World model comparisons and spatial failure search."""

from dataclasses import dataclass, replace
import hashlib
import heapq
import json
from pathlib import Path

import numpy as np

from puresound.audio.rir.render.dynamic import DynamicSceneRender, render_dynamic_scene
from puresound.audio.rir.scene.dynamic import DynamicSceneSpec
from puresound.evaluation.world import PURPOSES, world_metrics

CASE_VERSION = "puresound.world-regression.v2"


def digest(signal):
    return hashlib.sha256(np.asarray(signal, dtype="<f4").tobytes()).hexdigest()


@dataclass(frozen=True)
class WorldCase:
    scene: DynamicSceneSpec
    assets: dict
    group: str

    def __post_init__(self):
        if not isinstance(self.group, str) or not self.group.strip():
            raise ValueError("a source family ID is required")
        ids = {s.asset_id for s in self.scene.sources}
        if not ids.issubset(self.assets):
            raise ValueError("missing source clips")
        for key in ids:
            x = np.asarray(self.assets[key])
            if x.ndim != 1 or not x.size or not np.isfinite(x).all():
                raise ValueError("clips must be finite nonempty mono arrays")

    @property
    def hashes(self):
        return {
            name: digest(self.assets[name])
            for name in sorted({s.asset_id for s in self.scene.sources})
        }


def evaluate_versions(case, models, *, cache=None, render=None):
    """Each named callable receives its own copy of exactly the same aligned mix.
    ``render`` scores audio rendered earlier, such as a saved case's, instead."""
    if not models or any(not isinstance(k, str) or not k for k in models):
        raise ValueError("provide named model versions")
    if render is None:
        render = render_dynamic_scene(case.scene, case.assets, cache=cache)
    report = {
        "scene": case.scene.to_dict(),
        "input_sha256": digest(render.mixture),
        "reference_sha256": {k: digest(v) for k, v in render.references.items()},
        "assets": case.hashes,
        "renderer": render.metadata["renderer"],
        "models": {},
    }
    for version, enhance in models.items():
        output = np.asarray(
            enhance(render.mixture.copy(), case.scene.sample_rate), dtype=np.float32
        )
        if output.shape != render.mixture.shape or not np.isfinite(output).all():
            raise ValueError(f"{version} must return aligned, finite mono output")
        report["models"][version] = {
            "output_sha256": digest(output),
            "metrics": world_metrics(render, output),
        }
    return report


def _matches_scored(report, mixture, references):
    return digest(mixture) == report["input_sha256"] and {
        k: digest(v) for k, v in references.items()
    } == report["reference_sha256"]


def save_case(path, case, report):
    """Store numeric clips, the input and references the baseline scored, and
    the baseline in a non-pickle replay bundle."""
    if report["assets"] != case.hashes or report["scene"] != case.scene.to_dict():
        raise ValueError("case assets differ from evaluation")
    # Rendering repeats exactly on one machine; the hashes confirm it.
    render = render_dynamic_scene(case.scene, case.assets)
    if not _matches_scored(report, render.mixture, render.references):
        raise ValueError("render differs from evaluation")
    record = dict(
        version=CASE_VERSION,
        group=case.group,
        scene=case.scene.to_dict(),
        baseline=report,
    )
    clips = {f"clip_{k}": np.asarray(case.assets[k], dtype="<f4") for k in case.hashes}
    audio = {
        "input": render.mixture,
        **{f"reference-{k}": v for k, v in render.references.items()},
    }
    with Path(path).open("xb") as stream:
        np.savez_compressed(
            stream, record=json.dumps(record, allow_nan=False), **clips, **audio
        )


def load_case(path):
    """The case, its baseline report and, as a render, the input and
    references the baseline scored."""
    with np.load(path, allow_pickle=False) as data:
        record = json.loads(data["record"].item())
        if record["version"] != CASE_VERSION:
            raise ValueError("unsupported regression version")
        spec = DynamicSceneSpec.from_dict(record["scene"])
        baseline = record["baseline"]
        if record["scene"] != baseline["scene"]:
            raise ValueError("regression scene differs from baseline")
        case = WorldCase(
            spec, {k: data[f"clip_{k}"] for k in baseline["assets"]}, record["group"]
        )
        if case.hashes != baseline["assets"]:
            raise ValueError("regression asset hash mismatch")
        mixture = data["input"]
        references = {k: data[f"reference-{k}"] for k in baseline["reference_sha256"]}
        if not _matches_scored(baseline, mixture, references):
            raise ValueError("stored audio differs from baseline")
        metadata = {"sample_rate": spec.sample_rate, "renderer": baseline["renderer"]}
        stored = DynamicSceneRender(mixture, {}, {}, references, {}, metadata, {})
        return case, baseline, stored


def _difference_db(stored, current):
    """Level of ``current - stored`` in dB re ``stored``; None if identical."""
    size = max(stored.size, current.size)
    a, b = (np.pad(x.astype(np.float64), (0, size - x.size)) for x in (stored, current))
    error = float(np.sum((b - a) ** 2))
    if not error:
        return None
    return float(10 * np.log10(error / max(float(np.sum(a * a)), 1e-12)))


def replay(path, models):
    """Score ``models`` on the input and references stored with the case, the
    audio the baseline scored, on any machine and renderer version.
    ``renderer_drift`` gives the current renderer and how far its render of
    the scene is from each stored track."""
    case, baseline, stored = load_case(path)
    current = evaluate_versions(case, models, render=stored)
    render = render_dynamic_scene(case.scene, case.assets)
    fresh = render.audio()
    error = {k: _difference_db(v, fresh[k]) for k, v in stored.audio().items()}
    drift = {"renderer": render.metadata["renderer"], "error_db": error}
    return {"baseline": baseline, "current": current, "renderer_drift": drift}


def _translated(case, x, y):
    """Translate the entire microphone trajectory, preserving its orientation."""
    spec = case.scene
    mic = spec.room.receivers[0]
    delta = np.array([x - mic.pose.position_m[0], y - mic.pose.position_m[1], 0.0])
    keys = tuple(
        replace(k, position_m=tuple(np.add(k.position_m, delta)))
        for k in spec.receiver_keyframes
    )
    sensor = replace(
        mic, pose=replace(mic.pose, position_m=[x, y, mic.pose.position_m[2]])
    )
    return replace(
        case,
        scene=replace(
            spec, room=replace(spec.room, receivers=[sensor]), receiver_keyframes=keys
        ),
    )


def search_room(
    case,
    models,
    *,
    policy="target",
    threshold_db=3.0,
    variation_db=2.0,
    budget=45,
    resolution_m=0.25,
    directory=None,
):
    """Adaptive receiver map, using output SNR to retain sensitivity to muting.

    Sample a 3x3 grid first. Prioritize intervals bracketing the threshold,
    then steep changes. Intervals are bisected, so every sample lies on a line
    of that grid. Invalid geometry never counts as a model failure.
    The reported boundary segments bracket sampled changes, not guarantees
    about regions between samples.
    """
    if (
        policy not in PURPOSES
        or type(budget) is not int
        or budget < 9
        or not np.isfinite([threshold_db, variation_db, resolution_m]).all()
        or variation_db <= 0
        or resolution_m <= 0
        or not models
    ):
        raise ValueError("invalid search parameters")
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
    width, depth = case.scene.room.dimensions_m[:2]
    points = {}
    queue = []
    edges = []

    def sample(point):
        if point in points or len(points) >= budget:
            return
        x, y = point
        row = {"x_m": x, "y_m": y, "scores": {}}
        points[point] = row
        try:
            candidate = _translated(case, x, y)
        except ValueError as exc:
            row["invalid"] = str(exc)
            return
        report = evaluate_versions(candidate, models)
        row["input_sha256"] = report["input_sha256"]
        for name, result in report["models"].items():
            metrics = result["metrics"][policy]
            row["scores"][name] = (metrics["output"] or {}).get("snr_db")
        failed = [
            k for k, v in row["scores"].items() if v is not None and v < threshold_db
        ]
        row["failed"] = failed
        if directory is not None and failed:
            row["case"] = f"failure-{len(points):04}.npz"
            save_case(directory / row["case"], candidate, report)

    def inspect(a, b):
        if a not in points or b not in points:
            return
        gap = 0.0
        crossings = []
        for name in models:
            lo, hi = (points[p]["scores"].get(name) for p in (a, b))
            if lo is None or hi is None:
                continue
            gap = max(gap, abs(lo - hi))
            if (lo < threshold_db) != (hi < threshold_db):
                crossings.append(name)
        if not crossings and gap < variation_db:
            return
        distance = float(np.linalg.norm(np.subtract(a, b)))
        if distance <= resolution_m or len(points) >= budget:
            if crossings:
                edges.append(dict(a=a, b=b, models=crossings, width_m=distance))
        else:
            heapq.heappush(queue, (not crossings, -gap, -distance, a, b, crossings))

    xs, ys = ([float(d * f) for f in (0.1, 0.5, 0.9)] for d in (width, depth))
    for x in xs:
        for y in ys:
            sample((x, y))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if i:
                inspect((xs[i - 1], y), (x, y))
            if j:
                inspect((x, ys[j - 1]), (x, y))
    while queue:
        _, _, neg_distance, a, b, crossings = heapq.heappop(queue)
        if len(points) >= budget:
            if crossings:
                edges.append(dict(a=a, b=b, models=crossings, width_m=-neg_distance))
            continue
        mid = tuple(float((u + v) / 2) for u, v in zip(a, b))
        if mid == a or mid == b:
            continue
        sample(mid)
        # An unscored midpoint cannot narrow the bracket, which stays a boundary.
        unscored = [n for n in crossings if points[mid]["scores"].get(n) is None]
        if unscored:
            edges.append(dict(a=a, b=b, models=unscored, width_m=-neg_distance))
        inspect(a, mid)
        inspect(mid, b)
    worst = {}
    for name in models:
        valid = [r for r in points.values() if r["scores"].get(name) is not None]
        worst[name] = min(valid, key=lambda r: r["scores"][name]) if valid else None
    result = dict(
        policy=policy,
        metric="snr_db",
        threshold_db=threshold_db,
        variation_db=variation_db,
        budget=budget,
        resolution_m=resolution_m,
        points=list(points.values()),
        boundaries=edges,
        worst=worst,
    )
    if directory is not None:
        (directory / "map.json").write_text(
            json.dumps(result, allow_nan=False, indent=2) + "\n"
        )
    return result


def search_extremes(cases, models, *, policy="target", limit=3, directory):
    """Rank gain and facing stress cases by the worst version's output SNR."""
    if policy not in PURPOSES or type(limit) is not int or limit < 1:
        raise ValueError("invalid stress search parameters")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    ranked = []
    count = 0
    for base in cases:
        for turn in (0, 180):
            for pressure in (0, 6, 12):
                sources = []
                for source in base.scene.sources:
                    wanted = source.role == "target" or (
                        policy == "speech" and source.role == "interferer"
                    )
                    gain = source.gain_db + (-pressure if wanted else pressure)
                    keys = (
                        tuple(
                            replace(k, yaw_deg=k.yaw_deg + turn)
                            for k in source.keyframes
                        )
                        if wanted
                        else source.keyframes
                    )
                    sources.append(
                        replace(source, keyframes=keys, gain_db=min(24, max(-60, gain)))
                    )
                case = replace(base, scene=replace(base.scene, sources=tuple(sources)))
                report = evaluate_versions(case, models)
                count += 1
                scores = []
                for name, model in report["models"].items():
                    result = model["metrics"][policy]
                    score = (result["output"] or {}).get("snr_db")
                    if score is None:
                        continue
                    scores.append((score, name))
                if scores:
                    ranked.append((*min(scores), case, report))
                ranked.sort(key=lambda row: row[0])
                ranked = ranked[:limit]
    selected = []
    for i, (score, name, case, report) in enumerate(ranked):
        filename = f"stress-{i:03}.npz"
        save_case(root / filename, case, report)
        selected.append(dict(case=filename, model=name, snr_db=score))
    result = dict(evaluated=count, policy=policy, worst=selected)
    (root / "extremes.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    return result
