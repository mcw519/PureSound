"""Deterministic Acoustic World model comparisons and spatial failure search."""

from dataclasses import dataclass, replace
import hashlib
import heapq
import json
from pathlib import Path

import numpy as np

from puresound.audio.rir.render.dynamic import (
    DynamicSceneRender,
    near_speech_shares,
    render_dynamic_scene,
)
from puresound.audio.rir.scene.dynamic import (
    TALKER_ROLES,
    DynamicSceneSpec,
    migrate_render_settings,
)
from puresound.evaluation.world import PURPOSES, world_metrics

CASE_VERSION = "puresound.world-regression.v2"
LEGACY_CASE_VERSION = "puresound.world-regression.v1"
REPLAY_MODES = ("stored", "compare", "strict")


class RendererDriftError(ValueError):
    """Strict replay failed after model scoring. The full report is available."""

    def __init__(self, report):
        self.report = report
        drift = report["renderer_drift"]
        super().__init__("strict replay failed: " + drift.get("error", drift["status"]))


def digest(signal):
    return hashlib.sha256(np.asarray(signal, dtype="<f4").tobytes()).hexdigest()


def render_info(metadata):
    """Carry recorded versions and reference semantics without guessing old values."""
    keys = (
        "modal_model",
        "device_policy",
        "reference_policy",
        "reference_domain",
        "reference_window_domain",
        "reference_window_s",
    )
    versions = {"renderer": metadata["renderer"]}
    versions.update({k: metadata[k] for k in keys if k in metadata})
    if "hybrid_modal" in metadata:
        versions["modal_model"] = metadata["hybrid_modal"]["model"]
    return versions


def _same_scene(a, b):
    if a == b:
        return True
    # Disabled historical settings carry no acoustic information. Keep the
    # original record intact, and never equate active scattering with its removal.
    a, changed_a = migrate_render_settings(a)
    b, changed_b = migrate_render_settings(b)
    if changed_a or changed_b:
        return False
    # JSON turns tuples into lists and the parser normalizes 65 to 65.0.
    return a == b or json.loads(json.dumps(a)) == json.loads(json.dumps(b))


def _check_group(group):
    if not isinstance(group, str) or not group.strip():
        raise ValueError("a source family ID is required")


@dataclass(frozen=True)
class WorldCase:
    scene: DynamicSceneSpec
    assets: dict
    group: str
    # A mined v1 failure has no stored audio. Verify its original input at
    # dataset render time, without re-rendering every candidate during mining.
    legacy_input_sha256: str | None = None
    # Keep the four validated recording tracks only on original mined cases.
    # Augmentations inherit the provenance but intentionally change the audio.
    regression: dict | None = None
    regression_audio: DynamicSceneRender | None = None
    regression_variant: bool = False

    def __post_init__(self):
        _check_group(self.group)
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


class EvaluationReport(dict):
    """JSON report retaining only the four scored tracks for save_case."""

    def __init__(self, render, **fields):
        super().__init__(**fields)
        # Keep audio out of JSON and release the stems, timeline and dry clips.
        self.mixture = render.mixture
        self.references = render.references


def _check_audio(mixture, references):
    if set(references) != set(PURPOSES):
        raise ValueError("expected target, speech and near references")
    for track in (mixture, *references.values()):
        if (
            track.ndim != 1
            or not track.size
            or track.dtype.kind != "f"
            or track.dtype.itemsize != 4
            or track.shape != mixture.shape
            or not np.isfinite(track).all()
        ):
            raise ValueError("expected aligned, finite, nonempty float32 mono tracks")


def _check_models(models):
    if not models or any(not isinstance(k, str) or not k for k in models):
        raise ValueError("provide named model versions")


def evaluate_versions(case, models, *, cache=None, render=None):
    """Each named callable receives its own copy of exactly the same aligned mix.
    ``render`` scores audio rendered earlier, such as a saved case's, instead."""
    _check_models(models)
    if render is None:
        render = render_dynamic_scene(case.scene, case.assets, cache=cache)
    else:
        # A caller may reuse or mutate its buffers after evaluation.
        render = replace(
            render,
            mixture=render.mixture.astype(np.float32),
            references={k: v.astype(np.float32) for k, v in render.references.items()},
        )
    scene, hashes = case.scene.to_dict(), case.hashes
    _check_audio(render.mixture, render.references)
    if render.metadata["sample_rate"] != scene["sample_rate"]:
        raise ValueError("render sample rate differs from scene")
    if not _same_scene(render.metadata.get("scene", scene), scene) or (
        render.metadata.get("asset_hashes", hashes) != hashes
    ):
        raise ValueError("render differs from case")
    return _score(scene, hashes, render, models)


def _score(scene, hashes, render, models):
    report = EvaluationReport(
        render,
        scene=scene,
        input_sha256=digest(render.mixture),
        reference_sha256={k: digest(v) for k, v in render.references.items()},
        assets=hashes,
        **render_info(render.metadata),
        models={},
    )
    for version, enhance in models.items():
        output = np.asarray(
            enhance(render.mixture.copy(), scene["sample_rate"]), dtype=np.float32
        )
        if output.shape != render.mixture.shape or not np.isfinite(output).all():
            raise ValueError(f"{version} must return aligned, finite mono output")
        report["models"][version] = {
            "output_sha256": digest(output),
            "metrics": world_metrics(render, output),
        }
    return report


def _matches_scored(report, mixture, references):
    return (
        digest(mixture) == report["input_sha256"]
        and {k: digest(v) for k, v in references.items()} == report["reference_sha256"]
    )


def save_case(path, case, report, *, render=None):
    """Store numeric clips, the input and references the baseline scored, and
    the baseline in a non-pickle replay bundle. For a detached JSON report
    supply its original render explicitly."""
    scene = case.scene.to_dict()
    hashes = case.hashes
    if "reference_sha256" not in report:
        raise ValueError(
            "v1 has no scored recordings. Use upgrade_case to re-score it."
        )
    if report["assets"] != hashes or not _same_scene(report["scene"], scene):
        raise ValueError("case assets differ from evaluation")
    if render is None:
        if not isinstance(report, EvaluationReport):
            raise ValueError("provide the evaluation report or its scored render")
        render = report
    _check_audio(render.mixture, render.references)
    if not _matches_scored(report, render.mixture, render.references):
        raise ValueError("render differs from evaluation")
    record = dict(
        version=CASE_VERSION,
        group=case.group,
        scene=report["scene"],
        baseline=report,
    )
    clips = {f"clip_{k}": np.asarray(case.assets[k], dtype="<f4") for k in hashes}
    audio = {
        "input": render.mixture,
        **{f"reference-{k}": v for k, v in render.references.items()},
    }
    with Path(path).open("xb") as stream:
        np.savez_compressed(
            stream, record=json.dumps(record, allow_nan=False), **clips, **audio
        )


def _load_bundle(path):
    """Check the recording independently of the installed scene parser."""
    with np.load(path, allow_pickle=False) as data:
        record = json.loads(data["record"].item())
        if record["version"] not in (CASE_VERSION, LEGACY_CASE_VERSION):
            raise ValueError("unsupported regression version")
        _check_group(record["group"])
        baseline = record["baseline"]
        if record["scene"] != baseline["scene"]:
            raise ValueError("regression scene differs from baseline")
        scene = record["scene"]
        if scene["sample_rate"] != 16000:
            raise ValueError("expected 16 kHz regression audio")
        checksum = baseline.get("input_sha256")
        if (
            not isinstance(checksum, str)
            or len(checksum) != 64
            or any(c not in "0123456789abcdef" for c in checksum)
        ):
            raise ValueError("invalid regression input hash")
        try:
            assets = {k: data[f"clip_{k}"] for k in baseline["assets"]}
        except KeyError as exc:
            raise ValueError("missing regression asset") from exc
        if {s["asset_id"] for s in scene["sources"]} != set(assets) or any(
            x.ndim != 1
            or not x.size
            or not np.isfinite(x).all()
            or digest(x) != baseline["assets"][k]
            for k, x in assets.items()
        ):
            raise ValueError("regression asset hash mismatch")
        if record["version"] == LEGACY_CASE_VERSION:
            # v1 stored dry assets and scores only. Never classify a fresh
            # reconstruction as the audio the original models actually saw.
            if "reference_sha256" in baseline or any(
                k == "input" or k.startswith("reference-") for k in data.files
            ):
                raise ValueError("inconsistent v1 regression bundle")
            return record, assets, None
        try:
            mixture = data["input"]
            references = {
                k: data[f"reference-{k}"] for k in baseline["reference_sha256"]
            }
        except KeyError as exc:
            raise ValueError(
                "missing stored regression audio or reference hashes"
            ) from exc
        _check_audio(mixture, references)
        if not _matches_scored(baseline, mixture, references):
            raise ValueError("stored audio differs from baseline")
        metadata = {
            "scene": scene,
            "asset_hashes": baseline["assets"],
            "sample_rate": scene["sample_rate"],
            **render_info(baseline),
        }
        stored = DynamicSceneRender(
            mixture,
            {},
            {},
            references,
            {},
            metadata,
            {},
            acoustic_references=references
            if metadata.get("reference_domain") == "acoustic"
            else None,
        )
        return record, assets, stored


def _parse_case(record, assets):
    return WorldCase(
        DynamicSceneSpec.from_dict(record["scene"]), assets, record["group"]
    )


def load_case(path):
    """Return the scene, historical baseline and scored audio (None for v1).

    Loading validates the dry clips without requiring a render. Replay and
    upgrade verify the v1 input checksum before running any model.
    """
    record, assets, stored = _load_bundle(path)
    baseline = record["baseline"]
    if stored is not None:
        baseline = EvaluationReport(stored, **baseline)
    return _parse_case(record, assets), baseline, stored


def _score_legacy(case, baseline, models):
    render = render_dynamic_scene(case.scene, case.assets)
    _check_audio(render.mixture, render.references)
    actual = digest(render.mixture)
    if actual != baseline["input_sha256"]:
        raise ValueError(
            f"v1 input hash mismatch: expected {baseline['input_sha256']}, got {actual}. "
            "Reconstruct with the original renderer and settings."
        )
    return _score(case.scene.to_dict(), case.hashes, render, models)


def upgrade_case(source, destination, models):
    """Create a new v2 baseline from a verified v1 input and fresh scores."""
    _check_models(models)
    case, baseline, stored = load_case(source)
    if stored is not None:
        raise ValueError("upgrade requires a v1 regression case")
    if Path(destination).exists():
        raise FileExistsError(f"destination already exists: {destination}")
    report = _score_legacy(case, baseline, models)
    report["migration"] = {
        "source_version": LEGACY_CASE_VERSION,
        "input_sha256_verified": True,
        "original_references_verified": False,
        "original_baseline": baseline,
    }
    save_case(destination, case, report)
    return report


def _difference_db(stored, current):
    """Relative error with zero padding. Zero error has no finite dB value."""
    size = max(stored.size, current.size)
    a, b = (np.pad(x.astype(np.float64), (0, size - x.size)) for x in (stored, current))
    error = float(np.sum((b - a) ** 2))
    if not error:
        return None
    return float(10 * np.log10(error / max(float(np.sum(a * a)), 1e-12)))


def compare_recording(stored, render):
    """Measure drift against the scored tracks using an existing reconstruction."""
    if render.metadata["sample_rate"] != stored.metadata["sample_rate"]:
        raise ValueError("render sample rate differs from recording")
    fresh = render.audio()
    tracks = {}
    error = {}
    for key, original in stored.audio().items():
        current = fresh[key]
        if current.ndim != 1 or not np.isfinite(current).all():
            raise ValueError(f"invalid rendered track: {key}")
        before, after = digest(original), digest(current)
        tracks[key] = {
            "stored_samples": original.size,
            "current_samples": current.size,
            "length_delta_samples": current.size - original.size,
            "stored_sha256": before,
            "current_sha256": after,
            "sha256_match": before == after,
        }
        error[key] = None if before == after else _difference_db(original, current)
    identical = all(
        t["sha256_match"] and t["length_delta_samples"] == 0 for t in tracks.values()
    )
    return {
        "status": "identical" if identical else "changed",
        **render_info(render.metadata),
        "tracks": tracks,
        "error_db": error,
    }


def replay(path, models, *, mode="compare"):
    """Score stored v2 audio or reconstruct the verified v1 input in compare mode."""
    if mode not in REPLAY_MODES:
        raise ValueError(f"unsupported replay mode: {mode}")
    _check_models(models)
    record, assets, stored = _load_bundle(path)
    baseline = record["baseline"]
    if stored is None:
        if mode != "compare":
            raise ValueError(
                f"{mode} requires v2 recordings. Use compare or upgrade the v1 case first."
            )
        case = _parse_case(record, assets)
        current = _score_legacy(case, baseline, models)
        return {
            "baseline": baseline,
            "current": current,
            "renderer_drift": {
                "status": "input_verified",
                "source_version": LEGACY_CASE_VERSION,
                "input_sha256_verified": True,
                "original_references_verified": False,
                **render_info(current),
            },
        }
    current = _score(record["scene"], baseline["assets"], stored, models)
    drift = {"status": "skipped"}
    if mode != "stored":
        try:
            case = _parse_case(record, assets)
            drift = compare_recording(stored, render_dynamic_scene(case.scene, case.assets))
        except Exception as exc:
            # Only reconstruction is optional. Bundle and scoring errors propagate.
            drift = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    result = {"baseline": baseline, "current": current, "renderer_drift": drift}
    if mode == "strict" and drift["status"] != "identical":
        raise RendererDriftError(result)
    return result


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
        row.update(render_info(report))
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


def _stress_candidates(base, policy):
    """Yield the original and up to five perturbations, reusing the near baseline."""
    scene = base.scene
    if policy == "near":
        render = render_dynamic_scene(scene, base.assets)
        shares = near_speech_shares(scene, render)
        yield base, render
        del render
    else:
        wanted = TALKER_ROLES if policy == "speech" else ("target",)
        shares = {s.source_id: int(s.role in wanted) for s in scene.sources}
        yield base, None

    seen = [scene.sources]
    for turn in (0, 180):
        for pressure in (0, 6, 12):
            if not turn and not pressure:
                continue
            sources = []
            for source in scene.sources:
                # A scene stores one gain per source. Interpolate the two dB
                # directions for crossing talkers. Noise always gets louder.
                share = shares.get(source.source_id, 0)
                gain = source.gain_db + pressure * (1 - 2 * share)
                keys = source.keyframes
                if turn and share > 0.5:
                    keys = tuple(replace(k, yaw_deg=k.yaw_deg + turn) for k in keys)
                sources.append(
                    replace(source, keyframes=keys, gain_db=min(24, max(-60, gain)))
                )
            candidate = tuple(sources)
            if policy == "near":
                # With no predominantly near talker a turn changes nothing.
                # Gain limits can also collapse two pressures to the same scene.
                if candidate in seen:
                    continue
                seen.append(candidate)
            yield replace(base, scene=replace(scene, sources=candidate)), None


def search_extremes(cases, models, *, policy="target", limit=3, directory):
    """Rank gain and facing stress cases by the worst version's output SNR."""
    if policy not in PURPOSES or type(limit) is not int or limit < 1:
        raise ValueError("invalid stress search parameters")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    ranked = []
    count = 0
    for base in cases:
        for case, render in _stress_candidates(base, policy):
            report = evaluate_versions(case, models, render=render)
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
        selected.append(
            dict(case=filename, model=name, snr_db=score, **render_info(report))
        )
    result = dict(evaluated=count, policy=policy, worst=selected)
    (root / "extremes.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    return result
