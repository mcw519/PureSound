"""Versioned, deterministic Acoustic World paired datasets and split isolation."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import soundfile as sf

from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.audio.rir.scene.world_presets import replace_room_materials
from puresound.evaluation.world import PURPOSES
from puresound.evaluation.world_search import (
    CASE_VERSION,
    LEGACY_CASE_VERSION,
    WorldCase,
    compare_recording,
    digest,
    load_case,
    render_info,
)

VERSION = "puresound.world-dataset.v1"
SPLITS = ("train", "validation", "test")


def _fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _scene_key(scene):
    # Ignore bookkeeping IDs and asset labels when checking for duplicate scenes.
    data = scene.to_dict()
    data["room"].pop("scene_id", None)
    for source in data["sources"]:
        source.pop("asset_id")
    return _fingerprint(data)


def variants(case: WorldCase, count, seed):
    """Yield deterministic acoustic variants without changing split identity."""
    if type(count) is not int or count < 0:
        raise ValueError("variant count must be nonnegative")
    for child in np.random.SeedSequence(seed).spawn(count):
        rng = np.random.default_rng(child)
        scene = case.scene
        render_seed = int(child.generate_state(1)[0])
        room = replace_room_materials(scene.room, scene.room.room_type, render_seed)
        sources = []
        for source in scene.sources:
            gain = float(np.clip(source.gain_db + rng.uniform(-6, 6), -60, 24))
            rotation = float(rng.uniform(-90, 90))
            keys = tuple(
                replace(k, yaw_deg=k.yaw_deg + rotation) for k in source.keyframes
            )
            sources.append(replace(source, gain_db=gain, keyframes=keys))
        yield replace(
            case,
            scene=replace(scene, seed=render_seed, room=room, sources=tuple(sources)),
            legacy_input_sha256=None,
            regression_audio=None,
            regression_variant=case.regression is not None,
        )


def mine_failures(paths, *, model, policy="target", threshold_db=3.0):
    """Select unique cases below the SNR threshold or with flagged windows."""
    if policy not in PURPOSES or not np.isfinite(threshold_db):
        raise ValueError("invalid mining criteria")
    seen = set()
    for path in sorted(map(Path, paths)):
        case, report, stored = load_case(path)
        if model not in report["models"]:
            raise ValueError(f"missing model version {model}")
        scores = report["models"][model]["metrics"][policy]
        value = (scores["output"] or {}).get("snr_db")
        key = (_scene_key(case.scene), tuple(sorted(case.hashes.items())))
        if key in seen or not (
            scores["failure_intervals"] or (value is not None and value < threshold_db)
        ):
            continue
        seen.add(key)
        source = {
            "file": path.name,
            "version": CASE_VERSION if stored is not None else LEGACY_CASE_VERSION,
            "baseline_sha256": _fingerprint(report),
            "model": model,
            "policy": policy,
            "threshold_db": float(threshold_db),
            "input_sha256": report["input_sha256"],
            **(render_info(report) if "renderer" in report else {}),
        }
        if stored is not None:
            source["reference_sha256"] = report["reference_sha256"]
        yield replace(
            case,
            legacy_input_sha256=report["input_sha256"] if stored is None else None,
            regression=source,
            regression_audio=stored,
        )


def _validate_splits(rows):
    owners = {}
    for row in rows:
        split = row["split"]
        if split not in SPLITS:
            raise ValueError("unexpected dataset split")
        labels = [("family", row["group"]), ("scene", row["scene_hash"])]
        labels.extend(("clip", sha) for sha in row["asset_hashes"].values())
        if "input_sha256" in row:
            labels.append(("mixture", row["input_sha256"]))
        for label in labels:
            if owners.setdefault(label, split) != split:
                raise ValueError(f"{label[0]} overlaps dataset splits")


def _check_regression(case, rendered, strict):
    if case.regression_variant:
        return {"status": "augmented", **render_info(rendered.metadata)}
    if case.legacy_input_sha256 is not None:
        if digest(rendered.mixture) != case.legacy_input_sha256:
            name = case.regression["file"] if case.regression else case.group
            raise ValueError(f"v1 input hash mismatch for mined case {name}")
        return {
            "status": "input_verified",
            "input_sha256_verified": True,
            "original_references_verified": False,
            **render_info(rendered.metadata),
        }
    if case.regression_audio is None:
        raise ValueError("missing v2 regression recording")
    drift = compare_recording(case.regression_audio, rendered)
    if strict and drift["status"] == "changed":
        raise ValueError(_drift_message(case.regression, drift))
    return drift


def _drift_message(source, drift):
    changed = [
        name for name, track in drift["tracks"].items()
        if not track["sha256_match"] or track["length_delta_samples"]
    ]
    return f"Renderer drift in {source['file']} ({source['model']}): {', '.join(changed)}"


def _write_item(job):
    folder, row, case, policy, strict = job
    root = Path(folder)
    target = root / row["split"] / row["id"]
    target.mkdir()
    rendered = render_dynamic_scene(case.scene, case.assets)
    if case.regression is not None:
        row["regression"] = case.regression
    if case.regression is not None or case.legacy_input_sha256 is not None:
        row["renderer_drift"] = _check_regression(case, rendered, strict)
    compared = row.get("renderer_drift", {}).get("tracks", {})
    tracks = rendered.audio()
    tracks.update(
        {f"dry-{name}": audio for name, audio in rendered.source_audio.items()}
    )
    paths = {}
    hashes = {}
    for name, wave in tracks.items():
        if not np.isfinite(wave).all():
            raise ValueError("nonfinite training signal")
        hashes[name] = compared[name]["current_sha256"] if name in compared else digest(wave)
        file = target / f"{name}.wav"
        sf.write(file, wave, case.scene.sample_rate, subtype="FLOAT")
        paths[name] = file.relative_to(root).as_posix()
    metadata = target / "metadata.json"
    metadata.write_text(
        json.dumps(rendered.metadata, allow_nan=False, sort_keys=True, indent=2) + "\n"
    )
    return {
        **row,
        "files": paths,
        "sha256": hashes,
        "metadata": metadata.relative_to(root).as_posix(),
        "input_sha256": hashes["input"],
        "samples": len(rendered.mixture),
        "sample_rate": case.scene.sample_rate,
        "reference": f"reference-{policy}",
    }


def build_dataset(destination, splits, *, policy="target", workers=1, strict=False):
    """Publish atomically. Strict builds reject any drift in mined v2 recordings."""
    if type(strict) is not bool:
        raise ValueError("strict must be boolean")
    if policy not in PURPOSES or type(workers) is not int or workers < 1:
        raise ValueError("invalid policy or worker count")
    if not splits or set(splits) - set(SPLITS):
        raise ValueError("expected train, validation or test splits")
    dest = Path(destination).resolve()
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as folder:
        root = Path(folder)
        jobs = []
        seen = set()
        for split in SPLITS:
            (root / split).mkdir()
            for case in splits.get(split, ()):
                scene_hash = _scene_key(case.scene)
                identity = _fingerprint([scene_hash, case.hashes])
                if (split, identity) in seen:
                    raise ValueError("duplicate dataset item")
                seen.add((split, identity))
                row = dict(
                    id=identity,
                    group=case.group,
                    split=split,
                    scene_hash=scene_hash,
                    asset_hashes=case.hashes,
                )
                jobs.append((folder, row, case, policy, strict))
        if not jobs:
            raise ValueError("empty dataset")
        _validate_splits(job[1] for job in jobs)
        if workers == 1:
            rows = list(map(_write_item, jobs))
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
                rows = list(pool.map(_write_item, jobs))
        _validate_splits(rows)
        # Report in manifest order in the parent, including for parallel builds.
        for row in rows:
            drift = row.get("renderer_drift")
            if drift and drift["status"] == "changed":
                warnings.warn(_drift_message(row["regression"], drift), stacklevel=2)
        manifest = dict(version=VERSION, policy=policy, items=rows)
        (root / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, allow_nan=False, indent=2) + "\n"
        )
        if not any(c.isspace() for c in str(dest)):
            for split in SPLITS:
                for name, track in (
                    ("wav2scp", "input"),
                    ("wav2ref", f"reference-{policy}"),
                ):
                    lines = [
                        f"{r['id']} {dest / r['files'][track]}\n"
                        for r in rows
                        if r["split"] == split
                    ]
                    (root / split / f"{name}.txt").write_text("".join(lines))
        root.rename(dest)
    return manifest


class WorldDataset:
    """Map-style SISO dataset. Use batch size one for variable-duration renders."""

    def __init__(self, root, split):
        self.root = Path(root)
        manifest = json.loads((self.root / "manifest.json").read_text())
        if manifest["version"] != VERSION or split not in SPLITS:
            raise ValueError("unsupported dataset version or split")
        _validate_splits(manifest["items"])
        self.items = [row for row in manifest["items"] if row["split"] == split]
        if not self.items:
            raise ValueError("empty split")
        self.split = split

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        import torch

        row = self.items[index]

        def read(track):
            path = (self.root / row["files"][track]).resolve()
            if not path.is_relative_to(self.root.resolve()):
                raise ValueError("dataset path outside root")
            data, rate = sf.read(path, dtype="float32")
            if (
                rate != row["sample_rate"]
                or data.shape != (row["samples"],)
                or digest(data) != row["sha256"][track]
            ):
                raise ValueError("dataset waveform mismatch")
            return torch.from_numpy(data)

        return dict(
            name=row["id"],
            sr=row["sample_rate"],
            noisy_speech=read("input"),
            clean_speech=read(row["reference"]),
            conditional_speech=torch.empty(0),
        )
