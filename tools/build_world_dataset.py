"""Build paired SISO training sets from Playground exports and mined failures."""

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import soundfile as sf

from puresound.audio.rir.scene.dynamic import DynamicSceneSpec
from puresound.dataset.world import SPLITS, build_dataset, mine_failures, variants
from puresound.evaluation.world_search import WorldCase, digest


def exported_case(path, group):
    """Read only the packaged scene and the dry recordings it references."""
    with zipfile.ZipFile(path) as archive:

        def read(name, limit):
            if archive.getinfo(name).file_size > limit:
                raise ValueError("oversized scene package member")
            return archive.read(name)

        data = json.loads(read("scene.json", 4 * 1024**2))
        spec = DynamicSceneSpec.from_dict(data["scene"])
        assets = {}
        for name in {s.asset_id for s in spec.sources}:
            record = data["assets"][name]
            raw = read(record["file"], spec.sample_rate * 120 * 4 + 4096)
            with sf.SoundFile(io.BytesIO(raw)) as clip:
                if (
                    clip.samplerate != spec.sample_rate
                    or clip.channels != 1
                    or len(clip) > 120 * spec.sample_rate
                ):
                    raise ValueError("invalid dry clip")
                samples = clip.read(dtype="float32")
            if digest(samples) != record["sha256"]:
                raise ValueError("dry asset hash mismatch")
            assets[name] = samples
    return WorldCase(spec, assets, group)


def generate(plan_path, output, workers=1, *, strict=False):
    plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_text())
    if plan.get("version") != "puresound.world-plan.v1":
        raise ValueError("unsupported build plan")
    splits = {k: [] for k in SPLITS}
    seed = np.random.SeedSequence(plan["seed"])
    for entry in plan["entries"]:
        split = entry["split"]
        if split not in SPLITS:
            raise ValueError("unknown split")
        if ("package" in entry) == ("failures" in entry):
            raise ValueError("select a scene package or failure folder")
        if "package" in entry:
            cases = [exported_case(plan_path.parent / entry["package"], entry["group"])]
        else:
            if split != "train":
                raise ValueError("mine failures for training only")
            directory = plan_path.parent / entry["failures"]
            paths = sorted(directory.glob("*.npz"))
            if not paths:
                raise ValueError("no failure cases found")
            cases = list(
                mine_failures(
                    paths,
                    model=entry["model"],
                    policy=plan["policy"],
                    threshold_db=entry.get("threshold_db", 3.0),
                )
            )
            if not cases:
                raise ValueError("no matching failures")
        for case in cases:
            splits[split].append(case)
            splits[split].extend(
                variants(
                    case,
                    entry.get("variants", 0),
                    int(seed.spawn(1)[0].generate_state(1)[0]),
                )
            )
    return build_dataset(
        output, splits, policy=plan["policy"], workers=workers, strict=strict
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--strict", action="store_true",
        help="reject changes to the input or any scored reference in mined v2 cases",
    )
    args = parser.parse_args()
    try:
        result = generate(args.plan, args.output, args.workers, strict=args.strict)
    except ValueError as exc:
        parser.exit(1, f"Dataset build failed: {exc}\n")
    print(f"{len(result['items'])} items in {args.output / 'manifest.json'}")
