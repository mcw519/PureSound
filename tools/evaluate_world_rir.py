"""Compare Acoustic World against an offline C4DM classroomOmni.zip (tools/README.md)."""

import argparse
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from puresound.audio.rir.metrics.report import analyze_rir
from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.audio.rir.scene.dynamic import MotionKeyframe
from puresound.audio.rir.scene.materials import sample_materialized_shoebox
from puresound.audio.rir.scene.world_presets import world_preset

RATE = 16000
BANDS = (125, 250, 500, 1000, 2000, 4000)
METRICS = ("drr_db", "c50_db", "edt_s", "t20_s")
ARCHIVE_SHA256 = "182f9cbc0809a4a8e99374da2870479ce1d5ebb602df8074544033160eca335a"


def classroom(x, y, advanced):
    base = world_preset("turn", room_type="classroom", seed=0)
    dims = [9.0, 7.5, 3.5]
    _, surfaces, materials, _ = sample_materialized_shoebox(
        dims, np.random.default_rng(0), "classroom", variation_scale=0
    )
    surfaces = [
        replace(
            wall,
            patches=[],
            material_id=(
                "linoleum_on_concrete:sampled"
                if wall.boundary == "floor"
                else "plasterboard:sampled"
            ),
        )
        for wall in surfaces
    ]
    src, mic = base.room.sources[0], base.room.receivers[0]
    position = (4.5, 0.5, 1.5)
    src = replace(
        src,
        directivity_id="omnidirectional",
        pose=replace(
            src.pose, position_m=list(position), orientation_ypr_deg=[90.0, 0.0, 0.0]
        ),
    )
    mic = replace(
        mic, pose=replace(mic.pose, position_m=[1.5 + x / 10, 1.85 + y / 10, 1.5])
    )
    room = replace(
        base.room,
        dimensions_m=dims,
        surfaces=surfaces,
        materials=materials,
        objects=[],
        sources=[src],
        receivers=[mic],
    )
    source = replace(
        base.sources[0], keyframes=(MotionKeyframe(0, position, 90),), repeat=False
    )
    settings = replace(
        base.render_settings, surface_scattering=advanced, hybrid_modal=advanced
    )
    return replace(
        base,
        room=room,
        sources=(source,),
        sample_rate=RATE,
        duration_s=0.06,
        max_order=4 if advanced else 2,
        rir_algorithm="v2",
        render_settings=settings,
    )


def metrics(signal):
    if signal.ndim != 1 or not np.isfinite(signal).all() or not np.any(signal):
        raise ValueError("Expected a finite, non-silent mono RIR")
    # Strong distant reflections can exceed the direct arrival.
    magnitude = np.abs(signal)
    onset = int(np.argmax(magnitude >= 0.1 * magnitude.max()))
    direct = onset + int(np.argmax(magnitude[onset : onset + RATE // 1000]))
    report = analyze_rir(
        signal, RATE, direct_index=direct, rir_algorithm="v2", octave_centers_hz=BANDS
    )
    result = {"arrival_ms": report["direct_sample"] * 1000 / RATE}
    result.update({key: report[key] for key in METRICS})
    for band, values in report["octave_bands"].items():
        result.update({f"{band}Hz_{key}": values[key] for key in METRICS})
    return result


def errors(rows, model):
    origin = rows["30x00y"]
    result = {}
    for key in origin["measured"]:
        differences = [
            row[model][key] - row["measured"][key]
            for row in rows.values()
            if None not in (row[model][key], row["measured"][key])
        ]
        if key == "arrival_ms":
            offset = origin[model][key] - origin["measured"][key]
            differences = [d - offset for d in differences]
            key = "relative_arrival_ms"
        result[key] = dict(
            count=len(differences),
            missing=len(rows) - len(differences),
            bias=float(np.mean(differences)) if differences else None,
            mae=float(np.mean(np.abs(differences))) if differences else None,
        )
    return result


def evaluate(path, full_grid=False):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Expected the original C4DM classroomOmni.zip")
    rows = {}
    xs, ys = (
        (range(0, 61, 5), range(0, 46, 5)) if full_grid else ((0, 30, 60), (0, 20, 45))
    )
    with zipfile.ZipFile(path) as archive:
        for x in xs:
            for y in ys:
                name = f"{x:02}x{y:02}y"
                raw, rate = sf.read(io.BytesIO(archive.read(f"Omni/{name}.wav")))
                if rate != 96000:
                    raise ValueError("Expected 96 kHz")
                row = {"measured": metrics(resample_poly(raw, 1, 6))}
                for model in ("v2", "advanced"):
                    spec = classroom(x, y, model == "advanced")
                    render = render_dynamic_scene(
                        spec, {spec.sources[0].asset_id: np.array([1.0])}
                    )
                    row[model] = metrics(render.mixture)
                rows[name] = row
    return {
        "sha256": ARCHIVE_SHA256,
        "positions": rows,
        "errors": {m: errors(rows, m) for m in ("v2", "advanced")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--all", action="store_true", help="Evaluate all 130 positions")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive, args.all), allow_nan=False, indent=2))
