"""Offline Cavora RIR-450 benchmark. See tools/README.md."""

import argparse
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from puresound.audio.rir.metrics import estimate_decay_time, octave_band_rir
from puresound.audio.rir.metrics.report import analyze_rir
from puresound.audio.rir.render.spatial import render_room_scene_spatial_rir
from puresound.audio.rir.scene.schema import (
    EnvironmentConfig,
    MaterialSpectrum,
    SurfaceMaterial,
)
from puresound.audio.rir.scene.world_presets import world_preset

TEST_SHA = "99bce81309221e0a41e5bd66ad56ef57c77fb81e953dac30a47aa01c435eb9c0"
BANDS = (125, 250, 500, 1000, 2000, 4000, 8000)
VALIDATION_SHA = "0b0aa5c1d1b762b6b30e0c8904acaa3a38c77172c7b911bc4774f866924f654e"
TRAIN_SHA = [
    "819d8996e189500cc7faa8e78a59507d545b3cd02145e09806d5d5dfd0132104",
    "66ee058a285ac7f9a32c764a8abde34b91524e1d28891b662b879bec9aa0d290",
    "c2cc15239f5210e23bb6fe0e1b0f53d8ee34c31d7db506cb74f684dd01aab486",
    "dff8eb157cd77b82a78a525c29bdb98205a9f02026c6c0305025e5bfb3ba19e6",
]
KEYS = ("drr_db", "c50_db", "c80_db", "edt_s", "t20_s", "t30_s")


def scene(row):
    base = world_preset("turn").room
    params = json.loads(row["simulation_parameters_json"])
    env = EnvironmentConfig(
        temperature_c=params["temperature"],
        relative_humidity_percent=params["humidity"],
        sound_speed_m_s=params["speed_of_sound_m_s"],
    )
    bands = row["frequency_bands"]
    materials = {
        m["surface"]: SurfaceMaterial(
            m["surface"],
            m["name"],
            m["category"],
            MaterialSpectrum(bands, m["absorption"]),
            MaterialSpectrum(bands, [m["scattering"]] * len(bands)),
            MaterialSpectrum(bands, [0.0] * len(bands)),
            "KEJIACT/Cavora-RIR",
        )
        for m in row["material_properties"]
    }
    surfaces = [replace(s, material_id=s.boundary, patches=[]) for s in base.surfaces]

    def port(template, key):
        spec = row[key + "_directivity"]
        x, y, z = spec["axis_xyz"] or (1, 0, 0)
        angles = np.degrees(
            [np.arctan2(y, x), np.arctan2(z, np.hypot(x, y)), 0]
        ).tolist()
        return replace(
            template,
            directivity_id="cardioid"
            if spec.get("pattern") == "cardioid"
            else "omnidirectional",
            pose=replace(
                template.pose,
                position_m=row[key + "_position"],
                orientation_ypr_deg=angles,
            ),
        )

    return replace(
        base,
        scene_id=row["rir_id"],
        room_type=row["room_type"],
        dimensions_m=row["room_dimensions"],
        objects=[],
        environment=env,
        surfaces=surfaces,
        materials=materials,
        sources=[port(base.sources[0], "source")],
        receivers=[port(base.receivers[0], "receiver")],
    )


def metrics(wave, fs, index):
    report = analyze_rir(
        wave,
        fs,
        direct_index=index,
        octave_centers_hz=(),
        noise_compensation=False,
        rir_algorithm="v2",
    )
    values = {k: report[k] for k in KEYS}
    for band in BANDS:
        fit = estimate_decay_time(
            octave_band_rir(wave, fs, band),
            fs,
            -5,
            -25,
            direct_index=index,
            noise_compensation=False,
            rir_algorithm="v2",
        )
        values[f"t20_{band}hz_s"] = None if fit is None else fit.rt60_s
    return values


def summary(rows):
    result = {}
    for k in (*KEYS, *(f"t20_{band}hz_s" for band in BANDS)):
        diff = [
            r["pure"][k] - r["cavora"][k]
            for r in rows
            if None not in (r["pure"][k], r["cavora"][k])
        ]
        result[k] = dict(
            n=len(diff),
            mae=float(np.mean(np.abs(diff))) if diff else None,
            bias=float(np.mean(diff)) if diff else None,
        )
    return result


def evaluate(
    path,
    minimum_fdn_center_hz=125,
    tail_energy_policy="transition",
    order="3",
    corridors=False,
):
    if path.is_dir():
        paths = [path / f"train-{i:05d}-of-00004.parquet" for i in range(4)]
        digest = [hashlib.sha256(f.read_bytes()).hexdigest() for f in paths]
        if digest != TRAIN_SHA or not corridors:
            raise ValueError("Expected all four Cavora train shards and --corridors")
        split = "train"
    else:
        paths = [path]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest not in (TEST_SHA, VALIDATION_SHA):
            raise ValueError("Expected Cavora RIR-450 test or validation parquet")
        split = "test" if digest == TEST_SHA else "validation"
    filters = [("room_type", "=", "corridor")] if corridors else None
    rows = []
    for r in pq.read_table(paths, filters=filters).to_pylist():
        wave, fs = sf.read(io.BytesIO(r["audio"]["bytes"]))
        if fs != r["sample_rate"] or wave.shape != (r["sample_count"],):
            raise ValueError(f"Unexpected WAV format for {r['rir_id']}")
        idx = round(fs * r["direct_arrival_s"])
        item = dict(
            id=r["rir_id"],
            room=r["room_type"],
            receiver=r["receiver_directivity"]["pattern"],
            cavora=metrics(wave, fs, idx),
        )
        rows.append(item)
        src = r["source_directivity"]
        if src["preset"] != "omni" or src["channel"] != 0:
            item["excluded"] = (
                src["preset"] if src["preset"] != "omni" else "nonzero source channel"
            )
            continue
        if len(r["material_properties"]) != 6 or not np.isclose(
            np.prod(r["room_dimensions"]), r["room_volume"], rtol=1e-8
        ):
            item["excluded"] = "non-shoebox geometry"
            continue
        room = scene(r)
        result = render_room_scene_spatial_rir(
            room,
            sample_rate=fs,
            duration_s=len(wave) / fs,
            max_order=None if order == "auto" else int(order),
            minimum_fdn_center_hz=minimum_fdn_center_hz,
            tail_energy_policy=tail_energy_policy,
            seed=r["random_seed"],
        )
        item["order"] = result.metadata["max_path_event_order"]
        item["capped"] = result.metadata["automatic_order_capped"]
        item["pure"] = metrics(result.receiver_rirs[0], fs, idx)

    paired = [r for r in rows if "pure" in r]
    return {
        "source": "KEJIACT/Cavora-RIR (CC BY 4.0)",
        "sha256": digest,
        "split": split,
        "order": order,
        "corridors_only": corridors,
        "minimum_fdn_center_hz": minimum_fdn_center_hz,
        "tail_energy_policy": tail_energy_policy,
        "revision": "d3d33ddf9961f98dafa820068fa774f1fcd6dc84",
        "url": "https://huggingface.co/datasets/KEJIACT/Cavora-RIR",
        "method": "Recomputed from WAV, PureSound spatial, geometric arrival, v2, no noise correction. Bias = PureSound minus Cavora.",
        "paired": summary(paired),
        "by_room": {
            name: summary([r for r in paired if r["room"] == name])
            for name in sorted({r["room"] for r in paired})
        },
        "by_receiver": {
            p: summary([r for r in paired if r["receiver"] == p])
            for p in ("omni", "cardioid")
        },
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--minimum-fdn-center-hz", type=int, choices=(125, 250, 500), default=125
    )
    parser.add_argument(
        "--tail-energy-policy", choices=("transition", "terminal"), default="transition"
    )
    parser.add_argument("--order", choices=("3", "4", "auto"), default="3")
    parser.add_argument("--corridors", action="store_true")
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            evaluate(
                args.parquet,
                args.minimum_fdn_center_hz,
                args.tail_energy_policy,
                args.order,
                args.corridors,
            ),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
