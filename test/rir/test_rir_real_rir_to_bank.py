import json
import sys

import numpy as np
import pytest
import soundfile as sf

from egs.rir_generation.tools.measured import real_rir_to_bank as converter

SAMPLE_RATE = 16000


def _write_rir(path, channels=1, seconds=0.2):
    path.parent.mkdir(parents=True, exist_ok=True)
    rir = np.zeros((int(SAMPLE_RATE * seconds), channels), dtype=np.float32)
    rir[50, :] = 1.0
    rir[200:, :] = 0.01
    sf.write(path, rir, SAMPLE_RATE, subtype="FLOAT")


def _read_manifest(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_slr28_scan_assigns_documented_distances_per_channel(tmp_path):
    _write_rir(tmp_path / "in" / "RVB2014_type1_rir_smallroom1_near_angla.wav", channels=2)
    _write_rir(tmp_path / "in" / "RVB2014_type1_rir_smallroom1_far_angla.wav", channels=2)
    manifest = tmp_path / "m.jsonl"

    converter.scan_slr28(tmp_path / "in", tmp_path / "stage", manifest)

    entries = _read_manifest(manifest)
    assert sorted((e["distance_m"], e["channel"]) for e in entries) == [
        (0.5, 0),
        (0.5, 1),
        (2.0, 0),
        (2.0, 1),
    ]
    assert {e["room_id"] for e in entries} == {"reverb_smallroom1"}


def test_ace_scan_skips_positions_missing_from_the_distance_table(tmp_path):
    _write_rir(tmp_path / "in" / "Office_1" / "1" / "Single_a_RIR.wav")
    _write_rir(tmp_path / "in" / "Office_1" / "9" / "Single_b_RIR.wav")
    manifest = tmp_path / "m.jsonl"

    converter.scan_ace(tmp_path / "in", tmp_path / "stage", manifest)

    entries = _read_manifest(manifest)
    assert [(e["room_id"], e["distance_m"]) for e in entries] == [("ace_Office_1", 1.25)]
    assert entries[0]["measured_room"] == {
        "room_id": "ace_Office_1", "volume_m3": pytest.approx(3.32 * 4.83 * 2.95),
    }


def _write_but_capture(root, mic, distance, visibility="visible", late_peak=False):
    capture = root / "VUT_FIT_L207" / mic / "SpkID03_20170824_S" / "01"
    _write_rir(capture / "RIR" / "rir.wav")
    if late_peak:  # 22 ms after the start, a reflection outranks the first arrival.
        rir, _ = sf.read(capture / "RIR" / "rir.wav", dtype="float32")
        rir[400] = -2.0
        sf.write(capture / "RIR" / "rir.wav", rir, SAMPLE_RATE, subtype="FLOAT")
    (capture / "mic_meta.txt").write_text(
        f"$EnvVolume\t99.5\n$EnvMic1RelDistance\t{distance}\n"
        f"$EnvMic1SpeakerVisibility\t{visibility}\n"
        "$EnvMic1RelRT60\t1.4\n$EnvMic1RelRT20\t0.7\n",
        encoding="utf-8",
    )


def test_but_scan_carries_the_physical_room_and_volume_into_the_bank(tmp_path):
    _write_but_capture(tmp_path / "in", "MicID01", 0.6)
    _write_but_capture(tmp_path / "in", "MicID02", 2.5)
    manifest = tmp_path / "m.jsonl"

    converter.scan_but(str(tmp_path / "in"), str(manifest))
    converter.manifest_to_bank(str(manifest), str(tmp_path / "bank"), 1.0, SAMPLE_RATE, 1)

    # One acoustic space per loudspeaker position, one physical room for both.
    item = "VUT_FIT_L207__SpkID03_0000"
    scene = json.loads((tmp_path / "bank" / item / f"{item}.json").read_text())["scene"]
    assert [channel["measured_room"] for channel in scene["channel_map"]] == [
        {"room_id": "but_VUT_FIT_L207", "volume_m3": 99.5}
    ] * 2
    # The decay the record resolves, not the corpus' extrapolation to 60 dB.
    assert scene["rt60"] == 0.7


def test_a_but_near_source_is_seen_by_the_loudspeaker_and_starts_with_its_peak(tmp_path):
    _write_but_capture(tmp_path / "in", "MicID01", 0.5)
    _write_but_capture(tmp_path / "in", "MicID02", 0.6, late_peak=True)
    _write_but_capture(tmp_path / "in", "MicID03", 0.7, visibility="Non-visible")
    _write_but_capture(tmp_path / "in", "MicID04", 2.5, visibility="Non-visible", late_peak=True)
    manifest = tmp_path / "m.jsonl"

    converter.scan_but(str(tmp_path / "in"), str(manifest))
    converter.manifest_to_bank(str(manifest), str(tmp_path / "bank"), 1.0, SAMPLE_RATE, 8)

    distances = set()
    for sidecar in (tmp_path / "bank").glob("*/*.json"):
        channel_map = json.loads(sidecar.read_text())["scene"]["channel_map"]
        distances |= {(c["label"][:-2], c["distance_m"]) for c in channel_map}
    assert distances == {("near", 0.5), ("far", 2.5)}


def test_empty_diffrir_scan_warns_instead_of_failing(tmp_path, capsys):
    (tmp_path / "in").mkdir()
    manifest = tmp_path / "m.jsonl"

    converter.scan_diffrir(tmp_path / "in", tmp_path / "stage", manifest)

    assert "0 entries" in capsys.readouterr().err
    assert manifest.read_text() == ""


@pytest.mark.parametrize("scanner", ["scan_dechorate", "scan_brudex"])
def test_hdf5_corpora_name_the_missing_dependency(scanner, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "h5py", None)

    with pytest.raises(SystemExit, match="pip install h5py"):
        getattr(converter, scanner)(tmp_path, tmp_path / "stage", tmp_path / "m.jsonl")


def test_bank_assembly_is_deterministic_and_splits_by_distance(tmp_path):
    entries = []
    for index, distance in enumerate((0.3, 0.7, 1.5, 2.5, 3.5)):
        path = tmp_path / "rirs" / f"mic{index}.wav"
        _write_rir(path)
        entries.append(
            {
                "room_id": "room",
                "rir_path": str(path),
                "channel": 0,
                "distance_m": distance,
                "rt60": 0.4,
            }
        )
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(e) for e in entries), encoding="utf-8")

    first = converter.manifest_to_bank(str(manifest), str(tmp_path / "a"), 1.0, SAMPLE_RATE, 3, seed=5)
    converter.manifest_to_bank(str(manifest), str(tmp_path / "b"), 1.0, SAMPLE_RATE, 3, seed=5)

    assert first["items_written"] == 3
    for index in range(3):
        sidecars = [
            json.loads((tmp_path / name / f"room_{index:04d}" / f"room_{index:04d}.json").read_text())
            for name in ("a", "b")
        ]
        assert sidecars[0] == sidecars[1]
        channel_map = sidecars[0]["scene"]["channel_map"]
        assert sidecars[0]["scene"]["origin"] == "real"
        for channel in channel_map:
            expected = "near" if channel["distance_m"] < 1.0 else "far"
            assert channel["label"].startswith(expected)


def test_bank_records_where_each_response_starts_and_v2_serves_it(tmp_path):
    from puresound.audio.rir.bank.loader import PreGeneratedRoomBank

    entries = []
    for index, (distance, peak) in enumerate(((0.5, 400), (3.0, 50))):
        path = tmp_path / "rirs" / f"mic{index}.wav"
        _write_rir(path)
        if peak != 50:  # A later reflection of opposite sign outranks the direct sound.
            rir, _ = sf.read(path, dtype="float32")
            rir[peak] = -2.0
            sf.write(path, rir, SAMPLE_RATE, subtype="FLOAT")
        entries.append({"room_id": "room", "rir_path": str(path), "distance_m": distance})
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(e) for e in entries), encoding="utf-8")

    converter.manifest_to_bank(str(manifest), str(tmp_path / "bank"), 1.0, SAMPLE_RATE, 1)

    sidecar = json.loads((tmp_path / "bank" / "room_0000" / "room_0000.json").read_text())
    assert sidecar["measured_alignment"]["channels"] == [
        {"channel": channel, "status": "aligned", "rejection_reasons": [],
         "detected_onset_sample": 50, "shift_samples": 0}
        for channel in (0, 1)
    ]
    bank = PreGeneratedRoomBank(str(tmp_path / "bank"), rir_algorithm="v2")
    _, metadata, _ = bank.select_channel(bank.sample_scene(), "foreground")
    assert metadata["direct_sample"] == 50
