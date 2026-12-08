import json

import numpy as np
import pytest
import soundfile as sf
import torch

from egs.rir_generation.phases.m6_bank.scripts.validate_m6_bank_contract import (
    build_fixture,
)
from puresound.audio.augmentation import AudioEffectAugmentor
from puresound.audio.rir.bank.loader import PreGeneratedRoomBank


def _write_room(root, room_id, distances, sr=16000, length=2400):
    """Write one room item: a 5-channel RIR WAV + metadata.json.

    Channel i gets a unit impulse at the sample matching ``distances[i]`` so the
    direct path (and therefore the recovered distance/DRR ordering) is exact.
    """
    sample_dir = root / room_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    labels = ["near_0", "near_1", "far_0", "far_1", "far_2"]
    rir = torch.zeros(5, length)
    for ch, dist in enumerate(distances):
        peak = int(round(dist / 343.0 * sr))
        rir[ch, peak] = 1.0
        # Tail placed beyond the 2.5 ms direct window so DRR is finite.
        rir[ch, peak + 100] = 0.3
    sf.write(str(sample_dir / "rir_5ch.wav"), rir.numpy().T, sr, subtype="FLOAT")
    channel_map = [
        {"channel": ch, "label": labels[ch], "distance_m": float(dist)}
        for ch, dist in enumerate(distances)
    ]
    metadata = {"scene": {"rt60": 0.45, "channel_map": channel_map}}
    (sample_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def _write_named_rir(root, room_id, rir_id, distances, sr=16000, length=2400):
    sample_dir = root / room_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    labels = ["near_0", "near_1", "far_0", "far_1", "far_2"]
    rir = torch.zeros(5, length)
    for ch, dist in enumerate(distances):
        peak = int(round(dist / 343.0 * sr))
        rir[ch, peak] = 1.0
    sf.write(str(sample_dir / f"{rir_id}.wav"), rir.numpy().T, sr, subtype="FLOAT")
    channel_map = [
        {"channel": ch, "label": labels[ch], "distance_m": float(dist)}
        for ch, dist in enumerate(distances)
    ]
    metadata = {"scene": {"rt60": 0.45, "channel_map": channel_map}}
    (sample_dir / f"{rir_id}.json").write_text(json.dumps(metadata), encoding="utf-8")


def _make_bank_folder(tmp_path):
    root = tmp_path / "hybrid_rir_db"
    _write_room(root, "room_000000", [0.5, 0.8, 2.5, 3.5, 4.5])
    _write_room(root, "room_000001", [0.4, 0.9, 2.2, 4.0, 5.2])
    return root


def test_bank_indexes_room_folders_and_splits_near_far(tmp_path):
    root = _make_bank_folder(tmp_path)
    bank = PreGeneratedRoomBank(str(root), wav_name="rir_5ch.wav")

    assert len(bank) == 2
    scene = bank.sample_scene()
    assert {c["label"] for c in scene["near"]} == {"near_0", "near_1"}
    assert {c["label"] for c in scene["far"]} == {"far_0", "far_1", "far_2"}

    # A room folder may hold several named RIRs, each its own item.
    named = tmp_path / "named_db"
    _write_named_rir(
        named, "room_000000", "room_000000_000000", [0.5, 0.8, 2.5, 3.5, 4.5]
    )
    _write_named_rir(
        named, "room_000000", "room_000000_000001", [0.6, 0.9, 2.6, 3.6, 4.6]
    )
    named_bank = PreGeneratedRoomBank(str(named))
    assert len(named_bank) == 2
    assert {room["id"] for room in named_bank._rooms} == {
        "room_000000_000000",
        "room_000000_000001",
    }


@pytest.mark.parametrize(
    "metadata",
    [
        b"\xff\xfe not text",
        b"[]",
        b"null",
        json.dumps({"scene": []}).encode(),
        json.dumps({"scene": {"channel_map": ["near_0"]}}).encode(),
        json.dumps(
            {"scene": {"channel_map": [{"label": "near_0", "distance_m": 0.5}]}}
        ).encode(),
        json.dumps(
            {"scene": {"channel_map": [{"channel": 0, "distance_m": "n/a"}]}}
        ).encode(),
        json.dumps(
            {
                "scene": {
                    "rt60": "high",
                    "channel_map": [{"channel": 0, "distance_m": 0.5}],
                }
            }
        ).encode(),
    ],
    ids=[
        "not_utf8",
        "list_root",
        "null_root",
        "scene_not_a_mapping",
        "entry_not_a_mapping",
        "entry_without_channel",
        "distance_not_a_number",
        "rt60_not_a_number",
    ],
)
def test_directory_bank_skips_a_room_whose_metadata_it_cannot_read(tmp_path, metadata):
    """One stray malformed item must not take the whole bank down at startup."""
    root = _make_bank_folder(tmp_path)
    _write_room(root, "room_000009", [0.5, 0.8, 2.5, 3.5, 4.5])
    (root / "room_000009" / "metadata.json").write_bytes(metadata)

    bank = PreGeneratedRoomBank(str(root))

    assert len(bank) == 2
    assert {room["id"] for room in bank._rooms} == {"room_000000", "room_000001"}


def test_manifest_bank_refuses_an_item_whose_rir_file_is_missing(tmp_path):
    """A partial copy has to fail at construction, not inside a training worker."""
    manifest = build_fixture(tmp_path)
    train_item = next(item for item in manifest.items if item.split == "train")
    (tmp_path / train_item.rir_path).unlink()

    with pytest.raises(ValueError, match="missing RIR file"):
        PreGeneratedRoomBank(str(tmp_path), split="train")
    assert len(PreGeneratedRoomBank(str(tmp_path), split="test")) == 1


def test_items_that_share_a_name_in_different_directories_keep_their_own_audio(tmp_path):
    """Item ids are only unique per directory, so the audio cache cannot key on them."""
    root = tmp_path / "bank"
    _write_named_rir(root, "room_a", "shared", [0.5, 0.8, 2.5, 3.5, 4.5])
    _write_named_rir(root, "room_b", "shared", [0.9, 1.2, 2.9, 3.9, 4.9])
    bank = PreGeneratedRoomBank(str(root))
    assert len(bank) == 2

    seen_rooms = set()
    for _ in range(40):
        scene = bank.sample_scene()
        impulse, metadata, sr = bank.select_channel(scene, source_role="foreground")
        # Channel i holds its unit impulse at the sample of its own distance.
        direct = int(torch.argmax(impulse.abs()))
        assert direct == round(metadata["source_receiver_distance"] / 343.0 * sr)
        seen_rooms.add(scene["wav_path"])
    assert len(seen_rooms) == 2


def test_manifestless_release_bank_refuses_legacy_split_mixing(tmp_path):
    build_fixture(tmp_path)
    (tmp_path / "rir_bank_manifest.json").unlink()

    with pytest.raises(ValueError, match="manifest is missing"):
        PreGeneratedRoomBank(str(tmp_path))


def test_channel_selection_follows_source_role_and_distance_override(tmp_path):
    root = _make_bank_folder(tmp_path)
    bank = PreGeneratedRoomBank(str(root))
    scene = bank.sample_scene()

    fg_imp, fg_meta, sr = bank.select_channel(scene, source_role="foreground")
    itf_imp, itf_meta, _ = bank.select_channel(scene, source_role="interferer")

    assert fg_meta["source_receiver_distance"] < 1.0
    assert itf_meta["source_receiver_distance"] > 2.0
    assert fg_meta["rt60"] == 0.45
    # DRR must be a finite number derived from the channel, not a placeholder.
    assert np.isfinite(fg_meta["drr_db"])
    assert fg_imp.shape[0] == 1 and itf_imp.shape[0] == 1

    # Restrict interferers to the far end; the nearest far channel (~2.2-2.5)
    # must be excluded. A fresh scene: the one above has already used a far
    # channel, and a used channel is not offered again.
    scene = bank.sample_scene()
    _, meta, _ = bank.select_channel(
        scene, source_role="interferer", distance_range_override=[4.0, 6.0]
    )
    assert meta["source_receiver_distance"] >= 4.0


def test_augmentor_bank_path_reuses_the_channel_and_bounds_its_cache(tmp_path):
    root = _make_bank_folder(tmp_path)
    aug = AudioEffectAugmentor()
    aug.init_room_bank({"used": True, "folder": str(root)})

    scene = aug.sample_room_scene()
    assert scene.get("_bank") is True

    wav = torch.randn(1, 16000)
    reverb, (rir_id, info) = aug.apply_rir(
        wav=wav, rir_mode="full", sr=16000, room_scene=scene, source_role="foreground"
    )
    assert rir_id.startswith("bank-")
    assert info["metadata"]["source_receiver_distance"] < 1.0

    # The clean-target second call reuses the cached channel via rir_id.
    clean, (rir_id2, _) = aug.apply_rir(
        wav=wav, rir_id=rir_id, rir_mode="direct", sr=16000
    )
    assert rir_id2 == rir_id
    assert reverb.shape[-1] >= wav.shape[-1]
    assert clean.shape[-1] >= 1

    # Simulated RIRs are cached by id with a bounded, oldest-first eviction.
    aug.simulated_rir_cache_size = 2
    aug.simulated_rir.clear()
    ids = []
    for _ in range(4):
        _reverb, (cached_id, _info) = aug.apply_rir(
            wav=torch.randn(1, 800),
            rir_mode="full",
            sr=16000,
        )
        ids.append(cached_id)
    assert len(aug.simulated_rir) == 2
    assert ids[0] not in aug.simulated_rir
    assert ids[-1] in aug.simulated_rir


def test_union_bank_serves_both_members_and_routes_scenes_home(tmp_path):
    """A union widens the pool without letting one member answer for another."""
    hybrid = tmp_path / "hybrid"
    _write_room(hybrid, "room_000000", [0.5, 0.8, 2.5, 3.5, 4.5])
    added = tmp_path / "added"
    _write_room(added, "room_000100", [0.4, 0.9, 2.2, 4.0, 5.2])

    aug = AudioEffectAugmentor()
    aug.init_room_bank(
        {
            "used": True,
            "banks": [
                {"name": "hybrid", "weight": 0.7, "folder": str(hybrid)},
                {"name": "added", "weight": 0.3, "folder": str(added)},
            ],
        }
    )
    assert aug.room_bank_kind == "union"
    assert len(aug.room_bank) == 2
    assert aug.room_bank.weights == pytest.approx([0.7, 0.3])

    seen = set()
    for _ in range(200):
        scene = aug.room_bank.sample_scene()
        seen.add(scene["union_member_name"])
        # Every draw must resolve against the bank that produced it.
        _impulse, metadata, _sr = aug.room_bank.select_channel(
            scene, source_role="foreground"
        )
        assert metadata["union_member_name"] == scene["union_member_name"]
        assert metadata["source_receiver_distance"] < 1.0
    assert seen == {"hybrid", "added"}

    # A scene the union did not hand out cannot be redeemed against it.
    stray = PreGeneratedRoomBank(str(hybrid)).sample_scene()
    with pytest.raises(ValueError, match="does not belong"):
        aug.room_bank.select_channel(stray)


def test_union_bank_rejects_bad_weights_and_stray_top_level_options(tmp_path):
    hybrid = tmp_path / "hybrid"
    _write_room(hybrid, "room_000000", [0.5, 0.8, 2.5, 3.5, 4.5])
    aug = AudioEffectAugmentor()

    with pytest.raises(ValueError, match="weights must be positive"):
        aug.init_room_bank(
            {"used": True, "banks": [{"folder": str(hybrid), "weight": 0}]}
        )
    # A folder left at the top level would silently apply to no member.
    with pytest.raises(ValueError, match="per-bank options at the top level"):
        aug.init_room_bank(
            {"used": True, "folder": str(hybrid), "banks": [{"folder": str(hybrid)}]}
        )
    with pytest.raises(ValueError, match="non-empty list"):
        aug.init_room_bank({"used": True, "banks": []})


@pytest.mark.parametrize("measured", [False, True])
def test_bank_uses_known_direct_arrival_for_drr_and_target_replay(tmp_path, measured):
    folder = tmp_path / "room"
    folder.mkdir()
    direct = 100
    if measured:
        scene = {"origin": "real"}
        extra = {"measured_alignment": {"channels": [{
            "status": "aligned", "channel": 0,
            "detected_onset_sample": 20, "shift_samples": direct - 20,
        }]}}
    else:
        scene = {"environment": {"sound_speed_m_s": 320}}
        extra = {"config": {"sound_speed": 343}}
    scene["channel_map"] = [{"channel": 0, "label": "near_0", "distance_m": 2.0}]
    (folder / "metadata.json").write_text(json.dumps({"scene": scene, **extra}))
    impulse = np.zeros(1200)
    impulse[direct] = -1
    impulse[direct + 400] = 2
    sf.write(folder / "rir_5ch.wav", impulse, 16000, subtype="FLOAT")

    augmentor = AudioEffectAugmentor(rir_algorithm="v2")
    augmentor.init_room_bank({"used": True, "folder": str(tmp_path)})
    excitation = torch.zeros(1, 1600)
    excitation[0, 400] = 1
    full = augmentor.apply_rir(excitation)
    short = augmentor.apply_rir(excitation, "direct", rir_id=full.detail.rir_id)
    assert full.detail.metadata["direct_sample"] == direct
    assert short.detail.metadata["direct_sample"] == direct
    assert full.detail.metadata["drr_db"] == pytest.approx(-6.0205999)
    torch.testing.assert_close(short.wav, -0.5 * excitation, atol=1e-6, rtol=0)

    resampled = augmentor.apply_rir(excitation, "direct", sr=8000, rir_id=full.detail.rir_id)
    assert resampled.detail.metadata["direct_sample"] == direct // 2
    assert full.detail.metadata["direct_sample"] == direct


def test_v2_refuses_a_measured_foreground_channel_without_a_response_start(tmp_path):
    folder = tmp_path / "room"
    folder.mkdir()
    channel_map = [
        {"channel": 0, "label": "near_0", "distance_m": 0.5},
        {"channel": 1, "label": "far_0", "distance_m": 3.0},
    ]
    metadata = {
        "scene": {"origin": "real", "channel_map": channel_map},
        "measured_alignment": {"channels": [
            {"status": "rejected", "channel": 0, "detected_onset_sample": 20, "shift_samples": 0},
        ]},
    }
    (folder / "metadata.json").write_text(json.dumps(metadata))
    sf.write(folder / "rir_5ch.wav", np.eye(2, 1200, 100).T, 16000, subtype="FLOAT")

    assert len(PreGeneratedRoomBank(str(tmp_path))) == 1
    with pytest.raises(ValueError, match="no response start.*near_0"):
        PreGeneratedRoomBank(str(tmp_path), rir_algorithm="v2")

    # An interferer is unrelated speech, so only the foreground needs the start.
    metadata["measured_alignment"]["channels"][0]["status"] = "aligned"
    (folder / "metadata.json").write_text(json.dumps(metadata))
    bank = PreGeneratedRoomBank(str(tmp_path), rir_algorithm="v2")
    scene = bank.sample_scene()
    assert bank.select_channel(scene, "foreground")[1]["direct_sample"] == 20
    assert bank.select_channel(scene, "interferer")[1]["direct_sample"] is None


def test_a_measured_channel_reports_the_gain_that_undoes_its_microphone_gain(tmp_path):
    # One diffuse tail in the room's own time, heard by two microphones with
    # unrelated gains; each file is cut 30 samples before its direct sound, the
    # way measured corpora ship them.
    sr, lead, mic_gains = 16000, 30, (0.02, 0.7)
    arrivals = (40, 160)  # samples of flight, 0.86 m and 3.43 m at 343.2 m/s
    time = np.arange(12000) / sr
    tail = np.random.default_rng(0).standard_normal(time.size) * 10 ** (-3 * time / 0.4)
    channels = []
    for arrival, mic_gain in zip(arrivals, mic_gains):
        response = 0.05 * tail
        response[:arrival] = 0.0
        response[arrival] = 40.0 / arrival
        channels.append(mic_gain * response[arrival - lead : arrival - lead + 8000])
    metadata = {
        "scene": {"origin": "real", "channel_map": [
            {"channel": i, "label": label, "distance_m": arrival * 343.2 / sr}
            for i, (label, arrival) in enumerate(zip(("near_0", "far_0"), arrivals))
        ]},
        "measured_alignment": {"channels": [
            {"status": "aligned", "channel": i, "detected_onset_sample": lead, "shift_samples": 0}
            for i in range(2)
        ]},
    }
    folder = tmp_path / "room"
    folder.mkdir()
    sf.write(folder / "rir_5ch.wav", np.stack(channels).T, sr, subtype="FLOAT")
    (folder / "metadata.json").write_text(json.dumps(metadata))

    def level_gains():
        bank = PreGeneratedRoomBank(str(tmp_path))
        scene = bank.sample_scene()
        return [
            bank.select_channel(scene, role)[1]["level_gain"]
            for role in ("foreground", "interferer")
        ]

    near, far = level_gains()
    assert near * mic_gains[0] == pytest.approx(far * mic_gains[1], rel=1e-4)

    # Without a response start there is no emission time to count from.
    metadata["measured_alignment"]["channels"][1]["status"] = "rejected"
    (folder / "metadata.json").write_text(json.dumps(metadata))
    assert level_gains() == [pytest.approx(near), None]

    # A window no louder than the end of the file is noise, not the room, and
    # a file that ends inside the window has nothing to measure.
    metadata["measured_alignment"]["channels"][1]["status"] = "aligned"
    (folder / "metadata.json").write_text(json.dumps(metadata))
    floor = np.random.default_rng(1).standard_normal((8000, 2))
    for unusable in (np.stack(channels).T + floor, np.stack(channels).T[:3000]):
        sf.write(folder / "rir_5ch.wav", unusable, sr, subtype="FLOAT")
        assert level_gains() == [None, None]
