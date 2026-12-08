"""`VoiceIsolationDataset`: the real-recording pools, the physical mix level and
the scalar metadata each row carries.

The real far-field branch replaces the clean-speech-convolved-with-RIR far
channel with a genuine loudspeaker->air->mic recording drawn from a pool
manifest, no RIR applied; the real near-field branch makes a keep row whose
foreground is such a recording.
"""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from puresound.audio.augmentation import AudioEffectAugmentor
from puresound.config.augmentation import MixModeConfig, MixModeEntry
from puresound.task.voice_isolation import MIX_MODE_CODES, VoiceIsolationDataset

NAN = float("nan")

SPEECH_ARGS = {
    "used": True,
    "is_target": False,
    "prob": 1.0,
    "add_n_cases": 1,
    "snr_range": [-5, 5],
}


def _dataset_args(metafile_path, **overrides):
    args = {
        "metafile_path": str(metafile_path),
        "min_utt_length_in_seconds": 0.05,
        "min_utts_in_each_speaker": 2,
        "target_sr": 16000,
        "training_sample_length_in_seconds": 0.1,
        "audio_gain_normalized_to": None,
    }
    args.update(overrides)
    return args


def _write_pool(path, write_tone_wav, entries, duration=0.3, base_freq=300.0):
    """A pool manifest of tone wavs; ``entries`` is one (room, distance) per file."""
    lines = []
    for i, (room, distance) in enumerate(entries):
        wav_path = path.parent / path.stem / f"utt{i}.wav"
        write_tone_wav(wav_path, sample_rate=16000, duration=duration,
                       freq=base_freq + 40 * i)
        lines.append(json.dumps({"wav_path": str(wav_path), "room": room,
                                 "distance_m": distance, "speaker": f"{path.stem}{i}"}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _far_pool(tmp_path, write_tone_wav, **kw):
    entries = [("rm1", 1.5 + i) for i in range(4)]
    return _write_pool(tmp_path / "realfar.jsonl", write_tone_wav, entries, **kw)


def _near_pool(tmp_path, write_tone_wav, room="rm1", **kw):
    entries = [(room, 0.74)] * 3
    return _write_pool(tmp_path / "realnear.jsonl", write_tone_wav, entries,
                       base_freq=500.0, **kw)


# --------------------------------------------------------------------------- #
# Real far-field interferers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("lone_far_prob", [0.0, 1.0], ids=["target-present", "lone-far"])
def test_a_real_far_interferer_is_mixed_in_and_lone_far_strips_the_target(
    tmp_path, write_puresound_metafile, write_tone_wav, lone_far_prob
):
    metafile = write_puresound_metafile(tmp_path / "meta.csv", speakers=3)
    pool = _far_pool(tmp_path, write_tone_wav)
    dataset = VoiceIsolationDataset(
        **_dataset_args(metafile),
        augmentation_speech_args=SPEECH_ARGS,
        augmentation_realfar_args={"used": True, "prob": 1.0,
                                   "lone_far_prob": lone_far_prob,
                                   "pool_manifest": str(pool)},
        vad_label_args={"used": False},
    )
    assert len(dataset._realfar_pool) == 4

    sample = dataset[("corpus_spk0", 16000, 7)]

    assert sample["noisy_speech"].shape == (1, 1600)
    assert sample["clean_speech"].shape == (1, 1600)
    assert sample["noisy_speech"].abs().sum() > 0
    if lone_far_prob:
        assert sample["clean_speech"].abs().sum() == 0
    else:
        assert sample["clean_speech"].abs().sum() > 0
        assert not torch.allclose(sample["noisy_speech"], sample["clean_speech"])


@pytest.mark.parametrize("block", ["realfar", "realnear"])
def test_a_disabled_real_pool_consumes_no_randomness(
    tmp_path, write_puresound_metafile, write_tone_wav, block
):
    """A seeded item is identical whether the block is absent or disabled, so
    recipes without it regenerate what they always did."""
    metafile = write_puresound_metafile(tmp_path / "meta.csv", speakers=3)
    pool = (_far_pool if block == "realfar" else _near_pool)(tmp_path, write_tone_wav)

    def _sample(args):
        ds = VoiceIsolationDataset(
            **_dataset_args(metafile),
            augmentation_speech_args=SPEECH_ARGS,
            vad_label_args={"used": False},
            **{f"augmentation_{block}_args": args},
        )
        return ds[("corpus_spk0", 16000, 123)]

    baseline = _sample(None)
    disabled = _sample({"used": False, "prob": 1.0, "pool_manifest": str(pool)})

    assert torch.allclose(baseline["noisy_speech"], disabled["noisy_speech"])
    assert torch.allclose(baseline["clean_speech"], disabled["clean_speech"])


# --------------------------------------------------------------------------- #
# Real near-field keep rows
# --------------------------------------------------------------------------- #


def test_a_real_near_row_keeps_its_foreground_and_carries_the_pool_distances(
    tmp_path, write_puresound_metafile, write_tone_wav
):
    metafile = write_puresound_metafile(tmp_path / "meta.csv", speakers=3)
    dataset = VoiceIsolationDataset(
        **_dataset_args(metafile),
        augmentation_speech_args=SPEECH_ARGS,
        augmentation_realfar_args={"used": True, "prob": 0.0, "lone_far_prob": 1.0,
                                   "pool_manifest": str(_far_pool(tmp_path, write_tone_wav))},
        augmentation_realnear_args={"used": True, "prob": 1.0,
                                    "pool_manifest": str(_near_pool(tmp_path, write_tone_wav))},
        vad_label_args={"used": False},
    )
    assert len(dataset._realnear_pool) == 3

    sample = dataset[("corpus_spk0", 16000, 11)]

    # lone-far must never hit a keep row, even at lone_far_prob 1.0
    assert float(sample["target_absent"]) == 0.0
    assert sample["clean_speech"].abs().sum() > 0
    assert float(sample["foreground_distance"]) == pytest.approx(0.74)
    assert float(sample["nearest_interferer_distance"]) >= 1.0
    assert not torch.allclose(sample["noisy_speech"], sample["clean_speech"])


def test_a_real_near_row_prefers_an_interferer_from_the_same_room(
    tmp_path, write_puresound_metafile, write_tone_wav
):
    metafile = write_puresound_metafile(tmp_path / "meta.csv", speakers=3)
    # rmA entries at 2.0 m, rmB at 9.0 m: the pick shows in the distance label
    far_pool = _write_pool(
        tmp_path / "far_rooms.jsonl", write_tone_wav,
        [("rmA", 2.0), ("rmA", 2.0), ("rmB", 9.0), ("rmB", 9.0)],
    )
    dataset = VoiceIsolationDataset(
        **_dataset_args(metafile),
        augmentation_speech_args=SPEECH_ARGS,
        augmentation_realfar_args={"used": True, "prob": 0.0, "lone_far_prob": 0.0,
                                   "pool_manifest": str(far_pool)},
        augmentation_realnear_args={
            "used": True, "prob": 1.0,
            "pool_manifest": str(_near_pool(tmp_path, write_tone_wav, room="rmA")),
        },
        vad_label_args={"used": False},
    )

    for seed in range(5):
        sample = dataset[("corpus_spk0", 16000, seed)]
        assert float(sample["nearest_interferer_distance"]) == pytest.approx(2.0)


def test_real_near_turn_taking_silences_the_target_for_far_solo_stretches(
    tmp_path, write_puresound_metafile, write_tone_wav
):
    """The target is silenced while the mixture still carries the far
    interferer, so the row supervises "lone far voice = suppress"."""
    metafile = write_puresound_metafile(tmp_path / "meta.csv", speakers=3)
    # 6 s rows so the turn script fits conversational turns; far_first_prob 1.0
    # makes the row-initial far-solo turn deterministic.
    dataset = VoiceIsolationDataset(
        **_dataset_args(metafile, training_sample_length_in_seconds=6.0),
        augmentation_speech_args={**SPEECH_ARGS, "overlap_control": {
            "used": True, "no_overlap_prob": 0.0, "high_overlap_prob": 1.0,
            "high_overlap_range": [0.9, 1.0], "fade_samples": 8,
            "far_first_prob": 1.0}},
        augmentation_realfar_args={
            "used": True, "prob": 0.0, "lone_far_prob": 0.0,
            "pool_manifest": str(_far_pool(tmp_path, write_tone_wav, duration=7.0)),
        },
        augmentation_realnear_args={
            "used": True, "prob": 1.0, "turn_taking_prob": 1.0,
            "pool_manifest": str(_near_pool(tmp_path, write_tone_wav, duration=7.0)),
        },
        vad_label_args={"used": True, "backend": "energy",
                        "args": {"frame_length": 80, "hop_length": 40}},
    )

    gated = 0
    for seed in range(6):
        s = dataset[("corpus_spk0", 16000, seed)]
        clean, noisy = s["clean_speech"].view(-1), s["noisy_speech"].view(-1)
        # 10 ms frames where the target is silent but the mixture is not; the
        # row-initial far turn is at least 2 s long
        f = 160
        n_fr = clean.shape[0] // f
        c = clean[: n_fr * f].view(n_fr, f).abs().amax(dim=1)
        m = noisy[: n_fr * f].view(n_fr, f).abs().amax(dim=1)
        if ((c < 1e-4) & (m > 1e-3)).sum().item() >= 100:
            gated += 1
    assert gated >= 5, f"turn-taking produced far-solo stretches in only {gated}/6 rows"


# --------------------------------------------------------------------------- #
# Distance-level SIR
# --------------------------------------------------------------------------- #


def _physical_sirs(distances, *, order, rt60=0.4, speech_args=None):
    """Realized SIR of a 0.5 m foreground against one interferer per distance.

    Every source plays the same noise in one simulated room, so the SIR is the
    level relationship the mix gives the channels and nothing else.
    """
    torch.manual_seed(0)
    np.random.seed(0)
    augmentor = AudioEffectAugmentor()
    augmentor.init_room_simulator({
        "room_dim_range": [[6.0, 6.0], [5.0, 5.0], [3.0, 3.0]],
        "rt60_range": [rt60, rt60],
        "source_receiver_distance_range": [0.5, 0.5],
        "order": order,
        "hp_filter": False,
    })
    scene = {"room_dim": [6.0, 5.0, 3.0], "receiver": [3.0, 2.5, 1.5], "rt60": rt60}
    dry = torch.randn(1, 16000)

    def source(distance):
        applied = augmentor.apply_rir(
            wav=dry, sr=16000, room_scene=scene, distance_range_override=[distance] * 2
        )
        assert applied.detail.metadata["source_receiver_distance"] == pytest.approx(distance)
        return applied.wav, applied.detail.metadata

    vi = object.__new__(VoiceIsolationDataset)
    vi.augmentation_speech_args = SimpleNamespace(
        snr_range=[7.0, 7.0],
        mix_mode=MixModeConfig(
            used=True, modes=[MixModeEntry(name="physical", prob=1.0, physical=True)]
        ),
        **(speech_args or {}),
    )
    plan = SimpleNamespace(session=None, use_realfar=False)
    fg_wav, fg_metadata = source(0.5)
    sirs = []
    for distance in distances:
        wav, metadata = source(distance)
        *_, sir = vi._mix_foreground_with_interferers(
            fg_wav, [wav], (fg_wav, [wav]), plan,
            fg_metadata=fg_metadata, interferer_metadata=[metadata],
        )
        sirs.append(sir)
    return sirs


def test_a_drawn_sir_is_the_talkers_level_difference_whatever_the_gate_lets_through(tmp_path):
    # Two talkers in bursts, the interferer gated to a varying share of the row.
    # While it is audible it stays 6 dB under the foreground; the whole-row
    # energy ratio moves with the gate.
    rows = ["uttid, spkid, gender, path, length, sample rate, channels"]
    time = np.arange(32000) / 16000
    for speaker in range(2):
        bursts = np.sin(2 * np.pi * (1.5 + speaker) * time) > 0
        wav = 0.1 * np.sin(2 * np.pi * (200 + 300 * speaker) * time) * bursts
        path = tmp_path / f"s{speaker}.wav"
        sf.write(str(path), wav.astype("float32"), 16000)
        rows.append(f"s{speaker}, s{speaker}, m, {path}, 32000, 16000, 1")
    (tmp_path / "meta.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    dataset = VoiceIsolationDataset(
        **_dataset_args(tmp_path / "meta.csv", min_utts_in_each_speaker=1,
                        training_sample_length_in_seconds=2.0),
        augmentation_speech_args={
            **SPEECH_ARGS,
            "overlap_control": {"used": True, "no_overlap_prob": 0.0, "high_overlap_prob": 0.0},
            "mix_mode": {"used": True, "modes": [
                {"name": "fixed", "prob": 1.0, "sir_range": [6.0, 6.0]}]},
        },
        vad_label_args={"used": True, "backend": "energy",
                        "args": {"frame_length": 400, "hop_length": 160}},
    )

    talking, whole_row = [], []
    for seed in range(8):
        sample = dataset[("s0", 16000, seed)]
        near, far = sample["clean_speech"], sample["noisy_speech"] - sample["clean_speech"]
        talking.append(20.0 * math.log10(float(near.abs().max() / far.abs().max())))
        whole_row.append(10.0 * math.log10(float(near.square().sum() / far.square().sum())))

    assert talking == pytest.approx([6.0] * 8, abs=1.0)
    assert max(whole_row) - min(whole_row) > 3.0


def test_the_far_talker_reference_keeps_step_with_a_row_whose_speed_changed(tmp_path):
    # With no room and no noise the input is the target plus the far talker, so
    # what the target leaves of it is the far talker's reference -- also after a
    # speed change, where a copy taken before it would be a different pitch and
    # up to 5 % out of step.
    rows = ["uttid, spkid, gender, path, length, sample rate, channels"]
    time = np.arange(32000) / 16000
    for speaker in range(2):
        wav = 0.1 * np.sin(2 * np.pi * (200 + 300 * speaker) * time)
        path = tmp_path / f"s{speaker}.wav"
        sf.write(str(path), wav.astype("float32"), 16000)
        rows.append(f"s{speaker}, s{speaker}, m, {path}, 32000, 16000, 1")
    (tmp_path / "meta.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    dataset = VoiceIsolationDataset(
        **_dataset_args(tmp_path / "meta.csv", min_utts_in_each_speaker=1,
                        training_sample_length_in_seconds=2.0),
        augmentation_speech_args=SPEECH_ARGS,
        augmentation_speed_args={"used": True, "prob": 1.0, "speed_range": [0.95, 0.95]},
    )

    sample = dataset[("s0", 16000, 0)]
    far = sample["noisy_speech"] - sample["clean_speech"]
    error = (far - sample["far_target"]).square().sum() / far.square().sum()
    assert float(error) < 1e-3


def test_a_physical_mix_follows_the_inverse_distance_law_in_a_free_field():
    # No reflections: a source at d metres arrives at 1/d of its level at 1 m.
    sirs = _physical_sirs([1.0, 2.0], order=0)
    assert sirs == pytest.approx(
        [20.0 * math.log10(1.0 / 0.5), 20.0 * math.log10(2.0 / 0.5)], abs=0.1
    )


def test_a_physical_mix_keeps_a_farther_talker_quieter_than_a_nearer_one():
    # In a room the reverberant field does not fall with distance, so a talker
    # 3.2 times farther away is quieter, but by less than the 10.1 dB the
    # direct sound alone would lose.
    near, far = _physical_sirs([0.75, 2.4], order=-1)
    assert 0.0 < near < far < near + 20.0 * math.log10(2.4 / 0.75)


@pytest.mark.parametrize(
    "fg,interferers",
    [
        (None, [{"physical_gain": 0.2}]),
        ({"physical_gain": 0.5}, [{"physical_gain": None}]),
        ({"physical_gain": 0.5}, [{}]),
        ({"physical_gain": 0.5}, []),
    ],
    ids=["no-foreground-channel", "uncalibrated-channel", "folder-rir", "channel-count"],
)
def test_a_physical_mix_without_a_common_level_scale_draws_the_hard_sir(fg, interferers):
    vi = object.__new__(VoiceIsolationDataset)
    vi.augmentation_speech_args = SimpleNamespace(
        snr_range=[7.0, 7.0],
        mix_mode=MixModeConfig(
            used=True, modes=[MixModeEntry(name="physical", prob=1.0, physical=True)]
        ),
    )
    torch.manual_seed(0)
    fg_wav, interferer = torch.randn(1, 4000), 3.0 * torch.randn(1, 4000)
    *_, mode, sir = vi._mix_foreground_with_interferers(
        fg_wav,
        [interferer],
        (fg_wav, [interferer]),
        SimpleNamespace(session=None, use_realfar=False),
        fg_metadata=fg,
        interferer_metadata=interferers,
    )
    assert (mode, sir) == ("legacy", pytest.approx(7.0))


# --------------------------------------------------------------------------- #
# Scalar metadata
# --------------------------------------------------------------------------- #


def _metadata(**kwargs):
    defaults = dict(
        foreground_metadata=None,
        interferer_metadata=[],
        target_absent=False,
        background_speech_reference=None,
    )
    defaults.update(kwargs)
    return VoiceIsolationDataset._build_voice_isolation_metadata(
        object.__new__(VoiceIsolationDataset), **defaults
    )


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (
            {},
            dict(foreground_distance=NAN, foreground_drr=NAN,
                 nearest_interferer_distance=NAN, strongest_interferer_drr=NAN,
                 drr_gap=NAN, rt60=NAN, n_interferers=0.0, target_present=1.0,
                 has_background_speech=0.0),
        ),
        (
            dict(
                foreground_metadata={"source_receiver_distance": 0.5, "drr_db": 6.0,
                                     "rt60": 0.4},
                interferer_metadata=[
                    {"source_receiver_distance": 3.0, "drr_db": -4.0},
                    {"source_receiver_distance": 2.0, "drr_db": -9.0},
                ],
                target_absent=True,
                background_speech_reference=torch.ones(1, 10),
                mix_mode="physical",
                realized_speech_sir=4.5,
                turn_taking=1.0,
            ),
            dict(nearest_interferer_distance=2.0,   # min distance
                 strongest_interferer_drr=-4.0,     # max DRR
                 drr_gap=10.0,                      # foreground - strongest
                 n_interferers=2.0, target_absent=1.0, target_present=0.0,
                 has_background_speech=1.0, mix_mode=MIX_MODE_CODES["physical"],
                 realized_speech_sir=4.5, turn_taking=1.0),
        ),
        (
            # real rows carry a distance but no DRR/rt60 -- exactly the NaN
            # masking DistHeadRegressionLoss depends on
            dict(
                foreground_metadata={"source_receiver_distance": 0.74, "origin": "real"},
                interferer_metadata=[{"source_receiver_distance": 3.02, "origin": "real"}],
            ),
            dict(foreground_distance=0.74, foreground_drr=NAN,
                 nearest_interferer_distance=3.02, strongest_interferer_drr=NAN,
                 drr_gap=NAN),
        ),
    ],
    ids=["nothing-known", "synthetic-row", "real-row"],
)
def test_metadata_is_derived_from_the_right_sources_and_unknown_is_nan(kwargs, expected):
    """Auxiliary supervision and eval bucketing read these, so 'unknown' must be
    NaN, never a fabricated number."""
    md = _metadata(**kwargs)
    for key, value in expected.items():
        got = float(md[key])
        if math.isnan(value):
            assert math.isnan(got), key
        else:
            assert got == pytest.approx(value), key
