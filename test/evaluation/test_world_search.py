"""Offline replay, adaptive boundary, and interval detector checks."""

from dataclasses import replace
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from puresound.audio.rir.render.dynamic import DynamicRenderCache, render_dynamic_scene
from puresound.audio.rir.scene.device import DEVICE_PRESETS
from puresound.evaluation import world_search
from puresound.evaluation.reference import reference_metrics
from puresound.evaluation.world import _window_evidence, failure_intervals, si_sdr, world_metrics
from puresound.evaluation.world_search import (
    RendererDriftError,
    WorldCase,
    evaluate_versions,
    load_case,
    replay,
    save_case,
    search_room,
    search_extremes,
)
from tools.benchmark_world import fixture


def case(*, samples=5000):
    spec, assets = fixture("static", "v2")
    spec = replace(
        spec,
        late_reverb=False,
        max_order=0,
        duration_s=max(0.32, samples / spec.sample_rate),
        sources=(replace(spec.sources[0], repeat=False),),
    )
    return WorldCase(spec, {k: v[:samples] for k, v in assets.items()}, "family1")


def test_failure_detectors_and_policy():
    t = np.arange(16000) / 16000
    ref = np.sin(2 * np.pi * 500 * t) * 0.1
    noise = np.sin(2 * np.pi * 200 * t) * 0.1
    assert _window_evidence(ref, ref + noise, ref)["flags"] == []
    assert _window_evidence(ref, ref + noise, ref * 0.1)["flags"] == ["speech_loss"]
    assert _window_evidence(ref, ref + noise, ref + noise)["flags"] == ["noise_leakage"]
    assert _window_evidence(ref * 0, noise, noise)["flags"] == ["noise_leakage"]
    assert _window_evidence(ref * 0, noise, noise * 0)["flags"] == []
    frames = [
        dict(start_s=i / 2, end_s=1 + i / 2, flags=["speech_loss"] if i != 2 else [])
        for i in range(4)
    ]
    merged = failure_intervals(frames)
    assert [row["windows"] for row in merged] == [2, 1]
    assert merged[0]["end_s"] == 1.5


@pytest.mark.parametrize("output_value", [0.0, 0.2])
def test_silent_output_never_scores_as_sisdr_improvement(output_value):
    sr = 16000
    t = np.arange(sr) / sr
    target = 0.1 * np.sin(2 * np.pi * 400 * t)
    raw = target + 0.2 * np.sin(2 * np.pi * 700 * t)
    output = np.full_like(target, output_value)
    rendered = SimpleNamespace(
        metadata={"sample_rate": sr}, mixture=raw, references={"target": target},
    )
    scores = world_metrics(rendered, output)["target"]
    assert scores["input"]["si_sdr_db"] == pytest.approx(-6.0206)
    assert scores["output"]["si_sdr_db"] is None
    assert scores["windows"][0]["input_si_sdr_db"] == scores["input"]["si_sdr_db"]
    assert all(window["output_si_sdr_db"] is None for window in scores["windows"])
    assert all(window["improvement_db"] is None for window in scores["windows"])
    assert all(window["speech_collapse"] for window in scores["windows"])
    assert scores["failure_intervals"] == [{
        "kind": "speech_loss", "start_s": 0.0, "end_s": 1.0, "windows": 2,
        "speech_collapse_windows": 2,
    }]
    assert reference_metrics(output, target, sr)["si_sdr_db"] is None

    rendered.mixture = output
    scores = world_metrics(rendered, raw)["target"]
    assert scores["windows"][0]["input_si_sdr_db"] is None
    assert scores["windows"][0]["output_si_sdr_db"] == pytest.approx(-6.0206)
    assert scores["windows"][0]["improvement_db"] is None
    assert not scores["windows"][0]["speech_collapse"]


def test_sisdr_does_not_depend_on_candidate_or_reference_gain():
    target = np.array([-1., 1., -1., 1.])
    noise = np.array([-2., -2., 2., 2.])
    estimate = target + noise
    assert si_sdr(target * 1e-80, estimate * 1e-80) == pytest.approx(-6.0206)
    assert si_sdr(target, estimate * -2 + 3) == pytest.approx(-6.0206)
    assert si_sdr(target, target * 1e-80) == pytest.approx(120)
    assert si_sdr(target, noise) == pytest.approx(-120)


def test_shared_audio_copy_and_replay(tmp_path):
    data = case()

    def mute(x, sr):
        x[:] = 0
        return x

    models = {"mute": mute, "pass": lambda x, sr: x}
    result = evaluate_versions(data, models)
    assert result["models"]["pass"]["output_sha256"] == result["input_sha256"]
    assert (
        result["models"]["mute"]["metrics"]["target"]["failure_intervals"][0]["kind"]
        == "speech_loss"
    )
    path = tmp_path / "scene.npz"
    save_case(path, data, result)
    restored, baseline, _ = load_case(path)
    assert restored.hashes == data.hashes
    copy = tmp_path / "copy.npz"
    save_case(copy, restored, baseline)
    assert load_case(copy)[1] == baseline
    again = replay(path, models)
    assert again["current"]["models"] == result["models"]
    assert set(again["renderer_drift"]["error_db"].values()) == {None}
    with pytest.raises(FileExistsError):
        save_case(path, data, result)
    with pytest.raises(ValueError):
        evaluate_versions(data, {"bad": lambda x, sr: x[1:]})


@pytest.mark.parametrize(
    "algorithm,device", [("legacy", "ideal"), ("v2", "ideal"), ("v2", "smartphone")]
)
@pytest.mark.parametrize("gain", [0, 3, 12, -2, -11])
def test_save_exact_cached_tracks(tmp_path, algorithm, device, gain):
    data = case(samples=10000)
    scene = replace(
        data.scene,
        rir_algorithm=algorithm,
        device=DEVICE_PRESETS[device],
        sources=(replace(data.scene.sources[0], gain_db=gain),),
    )
    data = replace(data, scene=scene)
    cache = DynamicRenderCache()
    expected = render_dynamic_scene(scene, data.assets, cache=cache)
    path = tmp_path / "cached.npz"
    with patch.object(
        world_search, "render_dynamic_scene", wraps=render_dynamic_scene
    ) as render:
        report = evaluate_versions(data, {"pass": lambda x, sr: x}, cache=cache)
        save_case(path, data, report)
        render.assert_called_once()
    _, baseline, stored = load_case(path)
    assert baseline == json.loads(json.dumps(report, allow_nan=False))
    assert "modal_model" not in baseline
    if algorithm == "legacy":
        assert baseline["renderer"] == "puresound.dynamic_geometric_fdn.v2.1"
    for key, samples in stored.audio().items():
        assert samples.tobytes() == expected.audio()[key].tobytes()


def test_supplied_render_is_snapshotted_and_verified(tmp_path):
    data = case()
    source = render_dynamic_scene(data.scene, data.assets)
    report = evaluate_versions(data, {"pass": lambda x, sr: x}, render=source)
    path = tmp_path / "external.npz"
    detached = json.loads(json.dumps(report))
    save_case(tmp_path / "copy.npz", data, detached, render=source)
    source.mixture[:] = 0
    source.references["target"][:] = 0
    with pytest.raises(ValueError, match="differs from evaluation"):
        save_case(path, data, detached, render=source)
    with pytest.raises(ValueError, match="scored render"):
        save_case(path, data, detached)
    save_case(path, data, report)
    assert load_case(path)[1] == detached
    report.references["target"][:] = 0
    with pytest.raises(ValueError, match="differs from evaluation"):
        save_case(tmp_path / "invalid.npz", data, report)


def test_search_renders_once_per_candidate(tmp_path):
    models = {"mute": lambda x, sr: x * 0}
    with patch.object(
        world_search, "render_dynamic_scene", wraps=render_dynamic_scene
    ) as render:
        room = search_room(case(), models, budget=9, directory=tmp_path / "room")
        assert sum("case" in p for p in room["points"]) == render.call_count == 9
        render.reset_mock()
        stress = search_extremes([case()], models, directory=tmp_path / "stress")
        assert len(stress["worst"]) == 3
        assert stress["evaluated"] == render.call_count == 6


def test_replay_scores_the_stored_audio_after_the_renderer_changes(
    tmp_path, monkeypatch
):
    data = case()
    models = {"pass": lambda x, sr: x}
    result = evaluate_versions(data, models)
    path = tmp_path / "scene.npz"
    save_case(path, data, result)
    render = world_search.render_dynamic_scene

    def changed(*args, **kwargs):
        rendered = render(*args, **kwargs)
        rendered.references["target"] = rendered.references["target"] * 0.5
        return rendered

    monkeypatch.setattr(world_search, "render_dynamic_scene", changed)
    again = replay(path, models)
    assert again["current"]["models"] == result["models"]
    error = again["renderer_drift"]["error_db"]
    assert error["input"] is None
    assert error["reference-target"] == pytest.approx(-6.02, abs=0.01)
    drift = again["renderer_drift"]
    assert drift["status"] == "changed"
    track = drift["tracks"]["reference-target"]
    assert track["length_delta_samples"] == 0
    assert track["stored_sha256"] == result["reference_sha256"]["target"]
    assert track["current_sha256"] != track["stored_sha256"]
    assert not track["sha256_match"]
    with pytest.raises(RendererDriftError) as failure:
        replay(path, models, mode="strict")
    assert failure.value.report == again


@pytest.fixture
def recording(tmp_path):
    data = case()
    models = {"pass": lambda x, sr: x}
    path = tmp_path / "recording.npz"
    save_case(path, data, evaluate_versions(data, models))
    return path, models


@pytest.mark.parametrize("stage", ["_parse_case", "render_dynamic_scene"])
def test_reconstruction_is_independent_of_scoring(recording, stage):
    path, models = recording
    with patch.object(
        world_search, stage, side_effect=ValueError("unavailable")
    ) as fail:
        stored = replay(path, models, mode="stored")
        fail.assert_not_called()
        assert stored["renderer_drift"] == {"status": "skipped"}
        comparison = replay(path, models)
        assert comparison["current"] == stored["current"] == stored["baseline"]
        assert comparison["renderer_drift"] == {
            "status": "failed",
            "error": "ValueError: unavailable",
        }
        with pytest.raises(RendererDriftError, match="unavailable") as failure:
            replay(path, models, mode="strict")
        assert failure.value.report == comparison


def test_replay_propagates_invalid_options_and_model_failures(recording):
    path, models = recording
    with pytest.raises(ValueError, match="unsupported replay mode"):
        replay(path, models, mode="other")
    with pytest.raises(ValueError, match="aligned"):
        replay(path, {"bad": lambda x, sr: x[1:]})


@pytest.mark.parametrize("key", ["clip_speaker-a", "input", "reference-near"])
def test_replay_rejects_corrupt_recordings_before_scoring(recording, key):
    path, _ = recording
    with np.load(path, allow_pickle=False) as archive:
        tracks = dict(archive)
    tracks[key][0] += 1
    np.savez(path, **tracks)
    for mode in world_search.REPLAY_MODES:
        with pytest.raises(ValueError, match="hash mismatch|differs from baseline"):
            replay(path, {"never": lambda x, sr: pytest.fail("model ran")}, mode=mode)


def test_strict_cli_writes_scores_before_nonzero_exit(recording, monkeypatch):
    from tools import search_world

    path, models = recording
    output = path.with_suffix(".json")
    monkeypatch.setattr(search_world, "catalog_model", models.__getitem__)
    args = ["search_world", str(output), "--models", "pass", "--replay-mode", "strict"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as invalid:
        search_world.main()
    assert invalid.value.code == 2
    monkeypatch.setattr(sys, "argv", [*args, "--replay", str(path)])
    with patch.object(
        world_search, "render_dynamic_scene", side_effect=RuntimeError("offline")
    ):
        with pytest.raises(SystemExit) as failure:
            search_world.main()
    assert failure.value.code == 1
    report = json.loads(output.read_text())
    assert report["baseline"] == report["current"]
    assert report["renderer_drift"]["status"] == "failed"


def test_replay_older_versions_are_not_relabelled(recording):
    path, models = recording
    with np.load(path, allow_pickle=False) as archive:
        tracks = dict(archive)
    record = json.loads(tracks["record"].item())
    for key in (
        "reference_policy",
        "reference_domain",
        "reference_window_domain",
        "reference_window_s",
    ):
        record["baseline"].pop(key)
    record["baseline"]["renderer"] = "puresound.dynamic_geometric_fdn.v2.3"
    tracks["record"] = json.dumps(record)
    np.savez(path, **tracks)
    report = replay(path, models, mode="strict")
    assert report["baseline"] == report["current"] == record["baseline"]
    assert load_case(path)[2].acoustic_references is None
    drift = report["renderer_drift"]
    assert drift["renderer"] == "puresound.dynamic_geometric_fdn.v2.4"
    assert drift["reference_policy"] == "puresound.acoustic_reference.v1"
    assert drift["status"] == "identical"
    assert all(t["sha256_match"] for t in drift["tracks"].values())


def test_version_provenance_survives_modal_and_device_replay(tmp_path):
    data = case(samples=10000)
    scene = replace(
        data.scene,
        late_reverb=True,
        device=DEVICE_PRESETS["smartphone"],
        render_settings=replace(data.scene.render_settings, hybrid_modal=True),
    )
    data = replace(data, scene=scene)
    models = {"pass": lambda x, sr: x}
    path = tmp_path / "hybrid.npz"
    save_case(path, data, evaluate_versions(data, models))
    report = replay(path, models, mode="strict")
    stored = load_case(path)[2]
    assert stored.acoustic_references is None
    assert stored.device_references is stored.references
    assert stored.device_reference_stems is None
    assert set(stored.audio()) == {
        "input",
        "reference-target",
        "reference-speech",
        "reference-near",
    }
    for metadata in (*report.values(), stored.metadata):
        assert metadata["renderer"] == "puresound.dynamic_geometric_fdn.v2.4"
        assert metadata["modal_model"] == "moving_analytic_modal.v2"
        assert metadata["device_policy"] == "puresound.device.causal_mono.v1"
        assert metadata["reference_policy"] == "puresound.device_linear_reference.v2"
        assert metadata["reference_domain"] == "device"
        assert metadata["reference_window_domain"] == "acoustic"
        assert metadata["reference_window_s"] == 0.05


@pytest.mark.parametrize("delta", [-7, 0, 7])
def test_strict_replay_detects_changes_even_when_error_is_zero(recording, delta):
    path, models = recording
    # Make the stored tail exactly silent so zero padding masks the difference.
    data, _, audio = load_case(path)
    audio.mixture[-7:] = 0
    other = path.with_name("tail.npz")
    save_case(other, data, evaluate_versions(data, models, render=audio))
    length = len(audio.mixture)
    if delta > 0:
        audio.mixture = np.pad(audio.mixture, (0, delta))
    elif delta < 0:
        audio.mixture = audio.mixture[:delta]
    else:
        audio.mixture[-1] = -0.0
    with patch.object(world_search, "render_dynamic_scene", return_value=audio):
        with pytest.raises(RendererDriftError) as failure:
            replay(other, models, mode="strict")
    drift = failure.value.report["renderer_drift"]
    assert drift["status"] == "changed"
    assert drift["error_db"]["input"] is None
    track = drift["tracks"]["input"]
    assert track["stored_samples"] == length
    assert track["current_samples"] == length + delta
    assert track["length_delta_samples"] == delta
    assert not track["sha256_match"]
    assert all(t["sha256_match"] for k, t in drift["tracks"].items() if k != "input")


def test_adaptive_room_and_failure_library(tmp_path):
    data = case()

    def gate(x, sr):
        return x if np.std(x) > 0.012 else x * 0

    root = tmp_path / "search"
    results = search_room(data, {"gate": gate}, budget=18, directory=root)
    assert 9 < len(results["points"]) <= 18
    assert results["boundaries"]
    assert results["worst"]["gate"]["scores"]["gate"] < 3
    assert min(edge["width_m"] for edge in results["boundaries"]) < 1.5
    assert json.loads((root / "map.json").read_text())["policy"] == "target"
    replay(root / results["worst"]["gate"]["case"], {"gate": gate})
    flat = search_room(data, {"mute": lambda x, sr: x * 0}, budget=18)
    assert len(flat["points"]) == 9


def test_extremes(tmp_path):
    result = search_extremes(
        [case()],
        {"quiet": lambda x, sr: x * 0.05},
        limit=2,
        directory=tmp_path / "stress",
    )
    assert result["evaluated"] == 6
    assert len(result["worst"]) == 2
    for row in result["worst"]:
        assert load_case(tmp_path / "stress" / row["case"])[0].group == "family1"


def test_invalid_geometry_does_not_create_failures(tmp_path):
    data = case()
    a = data.scene.sources[0]
    fixed = replace(a, keyframes=(replace(a.keyframes[0], position_m=(3.0, 2.5, 1.4)),))
    moved = replace(data, scene=replace(data.scene, sources=(fixed,)))
    result = search_room(
        moved, {"pass": lambda x, sr: x}, budget=9, directory=tmp_path / "grid"
    )
    center = result["points"][4]
    assert "invalid" in center and center["scores"] == {}
    assert "case" not in center


def test_boundary_survives_an_invalid_midpoint(monkeypatch):
    data = case()
    width = data.scene.room.dimensions_m[0]

    def translated(case, x, y):
        if x == pytest.approx(0.3 * width):
            raise ValueError("inside an obstacle")
        return x

    def evaluated(x, models):
        score = {"output": {"snr_db": 0.0 if x < 0.3 * width else 10.0}}
        return {
            "renderer": "test",
            "input_sha256": "",
            "models": {"m": {"metrics": {"target": score}}},
        }

    monkeypatch.setattr(world_search, "_translated", translated)
    monkeypatch.setattr(world_search, "evaluate_versions", evaluated)
    result = search_room(data, {"m": None}, budget=18)
    # Failing at 0.1 W and passing at 0.5 W, with nothing scored in between.
    assert [edge["width_m"] for edge in result["boundaries"]] == [
        pytest.approx(0.4 * width)
    ] * 3
