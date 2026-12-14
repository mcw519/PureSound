"""World jobs share the existing store, exports and cancellation lifecycle."""

import io
import json
import time
import zipfile
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from puresound.audio.rir.scene.device import DEVICE_PRESETS
from puresound.audio.rir.scene.world_presets import world_preset
from puresound.web import WebService
from puresound.web.server import WebServiceError, _float_wav
from puresound.web.world import validate_request, sweep_scenes, world_zip
from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.evaluation.world import world_metrics


def request():
    scene = replace(
        world_preset("turn", duration_s=5.0), max_order=0, late_reverb=False
    )
    return {"kind": "world_render", "scene": scene.to_dict()}


def wait(service, job):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        state = service.jobs.snapshot(job["job_id"])
        if state["status"] in {"succeeded", "failed", "cancelled"}:
            return state
        time.sleep(0.01)
    pytest.fail("world job did not finish")


@pytest.mark.parametrize("dry_blend", [None, 1.0])
def test_world_voice_isolation_dry_blend_reaches_audio_and_report(monkeypatch, dry_blend):
    model_id = "voice-isolate-dpcrn-v8"
    service = WebService()
    expected = 0.9 if dry_blend is None else dry_blend

    def infer(*, inputs, parameters):
        assert parameters == ({} if dry_blend is None else {"dry_blend": dry_blend})
        return SimpleNamespace(
            outputs={"audio": inputs["audio"] * (1 - expected)},
            metadata={"dry_blend": expected},
        )

    monkeypatch.setattr(service, "_runtime", lambda *_: SimpleNamespace(
        sample_rate=16_000, model=service.zoo.get(model_id), infer=infer
    ))
    payload = {**request(), "model_id": model_id}
    if dry_blend is not None:
        payload.update(
            kind="world_sweep",
            dry_blend=dry_blend,
            axes=[
                {"parameter": "noise_gain_change_db", "values": [0]},
                {"parameter": "interferer_gain_change_db", "values": [0]},
            ],
        )
    job = wait(service, service.submit_world(payload))
    assert job["status"] == "succeeded", job["error"]
    result = job["result"]
    if dry_blend is not None:
        assert result["request"]["dry_blend"] == dry_blend
        result = result["cells"][0]["result"]
    assert result["model"]["dry_blend"] == expected
    microphone, output = (
        sf.read(io.BytesIO(service.run_output(result["run_id"], track).data), dtype="float32")[0]
        for track in ("input", "aligned")
    )
    np.testing.assert_array_equal(output, microphone * (1 - expected))


def test_world_rejects_invalid_voice_isolation_dry_blend():
    service = WebService()
    for bad_value in (True, None, "0.9", 0.09, 1.01, float("nan"), float("inf")):
        with pytest.raises(WebServiceError, match="dry_blend must be between"):
            service.submit_world({
                **request(), "model_id": "voice-isolate-dpcrn-v8", "dry_blend": bad_value,
            })
    with pytest.raises(WebServiceError, match="dry_blend requires a voice isolation model"):
        service.submit_world({**request(), "dry_blend": 0.9})
    with pytest.raises(WebServiceError, match="dry_blend requires a voice isolation model"):
        service.submit_world({
            **request(), "model_id": "noise-suppression-dpcrn-mamba-v3", "dry_blend": 0.9,
        })


def test_world_job_package_replays_and_exports(tmp_path):
    service = WebService(history_dir=tmp_path)
    job = wait(service, service.submit_world(request()))
    assert job["status"] == "succeeded", job["error"]
    report = job["result"]
    token = report["run_id"]
    with zipfile.ZipFile(
        io.BytesIO(service.run_output(token, "scene-package").data)
    ) as archive:
        saved = json.loads(archive.read("scene.json"))
        spec = validate_request({"scene": saved["scene"]})
        assets = {
            key: sf.read(io.BytesIO(archive.read(value["file"])), dtype="float32")[0]
            for key, value in saved["assets"].items()
        }
        rendered = render_dynamic_scene(spec, assets)
        original = sf.read(io.BytesIO(archive.read("input.wav")), dtype="float32")[0]
        np.testing.assert_array_equal(rendered.mixture, original)
        assert rendered.metadata["asset_hashes"] == report["metadata"]["asset_hashes"]
        # Generate the smaller download on demand, even after restarting.
        service = WebService(history_dir=tmp_path)
        edit = service.run_output(token, "scene-edit")
        assert edit.content_type == "application/zip"
        assert service.runs.get(token, "scene-edit") is None
        assert service.run_output("expired", "scene-edit") is None
        with zipfile.ZipFile(io.BytesIO(edit.data)) as compact:
            expected = {"scene.json"} | {r["file"] for r in saved["assets"].values()}
            assert set(compact.namelist()) == expected
            for name in expected:
                assert compact.read(name) == archive.read(name)
        from tools.build_world_dataset import exported_case

        path = tmp_path / "scene-edit.zip"
        path.write_bytes(edit.data)
        case = exported_case(path, "edit")
        np.testing.assert_array_equal(
            render_dynamic_scene(case.scene, case.assets).mixture, original
        )
    package, content_type, _ = service.job_export(job["job_id"], "zip")
    assert content_type == "application/zip"
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        assert {
            "scene-package.zip",
            "reference-target.wav",
            "reference-speech.wav",
            "reference-near.wav",
            "source-speaker-a.wav",
        } <= set(archive.namelist())
    page, _, _ = service.job_export(job["job_id"], "report")
    assert b"reference-speech" in page and b"all speech" in page
    restored = WebService(history_dir=tmp_path).jobs.snapshot(job["job_id"])
    assert restored["result"]["metadata"]["renderer"] == report["metadata"]["renderer"]


def test_short_speech_stoi_is_unavailable_in_job_history_and_exports(tmp_path):
    service = WebService(history_dir=tmp_path)
    base = world_preset("turn", duration_s=0.4)
    scene = replace(
        base, max_order=0, late_reverb=False,
        sources=tuple(replace(s, repeat=False) for s in base.sources),
    )
    samples = np.random.default_rng(4).normal(0, 0.02, 3200)
    upload = service.uploads.put(_float_wav(samples, 16000), "short.wav")
    assets = {s.asset_id: {"upload_id": upload["upload_id"]} for s in scene.sources}
    payload = {"scene": scene.to_dict(), "assets": assets}
    job = wait(service, service.submit_world(payload))
    assert job["status"] == "succeeded", job["error"]
    result = job["result"]
    saved = WebService(history_dir=tmp_path).jobs.snapshot(job["job_id"])["result"]
    package = service.run_output(result["run_id"], "scene-package").data
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        exported = json.loads(archive.read("report.json"))
    for report in (result, saved, exported):
        scores = report["metrics"]["target"]
        assert scores["input"]["stoi"] is scores["output"]["stoi"] is None
        assert scores["unavailable"]["stoi"] == "insufficient_frames"
        assert scores["output"]["si_sdr_db"] is not None
    page, _, _ = service.job_export(job["job_id"], "report")
    assert b"STOI needs more speech" in page
    assert b"<td>0.000</td>" not in page


def test_device_reference_tracks_are_available_in_history_and_exports(tmp_path):
    service = WebService(history_dir=tmp_path)
    scene = replace(
        world_preset("turn", duration_s=5),
        rir_algorithm="v2",
        max_order=0,
        late_reverb=False,
        reference_rir="direct",
        device=DEVICE_PRESETS["smartphone"],
    )
    job = wait(
        service,
        service.submit_world({"kind": "world_render", "scene": scene.to_dict()}),
    )
    assert job["status"] == "succeeded", job["error"]
    result = job["result"]
    assert result["metadata"]["reference_domain"] == "device"
    assert set(result["metrics"]) == {"target", "speech", "near"}
    restored = WebService(history_dir=tmp_path).jobs.snapshot(job["job_id"])["result"]
    assert restored["output_urls"] == result["output_urls"]
    package = service.run_output(result["run_id"], "scene-package").data

    def samples(data):
        # Separate WAV writes can have different PEAK chunk timestamps.
        with sf.SoundFile(io.BytesIO(data)) as stream:
            assert (
                stream.format,
                stream.subtype,
                stream.samplerate,
                stream.channels,
            ) == (
                "WAV",
                "FLOAT",
                scene.sample_rate,
                1,
            )
            return stream.read(dtype="float32")

    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        for name in ("target", "near", "speech", "source-speaker-a"):
            for prefix in ("reference-", "acoustic-reference-"):
                key = prefix + name
                assert key in restored["output_urls"]
                np.testing.assert_array_equal(
                    samples(archive.read(key + ".wav")).view(np.uint32),
                    samples(service.run_output(result["run_id"], key).data).view(
                        np.uint32
                    ),
                )
        assert not np.array_equal(
            samples(archive.read("reference-target.wav")),
            samples(archive.read("acoustic-reference-target.wav")),
        )
    page, _, _ = service.job_export(job["job_id"], "report")
    assert b"acoustic-reference-target" in page and b"Scores use reference-" in page


def test_sweep_bounds_failures_and_single_cell_retry():
    payload = {
        **request(),
        "kind": "world_sweep",
        "axes": [
            {"parameter": "noise_gain_change_db", "values": [-24, -12]},
            {"parameter": "target_distance_change_m", "values": [0, 100]},
        ],
    }
    cells = sweep_scenes(payload)
    assert [c["index"] for c in cells] == [0, 1, 2, 3]
    assert "error" in cells[1] and "scene" in cells[0]
    assert [c["index"] for c in sweep_scenes({**payload, "cell_indices": [2]})] == [2]
    payload["axes"][0]["values"] = list(range(14))
    with pytest.raises(ValueError, match="25"):
        sweep_scenes(payload)
    with pytest.raises(WebServiceError):
        WebService().submit_world({**request(), "scene": {}})


def test_cancel_sweep_retains_cell_states(monkeypatch):
    from puresound.audio.rir.render.dynamic import DynamicRenderCache

    cleared = []
    original_clear = DynamicRenderCache.clear

    def clear(cache):
        cleared.append(cache)
        original_clear(cache)

    monkeypatch.setattr(DynamicRenderCache, "clear", clear)
    service = WebService()
    calls = []

    def render(payload, spec, assets, progress, cache=None):
        calls.append(cache)
        if len(calls) == 2:
            service.jobs.cancel(job.job_id)
            progress(0.5, "rendering")
        return {"metrics": {}}

    monkeypatch.setattr(service, "_world_result", render)
    job = service.jobs.create("acoustic-world", kind="world_sweep")
    payload = {
        **request(),
        "kind": "world_sweep",
        "axes": [
            {"parameter": "noise_gain_change_db", "values": [-24, -12, -6]},
            {"parameter": "interferer_gain_change_db", "values": [-6]},
        ],
    }
    service._run_world_job(job.job_id, payload)
    state = service.jobs.snapshot(job.job_id)
    assert state["status"] == "cancelled"
    assert calls[0] is not None and calls[0] is calls[1]
    assert cleared == [calls[0]]
    assert [cell["status"] for cell in state["result"]["cells"]] == [
        "succeeded",
        "cancelled",
        "cancelled",
    ]
    package, content_type, _ = service.job_export(job.job_id, "zip")
    assert content_type == "application/zip"
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        saved = json.loads(archive.read("report.json"))
        assert saved["status"] == "cancelled"
    page, _, _ = service.job_export(job.job_id, "report")
    assert b"cancelled" in page and b"model limit map" in page


def test_empty_near_reference_reports_residual_and_policy_does_not_mutate_output():
    spec = replace(
        world_preset("turn", duration_s=0.2),
        near_radius_m=0.2,
        max_order=0,
        late_reverb=False,
    )
    assets = {s.asset_id: np.ones(3200, dtype=np.float32) * 0.01 for s in spec.sources}
    rendered = render_dynamic_scene(spec, assets)
    output = rendered.mixture.copy()
    before = output.copy()
    metrics = world_metrics(rendered, output)
    assert metrics["near"]["output"] is None
    assert all(
        w["improvement_db"] is None and w["residual_dbfs"] is not None
        for w in metrics["near"]["windows"]
    )
    np.testing.assert_array_equal(output, before)
    assert metrics["target"]["output"] is not None
    report = {"scene": spec.to_dict(), "scene_assets": {}, "metrics": metrics}
    assert world_zip(report, {}, {}, _float_wav)


def test_import_validation_rejects_unsafe_identifiers_before_ui_display():
    payload = request()
    payload["scene"]["sources"][0]["source_id"] = "<img onerror=alert(1)>"
    with pytest.raises(WebServiceError, match="IDs"):
        WebService().validate_world(payload)
    valid = WebService().validate_world(request())
    assert valid["scene"]["schema_version"] == "puresound.dynamic_scene.v2"


def test_overview_reports_the_scene_limits_and_every_room_type():
    from puresound.audio.rir.scene.dynamic import MAX_SPEED_M_S, MIN_MIC_DISTANCE_M
    from puresound.audio.rir.scene.materials import ROOM_TYPE_RECIPES

    overview = WebService().world_overview()
    assert overview["limits"]["speed_m_s"] == MAX_SPEED_M_S
    assert overview["limits"]["min_mic_distance_m"] == MIN_MIC_DISTANCE_M
    assert overview["materials"] == sorted(ROOM_TYPE_RECIPES)
    talkers = [
        tr["directivity_id"]
        for tr in overview["presets"]["approach"]["room"]["sources"]
        if tr["transducer_id"].startswith("speaker")
    ]
    assert set(talkers) == {"speech_human"}


def test_world_examples_have_playable_assets_and_complete_speech():
    from puresound.web.world import load_assets

    service = WebService()
    overview = service.world_overview()
    for scene in overview["presets"].values():
        spec = validate_request({"scene": scene})
        clips = load_assets(spec, {}, service.static_dir, None)
        for source in spec.sources:
            clip = clips[source.asset_id]
            assert np.isfinite(clip).all() and np.any(clip)
            if source.role != "noise":
                assert len(clip) <= round((spec.duration_s - source.start_s) * spec.sample_rate)


def test_world_speech_samples_keep_the_complete_original_utterance():
    from pathlib import Path
    from puresound.web.world import ASSETS

    service = WebService()
    original, rate = sf.read(Path(__file__).parents[1] / "test_case/1272-141231-0008.flac")
    for name in ("speaker-a", "speaker-a-2"):
        audio, actual_rate = sf.read(service.static_dir / ASSETS[name])
        assert actual_rate == rate == 16000
        assert len(audio) == len(original)
        normalized = original * (10 ** (-3 / 20) / np.max(np.abs(original)))
        np.testing.assert_allclose(audio, normalized, atol=1 / 32768)
    durations = {a["id"]: a["duration_s"] for a in service.world_overview()["assets"]}
    assert durations["speaker-a"] == len(original) / rate


def test_materials_are_redrawn_for_a_room_type_and_seed():
    service = WebService()
    base = request()["scene"]
    classroom = service.world_materials({"scene": base, "room_type": "classroom"})["scene"]
    assert classroom["room"]["room_type"] == "classroom"
    assert classroom["room"]["dimensions_m"] == base["room"]["dimensions_m"]
    reseeded = service.world_materials({"scene": {**classroom, "seed": 7}})["scene"]
    assert reseeded["room"]["room_type"] == "classroom"
    assert reseeded["room"]["materials"] != classroom["room"]["materials"]
    with pytest.raises(WebServiceError, match="room type"):
        service.world_materials({"scene": base, "room_type": "cathedral"})
    # A scene mid-edit (a keyframe too close to the microphone) can still
    # change room type; only the room is checked.
    broken = json.loads(json.dumps(base))
    broken["sources"][0]["keyframes"][0]["position_m"] = [1.05, 2.5, 1.4]
    office = service.world_materials({"scene": broken, "room_type": "office", "seed": 3})["scene"]
    assert office["seed"] == 3 and office["sources"] == broken["sources"]


def test_levels_report_each_source_and_the_ratios_between_roles():
    from types import SimpleNamespace

    from puresound.evaluation.world import world_levels

    tone = np.sin(np.arange(1600) * 0.3)
    hiss = np.cos(np.arange(1600) * 1.1)
    rendered = SimpleNamespace(
        mixture=tone + 0.1 * hiss,
        stems={"a": tone, "b": 0.5 * tone, "n": 0.1 * hiss},
        timeline={"sources": {"a": {"role": "target"}, "b": {"role": "interferer"}, "n": {"role": "noise"}}},
    )
    levels = world_levels(rendered)
    assert levels["sources_dbfs"]["a"] - levels["sources_dbfs"]["b"] == pytest.approx(20 * np.log10(2))
    assert levels["target_to_interferer_db"] == pytest.approx(20 * np.log10(2))
    # The two talkers add in amplitude: 1.5 times the tone, over the noise.
    assert levels["speech_to_noise_db"] == pytest.approx(
        20 * np.log10(1.5) + levels["sources_dbfs"]["a"] - levels["sources_dbfs"]["n"]
    )
    rendered.timeline["sources"]["b"]["role"] = "target"
    quiet = world_levels(rendered)
    assert quiet["target_to_interferer_db"] is None and quiet["speech_to_noise_db"] is not None


def test_running_sweeps_poll_cell_scores_without_audio():
    from puresound.web.world import sweep_progress

    assert sweep_progress(None) is None and sweep_progress({"metrics": {}}) is None
    result = {
        "axes": [{"parameter": "noise_db", "values": [0]}, {"parameter": "interferer_db", "values": [0, 6]}],
        "cells": [
            {"index": 0, "x": 0, "y": 0, "status": "succeeded", "result": {"output_urls": {"input": "/x"}, "metrics": {"fixed": {"input": {"si_sdr_db": 1.5}, "output": {"si_sdr_db": 4.5}}, "near": {"output": None}}}},
            {"index": 1, "x": 0, "y": 6, "status": "queued"},
        ],
    }
    progress = sweep_progress(result)
    assert progress["cells"][0]["si_sdr_db"] == {"fixed": 4.5, "near": None}
    assert progress["cells"][0]["input_si_sdr_db"] == {"fixed": 1.5, "near": None}
    assert progress["cells"][1]["status"] == "queued" and "result" not in progress["cells"][1]


def test_a_streaming_model_a_few_ms_short_is_padded():
    from puresound.web.world import render_report

    spec = validate_request(request())
    assets = {s.asset_id: np.ones(3200, dtype=np.float32) * 0.01 for s in spec.sources}
    report, audio, _ = render_report(spec, assets, lambda x, sr: x[:-128] * 0.5, None, lambda v, p: None)
    assert len(audio["aligned"]) == len(audio["input"])
    assert not np.any(audio["aligned"][-128:])
    with pytest.raises(ValueError, match="length"):
        render_report(spec, assets, lambda x, sr: x[: len(x) // 2], None, lambda v, p: None)



def busy_request():
    return {"kind": "world_sweep", "scene": world_preset("busy", duration_s=2.0).to_dict()}


def test_sweep_offsets_move_every_source_of_a_kind():
    base = world_preset("busy", duration_s=2.0)
    payload = {
        **busy_request(),
        "axes": [
            {"parameter": "noise_gain_change_db", "values": [-6]},
            {"parameter": "interferer_gain_change_db", "values": [3]},
        ],
    }
    [cell] = sweep_scenes(payload)
    gains = {s.source_id: s.gain_db for s in cell["scene"].sources}
    for source in base.sources:
        change = {"noise": -6, "interferer": 3, "target": 0}[source.role]
        assert gains[source.source_id] == source.gain_db + change
    payload["axes"][1] = {"parameter": "target_distance_change_m", "values": [0.5]}
    [cell] = sweep_scenes(payload)
    mic = np.array(base.room.mic_pos)
    before = np.array(base.sources[0].keyframes[0].position_m)
    after = np.array(cell["scene"].sources[0].keyframes[0].position_m)
    assert np.linalg.norm(after - mic) == pytest.approx(np.linalg.norm(before - mic) + 0.5)


def test_sweep_rejects_a_parameter_with_nothing_to_change():
    scene = request()["scene"]
    scene["sources"] = [s for s in scene["sources"] if s["role"] != "noise"]
    scene["room"]["sources"] = [t for t in scene["room"]["sources"] if t["transducer_id"] != "noise"]
    payload = {
        "kind": "world_sweep",
        "scene": scene,
        "axes": [
            {"parameter": "noise_gain_change_db", "values": [-6, 0]},
            {"parameter": "interferer_gain_change_db", "values": [0]},
        ],
    }
    with pytest.raises(ValueError, match="no noise source"):
        sweep_scenes(payload)


def test_overview_offers_task_defaults_and_every_sample():
    overview = WebService().world_overview()
    assert overview["policy_defaults"] == {"noise_suppression": "speech", "voice_isolation": "near"}
    assert {"speaker-a-2", "hum", "babble"} <= {a["id"] for a in overview["assets"]}
    assert overview["limits"]["sources"] == 8
    assert overview["limits"]["renderer"]["defaults"]["mixing_time_ms"] == 24
    assert overview["sweep_parameters"] == ["noise_gain_change_db", "interferer_gain_change_db", "target_distance_change_m"]
    assert overview["sweep_roles"] == {"noise_gain_change_db": "noise", "interferer_gain_change_db": "interferer", "target_distance_change_m": "target"}


def test_v2_advanced_settings_are_validated_as_part_of_the_scene():
    payload = request()
    payload["scene"].update(rir_algorithm="v2", render_settings={"mixing_time_ms": 37, "air_absorption": False})
    spec = validate_request(payload)
    assert spec.render_settings.mixing_time_ms == 37 and not spec.render_settings.air_absorption
    payload["scene"]["render_settings"]["fdn_delay_lines"] = 7
    with pytest.raises(ValueError, match="fdn_delay_lines"):
        validate_request(payload)


def test_a_v1_scene_package_still_validates():
    v1 = world_preset("turn").to_dict()
    v1.pop("reference_rir")
    v1["schema_version"] = "puresound.dynamic_scene.v1"
    v1["fixed_source_id"] = "speaker-a"
    for source in v1["sources"]:
        source["role"] = "noise" if source["role"] == "noise" else "speech"
    scene = WebService().validate_world({"scene": v1})["scene"]
    assert scene["schema_version"].endswith("v2")
    assert [s["role"] for s in scene["sources"]] == ["target", "interferer", "noise"]


@pytest.mark.parametrize("enabled", [False, True])
def test_scattering_migration_reaches_import_history_and_sweep_retry(enabled):
    from puresound.web.world import current_result

    original = replace(world_preset("turn"), rir_algorithm="v2").to_dict()
    original["render_settings"].update(
        surface_scattering=enabled, scattering_branches=4
    )
    payload = {"scene": original}
    validated = WebService().validate_world(payload)
    sweep = current_result(
        "world_sweep",
        {
            **payload,
            "request": payload,
            "cells": [{"result": payload}],
        },
    )
    for view in (validated, sweep, sweep["request"], sweep["cells"][0]["result"]):
        assert view.get("scattering_removed", False) is enabled
        assert "surface_scattering" not in view["scene"]["render_settings"]
        assert "scattering_branches" not in view["scene"]["render_settings"]
    assert original["render_settings"]["surface_scattering"] is enabled


def _v1_report():
    scene = world_preset("turn").to_dict()
    scene.pop("reference_rir")
    scene["schema_version"] = "puresound.dynamic_scene.v1"
    scene["fixed_source_id"] = "speaker-a"
    for source in scene["sources"]:
        source["role"] = "noise" if source["role"] == "noise" else "speech"
    scores = {"windows": [], "input": None, "output": None, "purpose": ""}
    return {
        "scene": scene,
        "metrics": {"fixed": scores, "near": scores},
        "output_urls": {"input": "/a", "target-fixed": "/b", "target-near": "/c", "source-noise": "/d"},
    }


def test_history_reopens_v1_renders_and_sweeps_under_todays_names():
    service = WebService()
    render = service.jobs.create("acoustic-world", kind="world_render")
    service.jobs.start(render.job_id, phase="preparing", progress=0)
    service.jobs.succeed(render.job_id, _v1_report())
    report = service.job(render.job_id)["result"]
    assert [s["role"] for s in report["scene"]["sources"]] == ["target", "interferer", "noise"]
    assert set(report["metrics"]) == {"target", "near"}
    assert set(report["output_urls"]) == {"input", "reference-target", "reference-near", "source-noise"}
    assert report["output_urls"]["reference-target"] == "/b"

    sweep = service.jobs.create("acoustic-world", kind="world_sweep")
    service.jobs.start(sweep.job_id, phase="sweep", progress=0)
    service.jobs.succeed(sweep.job_id, {"axes": [], "cells": [{"index": 0, "result": _v1_report()}, {"index": 1, "error": "x"}]})
    cells = service.job(sweep.job_id)["result"]["cells"]
    assert set(cells[0]["result"]["metrics"]) == {"target", "near"}
    assert cells[1] == {"index": 1, "error": "x"}
    listed = {job["job_id"]: job for job in service.list_jobs()}
    assert set(listed[render.job_id]["result"]["metrics"]) == {"target", "near"}
    assert set(listed[sweep.job_id]["result"]["cells"][0]["result"]["metrics"]) == {"target", "near"}


def test_target_distance_change_never_carries_a_talker_past_the_microphone():
    scene = world_preset("turn").to_dict()
    cells = sweep_scenes({
        "scene": scene,
        "axes": [
            {"parameter": "target_distance_change_m", "values": [-0.5, -1.5]},
            {"parameter": "noise_gain_change_db", "values": [0]},
        ],
    })
    assert "scene" in cells[0]
    assert "past the microphone" in cells[1]["error"]


def test_a_render_records_the_audio_behind_each_asset():
    service = WebService()
    payload = {**request(), "assets": {"speaker-a": {"sample": "speaker-a-2"}}}
    job = wait(service, service.submit_world(payload))
    assert job["status"] == "succeeded", job["error"]
    assert job["result"]["assets"] == {
        "speaker-a": {"sample": "speaker-a-2"},
        "speaker-b": {"sample": "speaker-b"},
        "fan": {"sample": "fan"},
    }


@pytest.mark.parametrize(
    "path, value",
    [(("room",), []), (("room", "materials"), 3), (("room", "environment"), "x")],
)
@pytest.mark.parametrize("route", ["validate_world", "world_materials"])
def test_a_scene_of_the_wrong_shape_is_the_requests_error(path, value, route):
    payload = request()
    holder = payload["scene"]
    for key in path[:-1]:
        holder = holder[key]
    holder[path[-1]] = value
    with pytest.raises(WebServiceError, match="malformed scene"):
        getattr(WebService(), route)(payload)


@pytest.mark.parametrize("algorithm", ["legacy", "v2"])
def test_gain_sweep_cache_matches_uncached_audio_and_scores(monkeypatch, algorithm):
    from puresound.audio.rir.render import dynamic
    from puresound.web.world import render_report

    spec = replace(
        world_preset("turn", duration_s=0.4),
        max_order=0,
        late_reverb=False,
        rir_algorithm=algorithm,
    )
    rng = np.random.default_rng(19)
    # Force shared peak normalization so reuse must preserve its per-cell gain.
    assets = {s.asset_id: rng.normal(0, 100, 6400).astype(np.float32) for s in spec.sources}
    cells = sweep_scenes({
        "scene": spec.to_dict(),
        "axes": [
            {"parameter": "noise_gain_change_db", "values": [-12, 6]},
            {"parameter": "interferer_gain_change_db", "values": [-6, 12]},
        ],
    })
    cache = dynamic.DynamicRenderCache()
    original = dynamic._render_source
    calls = []

    def render_source(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(dynamic, "_render_source", render_source)

    def assert_scores_equal(actual, expected):
        if isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for key in expected:
                assert_scores_equal(actual[key], expected[key])
        elif isinstance(expected, list):
            assert len(actual) == len(expected)
            for a, b in zip(actual, expected):
                assert_scores_equal(a, b)
        elif isinstance(expected, (int, float)):
            assert actual == pytest.approx(expected, abs=1e-4, rel=1e-4)
        else:
            assert actual == expected

    def report(scene, cache=None):
        return render_report(scene, assets, lambda x, sr: x * 0.5, None, lambda v, p: None, cache=cache)

    cached = [report(cell["scene"], cache) for cell in cells]
    assert len(calls) == len(spec.sources)
    for cell, (saved, saved_audio, _) in zip(cells, cached):
        full, full_audio, _ = report(cell["scene"])
        assert saved["metadata"]["input_gain"] < 1
        assert saved_audio.keys() == full_audio.keys()
        for track in full_audio:
            np.testing.assert_allclose(saved_audio[track], full_audio[track], atol=1e-6, rtol=1e-5)
        assert_scores_equal(saved["metrics"], full["metrics"])
        assert_scores_equal(saved["levels"], full["levels"])
    cache.clear()


def test_sweep_cache_is_scoped_to_one_job_and_cleared_after_cell_failure(monkeypatch):
    from puresound.audio.rir.render.dynamic import DynamicRenderCache

    service = WebService()
    seen, cleared = [], []
    original_clear = DynamicRenderCache.clear

    def clear(cache):
        cleared.append(cache)
        original_clear(cache)

    def render(payload, spec, assets, progress, cache=None):
        seen.append(cache)
        if len(seen) == 1:
            raise ValueError("failed cell")
        return {"metrics": {}}

    monkeypatch.setattr(DynamicRenderCache, "clear", clear)
    monkeypatch.setattr(service, "_world_result", render)
    payload = {
        **request(),
        "kind": "world_sweep",
        "axes": [
            {"parameter": "noise_gain_change_db", "values": [-12, 0]},
            {"parameter": "interferer_gain_change_db", "values": [0]},
        ],
    }
    for expected in (["failed", "succeeded"], ["succeeded", "succeeded"]):
        job = service.jobs.create("acoustic-world", kind="world_sweep")
        service._run_world_job(job.job_id, payload)
        state = service.jobs.snapshot(job.job_id)
        assert state["status"] == "succeeded"
        assert [cell["status"] for cell in state["result"]["cells"]] == expected
    assert seen[0] is seen[1] and seen[2] is seen[3]
    assert seen[0] is not None and seen[0] is not seen[2]
    assert cleared == [seen[0], seen[2]]


def test_monitor_keeps_model_metrics_and_stereo_wav(tmp_path):
    service = WebService(history_dir=tmp_path)
    payload = request()
    payload["scene"]["rir_algorithm"] = "v2"
    baseline = wait(service, service.submit_world(payload))["result"]
    job = wait(service, service.submit_world({**payload, "monitor": True}))
    assert job["status"] == "succeeded", job["error"]
    report = job["result"]
    assert report["metrics"] == baseline["metrics"]
    assert report["monitor"]["binaural"]["decoder"]["decoder_kind"] == "analytic_demonstration_not_hrtf"

    def wav(result, name):
        data = service.run_output(result["run_id"], name).data
        return sf.read(io.BytesIO(data), dtype="float32")[0]

    np.testing.assert_array_equal(wav(baseline, "input"), wav(report, "input"))
    ears = wav(report, "headphones")
    assert ears.shape == (len(wav(report, "input")), 2)
    np.testing.assert_allclose(ears.sum(axis=1), wav(report, "foa-w"), atol=1e-6)
    np.testing.assert_allclose(ears[:, 0] - ears[:, 1], wav(report, "foa-y"), atol=1e-6)
    with zipfile.ZipFile(io.BytesIO(service.run_output(report["run_id"], "scene-package").data)) as archive:
        saved = sf.read(io.BytesIO(archive.read("headphones.wav")), dtype="float32")[0]
        np.testing.assert_array_equal(saved, ears)
    with pytest.raises(ValueError, match="monitor"):
        validate_request({**request(), "monitor": True})
