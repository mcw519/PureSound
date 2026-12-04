import json
from dataclasses import replace

import numpy as np
import pytest

from egs.rir_generation import generate_hybrid_rir
from egs.rir_generation import generate_m6_bank
from puresound.audio.rir.contracts import RIR_V2_RENDER_REVISION
from puresound.audio.rir.path_events import receiver_support_reflector
from puresound.audio.rir.render.high_frequency import (
    PathEventFDNHighFrequencyBackend,
    PyroomacousticsHighFrequencyBackend,
)
from puresound.audio.rir.scene.geometry import distance_point_to_polygon
from puresound.audio.rir.scene.sampling import HybridRIRScene, upgrade_hybrid_scene_to_v2


def _scene(mic_pos, source_pos):
    return HybridRIRScene(
        room_dim=[4.0, 5.0, 2.8],
        rt60=0.4,
        mic_pos=mic_pos,
        source_pos=[source_pos],
        source_labels=["near_0"],
    )


def test_resume_keeps_legacy_and_older_v2_banks_separate(tmp_path):
    task = {"room_id": "room", "sample_id": "rir"}
    wav_path = tmp_path / "room" / "rir.wav"
    wav_path.parent.mkdir()
    wav_path.write_bytes(b"previous response")
    sidecar = wav_path.with_suffix(".json")
    sidecar.write_text('{"config": {}}', encoding="utf-8")

    task_is_complete = generate_hybrid_rir._task_is_complete
    assert task_is_complete(tmp_path, task, resume_algorithm="legacy")
    with pytest.raises(ValueError, match="Choose a new --output-dir"):
        task_is_complete(tmp_path, task, resume_algorithm="v2")

    config = {"rir_algorithm": "v2", "rir_v2_render_revision": RIR_V2_RENDER_REVISION - 1}
    sidecar.write_text(json.dumps({"config": config}), encoding="utf-8")
    with pytest.raises(ValueError, match="Choose a new --output-dir"):
        task_is_complete(tmp_path, task, resume_algorithm="v2")
    with pytest.raises(ValueError, match="Choose a new --output-dir"):
        task_is_complete(tmp_path, task, resume_algorithm="legacy")

    config["rir_v2_render_revision"] = RIR_V2_RENDER_REVISION
    sidecar.write_text(json.dumps({"config": config}), encoding="utf-8")
    assert task_is_complete(tmp_path, task, resume_algorithm="v2")
    assert wav_path.read_bytes() == b"previous response"


def test_cli_defaults_and_backend_selection(tmp_path):
    """Bank emission is opt-in, and each entry point pins its own backend.

    ``generate_hybrid_rir`` stays on pyroomacoustics; the bank wrapper defaults
    to the path-event/FDN high band and material modal damping, whose decay
    shape is closer to measured rooms, and always passes ``--high-backend``
    explicitly.
    """
    args = generate_hybrid_rir._parse_args(["--output-dir", str(tmp_path)])
    assert args.emit_m6_manifest is False
    assert args.high_backend == "pyroomacoustics"
    # The measured talker pattern is the v2 default; legacy keeps the cardioid
    # and a scene plan that does not mention the choice.
    assert args.source_directivity == "speech_cardioid"
    assert "source_directivity" not in generate_hybrid_rir._m6_scene_plan_config(
        generate_hybrid_rir.HybridRIRConfig(), args
    )
    # Likewise for close talkers facing the microphone.
    assert args.source_facing is None
    assert "source_facing" not in generate_hybrid_rir._m6_scene_plan_config(
        generate_hybrid_rir.HybridRIRConfig(), args
    )
    v2 = ["--output-dir", str(tmp_path), "--rir-algorithm", "v2"]
    assert generate_hybrid_rir._parse_args(v2).source_facing == [0.35, 90.0]
    assert generate_hybrid_rir._parse_args(v2).source_directivity == "speech_cardioid"
    assert generate_hybrid_rir._parse_args(
        [*v2, "--high-backend", "path-events-m4"]
    ).source_directivity == "speech_human"

    wrapper = generate_m6_bank._build_parser().parse_args(
        ["--output-dir", str(tmp_path)]
    )
    assert wrapper.backend == "path-events-m4"
    assert wrapper.low_backend == "pytard-material"

    coupled = generate_hybrid_rir._make_high_backend(
        {
            "high_backend": "path-events-m4",
            "pra_max_order": 4,
            "pra_n_rays": 100,
            "fdn_mixing_time_ms": 24.0,
            "fdn_transition_ms": 16.0,
            "fdn_delay_lines": 16,
            "fdn_seed": 33,
        }
    )
    default = generate_hybrid_rir._make_high_backend(
        {"high_backend": "pyroomacoustics", "pra_max_order": 4, "pra_n_rays": 100}
    )
    assert isinstance(coupled, PathEventFDNHighFrequencyBackend)
    assert coupled.mixing_time_s == 0.024
    assert coupled.transition_duration_s == 0.016
    assert isinstance(default, PyroomacousticsHighFrequencyBackend)


def test_the_generator_plans_scenes_with_the_configured_microphone_placement(tmp_path):
    """The generator samples its own scenes, so the placement has to act there."""
    base = [
        "--output-dir", str(tmp_path), "--rir-algorithm", "v2",
        "--high-backend", "path-events-m4", "--n-rooms", "30", "--rir-per-room", "4",
    ]

    def plan(*extra):
        args = generate_hybrid_rir._parse_args([*base, *extra])
        config = generate_hybrid_rir.HybridRIRConfig(
            rir_algorithm=args.rir_algorithm,
            mic_placement_weights=tuple(
                (kind, float(weight))
                for kind, _, weight in (item.partition("=") for item in args.mic_placement)
            ),
            mic_surface_offset_range=tuple(args.mic_surface_offset),
        )
        return config, [task["scene"] for task in generate_hybrid_rir._iter_tasks(config, args)]

    def on_table(scene, low, high):
        table, mic = scene.obstacles[0], np.asarray(scene.mic_pos)
        return (
            table.material == "table"
            and table.contains_xy(mic)
            and low - 1e-9 <= mic[2] - table.z_max <= high + 1e-9
        )

    config, scenes = plan("--mic-placement", "table=1")
    low, high = config.mic_surface_offset_range
    for scene in scenes:
        assert on_table(scene, low, high)
        table, mic = scene.obstacles[0], np.asarray(scene.mic_pos)
        for label, source in zip(scene.source_labels, np.asarray(scene.source_pos)):
            if label.startswith("near"):
                distance = np.linalg.norm(source - mic)
                assert config.near_distance_range[0] <= distance <= config.near_distance_range[1]
            # A talker leans over the edge of the table but does not stand in it.
            if table.contains_xy(source):
                assert source[2] > table.z_max
                assert (
                    distance_point_to_polygon(source[:2], np.asarray(table.footprint))
                    <= generate_hybrid_rir._TABLE_LEAN_M + 1e-9
                )
    assert receiver_support_reflector(upgrade_hybrid_scene_to_v2(scenes[0], seed=0)) is not None

    _, scenes = plan("--mic-placement", "wall=1")
    for scene in scenes:
        mic, room = np.asarray(scene.mic_pos), np.asarray(scene.room_dim)
        assert low - 1e-9 <= min(mic[0], mic[1], *(room[:2] - mic[:2])) <= high + 1e-9
        assert not generate_hybrid_rir._point_hits_obstacle(
            mic, scene.obstacles, config.obstacle_clearance
        )

    _, scenes = plan("--mic-placement", "table=0.5", "free=0.35", "wall=0.15")
    assert 0.35 <= np.mean([on_table(scene, low, high) for scene in scenes]) <= 0.65

    # Without a placement the plan draws nothing for one.
    assert plan()[1] == plan("--mic-surface-offset", "0.02", "0.05")[1]
    # Near talkers out of reach of a ceiling microphone stop the plan.
    with pytest.raises(ValueError, match="no source within 0.95 m"):
        plan("--mic-placement", "ceiling=1")
    # Only v2 with a path-events high band renders the reflection off the table.
    with pytest.raises(SystemExit):
        generate_hybrid_rir._parse_args([*base[:2], "--mic-placement", "table=1"])


def test_bank_wrapper_forwards_valid_distance_shells_and_rejects_impossible_ones(tmp_path):
    """The wrapper can build a boundary-coverage bank.

    The generator's default shells leave a gap between the near and far ranges,
    which is where the near/far decision boundary lies; filling it needs the
    shells reachable from the bank entry point.
    """
    args = generate_m6_bank._build_parser().parse_args(
        ["--output-dir", str(tmp_path), "--far-dist", "1.20", "2.10"]
    )

    assert args.near_dist is None
    assert args.far_dist == [1.20, 2.10]
    # Unset shells are omitted rather than echoed, so a manifest without the
    # flags means the generator's own defaults were used.
    assert generate_m6_bank._distance_flags(args.near_dist, args.far_dist) == [
        "--far-dist",
        "1.2",
        "2.1",
    ]
    assert generate_m6_bank._distance_flags(None, None) == []
    for bad in ([2.0, 1.0], [0.0, 1.0], [-1.0, 1.0], [1.5, 1.5]):
        with pytest.raises(SystemExit, match="needs 0 < MIN < MAX"):
            generate_m6_bank._distance_flags(None, bad)


def test_task_seed_and_acoustic_space_identity_are_stable():
    first = generate_hybrid_rir._m6_task_seed(1337, "room_000001_000002")
    assert first == generate_hybrid_rir._m6_task_seed(1337, "room_000001_000002")
    assert first != generate_hybrid_rir._m6_task_seed(1338, "room_000001_000002")

    # The acoustic space is the room, not where the source and receiver stand.
    assert generate_hybrid_rir._m6_acoustic_space_id(
        _scene([1.0, 1.0, 1.0], [1.5, 1.0, 1.4])
    ) == generate_hybrid_rir._m6_acoustic_space_id(
        _scene([2.0, 2.0, 1.0], [3.0, 2.0, 1.4])
    )


def test_task_contract_binds_code_revision(tmp_path):
    args = generate_hybrid_rir._parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--emit-m6-manifest",
            "--m6-code-revision",
            "revision-a",
        ]
    )
    tasks = [
        {
            "sample_id": "room_000000_000000",
            "room_id": "room_000000",
            "scene": _scene([1.0, 1.0, 1.0], [1.5, 1.0, 1.4]),
        }
    ]

    generate_hybrid_rir._attach_m6_task_contract(
        tasks,
        generate_hybrid_rir.HybridRIRConfig(num_near_sources=1, num_far_sources=0),
        args,
    )

    assert tasks[0]["m6"]["code_revision"] == "revision-a"
    assert "runtime_versions" in generate_hybrid_rir._m6_renderer_config(args)


def test_v2_m6_plans_per_scene_length_and_legacy_keeps_fixed_length(tmp_path):
    args = generate_hybrid_rir._parse_args(["--output-dir", str(tmp_path)])
    short = _scene([1.0, 1.0, 1.0], [2.0, 1.0, 1.0])
    long = replace(short, rt60=4.8)
    tasks = [
        {"sample_id": f"sample_{i}", "room_id": f"room_{i}", "scene": scene}
        for i, scene in enumerate((short, long))
    ]
    config = generate_hybrid_rir.HybridRIRConfig(
        sample_rate=16000, duration=1.6, num_near_sources=1, num_far_sources=0,
    )
    generate_hybrid_rir._attach_m6_task_contract(tasks, config, args)
    assert [task["m6"]["frame_count"] for task in tasks] == [25600, 25600]
    assert all("m6_duration_plan" not in task for task in tasks)

    args.rir_algorithm = "v2"
    generate_hybrid_rir._attach_m6_task_contract(
        tasks, replace(config, rir_algorithm="v2"), args
    )
    first, second = tasks
    assert first["m6"]["frame_count"] == config.num_samples
    plan = second["m6_duration_plan"]
    assert plan["longest_predicted_rt60_s"] == 4.8
    frames = second["m6"]["frame_count"]
    budget_s = plan["latest_direct_s"] + 4.8 * 50 / 60 + config.tail_fade_ms * 1e-3
    assert budget_s <= frames / config.sample_rate < budget_s + 1 / config.sample_rate


def test_v2_m6_decay_budget_follows_the_modal_loss_scale():
    geometry = HybridRIRScene(
        room_dim=[5, 4, 3], rt60=0.4, mic_pos=[3.6, 2.7, 1.5],
        source_pos=[[1.3, 1.1, 1.4]], source_labels=["near_0"],
    )
    scene = upgrade_hybrid_scene_to_v2(geometry, seed=11, room_type="office")
    config = generate_hybrid_rir.HybridRIRConfig(
        sample_rate=16000, duration=0.1, num_near_sources=1, num_far_sources=0,
        rir_algorithm="v2",
    )
    plan_duration = generate_hybrid_rir._m6_decay_duration_plan
    broadband = plan_duration(scene, config)
    # Every v2 mode decays at the Sabine rate, so the modes add nothing to the
    # budget until the loss scale slows them down.
    assert plan_duration(scene, config, modal_loss_scale=1.0) == broadband
    halved = plan_duration(scene, config, modal_loss_scale=0.5)
    assert halved["longest_predicted_rt60_s"] > broadband["longest_predicted_rt60_s"]
    assert halved["frame_count"] > broadband["frame_count"]
