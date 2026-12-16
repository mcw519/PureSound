import json
from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.render.multiband_fdn import design_multiband_fdn
from puresound.audio.rir.render.binaural import analytic_first_order_binaural_decoder
from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.scene.sampling import sample_material_first_rir_scene
from puresound.audio.rir.render.spatial import render_room_scene_spatial_rir
from puresound.audio.rir.render.spatial_late_field import (
    couple_receiver_array_early_late,
    fibonacci_sphere_directions,
    render_spatial_fdn_late_field,
)


def _render(seed=51, **kwargs):
    sample_rate = 8000
    sample_count = 2400
    design = design_multiband_fdn(
        sample_rate,
        {500.0: 0.35, 1000.0: 0.30, 2000.0: 0.25},
        delay_line_count=8,
        seed=50,
    )
    excitation = np.zeros(sample_count)
    excitation[12] = 1.0
    positions = [[-0.085, 0.0, 0.0], [0.085, 0.0, 0.0]]
    return render_spatial_fdn_late_field(
        design,
        excitation,
        positions,
        plane_wave_count=24,
        seed=seed,
        **kwargs,
    )


def test_spatial_fdn_render_is_synchronized_deterministic_and_json_safe():
    directions = fibonacci_sphere_directions(64, seed=48)
    assert np.array_equal(directions, fibonacci_sphere_directions(64, seed=48))
    assert not np.array_equal(directions, fibonacci_sphere_directions(64, seed=49))
    assert np.linalg.norm(directions, axis=1) == pytest.approx(np.ones(64), abs=1e-14)
    assert np.linalg.norm(np.mean(directions, axis=0)) < 0.01

    first = _render()
    repeated = _render()

    assert first.receiver_rirs.shape == (2, 2400)
    assert first.ambisonic_acn_sn3d.shape == (4, 2400)
    assert np.array_equal(first.receiver_rirs, repeated.receiver_rirs)
    assert np.array_equal(first.ambisonic_acn_sn3d, repeated.ambisonic_acn_sn3d)
    assert not np.array_equal(first.receiver_rirs[0], first.receiver_rirs[1])
    assert np.all(np.isfinite(first.receiver_rirs))
    assert first.metadata["ambisonic"]["channel_labels"] == ["W", "Y", "Z", "X"]
    json.dumps(first.metadata, allow_nan=False)

    # Receiver directivity is a projection of the same shared field.
    directional = _render(
        receiver_directivity_ids=["cardioid", "figure_eight"],
        receiver_orientations_ypr_deg=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    )
    assert not np.array_equal(first.receiver_rirs, directional.receiver_rirs)
    assert directional.metadata["receiver_directivity_ids"] == [
        "cardioid",
        "figure_eight",
    ]


def test_array_coupling_preserves_early_samples_and_post_start_energy():
    sample_rate = 8000
    coherent = np.zeros((2, 1600))
    coherent[0, 20] = 1.0
    coherent[1, 21] = 0.9
    coherent[:, 120] = [0.3, 0.25]
    rng = np.random.default_rng(53)
    late = rng.standard_normal((2, 1600)) * np.exp(-np.arange(1600) / 400.0)

    result = couple_receiver_array_early_late(
        coherent,
        late,
        sample_rate,
        [20, 21],
    )

    target_energy = 0.0
    output_energy = 0.0
    gains = set()
    for receiver_index, channel in enumerate(result.metadata["channels"]):
        start = channel["transition_start_sample"]
        target_energy += float(np.dot(coherent[receiver_index, start:], coherent[receiver_index, start:]))
        output_energy += float(np.dot(result.rir[receiver_index, start:], result.rir[receiver_index, start:]))
        gains.add(channel["shared_diffuse_gain"])
        assert np.array_equal(
            result.rir[receiver_index, : start + 1],
            coherent[receiver_index, : start + 1],
        )
    assert output_energy == pytest.approx(target_energy, rel=1e-12, abs=1e-15)
    assert len(gains) == 1
    assert result.metadata["energy_policy"].startswith("one_shared_array_gain")


def test_high_level_scene_renderer_returns_complete_array_foa_and_brir():
    config = HybridRIRConfig(
        sample_rate=8000,
        duration=0.35,
        room_dim_range=((5.0, 5.0), (4.0, 4.0), (2.8, 2.8)),
        num_obstacles_range=(0, 0),
    )
    scene = sample_material_first_rir_scene(config, seed=54, room_type="office")
    original = scene.receivers[0]
    first = replace(
        original,
        pose=replace(
            original.pose,
            position_m=(np.asarray(original.pose.position_m) + [-0.04, 0.0, 0.0]).tolist(),
        ),
        array_id="binaural",
        channel_index=0,
    )
    second = replace(
        original,
        transducer_id="receiver-right",
        pose=replace(
            original.pose,
            position_m=(np.asarray(original.pose.position_m) + [0.04, 0.0, 0.0]).tolist(),
        ),
        array_id="binaural",
        channel_index=1,
    )
    array_scene = replace(scene, receivers=[first, second])

    rendered = render_room_scene_spatial_rir(
        array_scene,
        sample_rate=8000,
        duration_s=0.35,
        max_order=1,
        delay_line_count=8,
        plane_wave_count=16,
        seed=55,
        decoder=analytic_first_order_binaural_decoder(8000),
    )

    assert rendered.receiver_rirs.shape == (2, 2800)
    assert rendered.ambisonic_acn_sn3d.shape == (4, 2800)
    assert rendered.binaural is not None
    assert rendered.binaural.brir.shape == (2, 2800)
    assert rendered.metadata["production_default_changed"] is False
    assert rendered.metadata["finite_output"] is True
    json.dumps(rendered.metadata, allow_nan=False)


def test_spatial_low_octaves_and_legacy_cutoff():
    scene = sample_material_first_rir_scene(
        HybridRIRConfig(sample_rate=8000, num_obstacles_range=(0, 0)),
        seed=54,
        room_type="office",
    )
    options = dict(
        sample_rate=8000, duration_s=0.6, max_order=3, delay_line_count=8,
        plane_wave_count=16, seed=55,
    )
    full = render_room_scene_spatial_rir(scene, **options)
    legacy = render_room_scene_spatial_rir(scene, minimum_fdn_center_hz=500, **options)
    targets = full.metadata["target_rt60_s_by_hz"]
    assert set(targets) == {"125", "250", "500", "1000", "2000"}
    assert legacy.metadata["target_rt60_s_by_hz"] == {
        k: v for k, v in targets.items() if float(k) >= 500
    }
    np.testing.assert_array_equal(full.coherent_receiver_rirs, legacy.coherent_receiver_rirs)
    # Compare the diffuse tail only, after the early transition.
    def power(render, center):
        tail = render.spatial_late_field.receiver_rirs[0, 800:]
        spectrum = np.fft.rfft(tail * np.hanning(tail.size))
        freq = np.fft.rfftfreq(tail.size, 1 / 8000)
        band = (freq >= center / np.sqrt(2)) & (freq < center * np.sqrt(2))
        return np.sum(abs(spectrum[band]) ** 2)

    for center in (125, 250):
        assert power(full, center) > power(legacy, center)


def test_transition_energy_recovers_truncated_exponential_and_preserves_array():
    fs = 8000
    rt = 0.45
    n = np.arange(4000)
    full = 10.0 ** (-3.0 * n / (fs * rt))
    paths = np.stack((full, -0.4 * full))
    paths[:, 300:] = 0.0  # Order limit just beyond the transition.
    late = np.random.default_rng(53).standard_normal(paths.shape) * full
    result = couple_receiver_array_early_late(
        paths, late, fs, [0, 0], target_rt60_s_by_hz={125.0: rt, 500.0: rt}
    )
    channels = result.metadata["channels"]
    start = channels[0]["transition_start_sample"]
    expected = np.sum(full[start:] ** 2) * 1.16
    assert np.sum(result.rir[:, start:] ** 2) == pytest.approx(expected, rel=1e-12)
    np.testing.assert_array_equal(result.rir[:, :start + 1], paths[:, :start + 1])
    assert channels[0]["shared_diffuse_gain"] == channels[1]["shared_diffuse_gain"]
    assert channels[0]["path_tail_extrapolation"]["policy"] == "cosine_weighted_transition_rt60.v1"


@pytest.mark.parametrize("width,reason", [
    (0.001, "less_than_one_lowest_band_cycle"),
    (0.016, "silent_transition"),
])
def test_transition_without_evidence_uses_terminal_estimator(width, reason):
    paths = np.zeros((1, 1000))
    paths[0, [0, 500]] = [1, 0.2]
    late = np.ones_like(paths)
    options = dict(transition_duration_s=width, target_rt60_s_by_hz={125.0: 0.4})
    result = couple_receiver_array_early_late(paths, late, 8000, [0], **options)
    previous = couple_receiver_array_early_late(
        paths, late, 8000, [0], tail_energy_policy="terminal", **options
    )
    np.testing.assert_array_equal(result.rir, previous.rir)
    assert (
        result.metadata["channels"][0]["path_tail_extrapolation"]["fallback"] == reason
    )


def test_corridor_order_covers_mixing_horizon_and_respects_cap():
    from puresound.audio.rir.path_events.geometry import shoebox_order_within_radius
    from puresound.audio.rir.render.spatial import _spatial_order

    dims = np.array([16.0, 2.5, 3.0])
    src = np.array([1.0, 1.0, 1.5])
    sensors = np.array([[2.0, 1.0, 1.5], [14.0, 1.5, 1.4]])
    margin = 343 * 0.024
    expected = max(
        shoebox_order_within_radius(dims, src, mic, np.linalg.norm(mic - src) + margin)
        for mic in sensors
    )
    assert 4 < expected <= 10
    assert _spatial_order(dims, src, sensors, margin) == (expected, False)
    assert _spatial_order(
        dims[[1, 0, 2]], src[[1, 0, 2]], sensors[::-1, [1, 0, 2]], margin
    ) == (expected, False)
    assert _spatial_order(dims, src, sensors, 100.0) == (10, True)
    assert _spatial_order(np.array([16.0, 12.0, 3.0]), src, sensors, margin) == (
        4,
        False,
    )


def test_corridor_auto_and_explicit_order():
    cfg = HybridRIRConfig(
        sample_rate=8000,
        room_dim_range=((12.0, 12.0), (3.0, 3.0), (3.0, 3.0)),
        num_obstacles_range=(0, 0),
    )
    room = sample_material_first_rir_scene(cfg, seed=54, room_type="office")

    def placed(port, x):
        return replace(port, pose=replace(port.pose, position_m=[x, 1.3, 1.4]))

    room = replace(
        room,
        sources=[placed(room.sources[0], 1.0)],
        receivers=[placed(room.receivers[0], 10.0)],
    )
    opts = dict(
        sample_rate=8000, duration_s=0.25, plane_wave_count=16, delay_line_count=8
    )
    auto = render_room_scene_spatial_rir(room, **opts)
    fixed = render_room_scene_spatial_rir(room, max_order=3, **opts)
    assert auto.metadata["max_path_event_order"] > 4
    assert fixed.metadata["max_path_event_order"] == 3
    assert auto.metadata["direct_samples"] == fixed.metadata["direct_samples"]
    assert (
        auto.metadata["receiver_path_event_counts"][0]
        > fixed.metadata["receiver_path_event_counts"][0]
    )
    assert auto.metadata["finite_output"]
