from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.path_events import generate_scene_shoebox_path_events
from puresound.audio.rir.path_events.fractional_delay import WINDOWED_SINC_HALF_WIDTH
from puresound.audio.rir.render import hybrid
from puresound.audio.rir.render.high_frequency import (
    PathEventFDNHighFrequencyBackend,
    PathEventHighFrequencyBackend,
)
from puresound.audio.rir.render.low_frequency import GpuARDPytARDBackend
from puresound.audio.rir.scene.sampling import (
    HybridRIRScene,
    upgrade_hybrid_scene_to_v2,
)
from puresound.audio.rir.scene.schema import SceneObject


@pytest.fixture
def directional_room():
    geometry = HybridRIRScene(
        room_dim=[7.0, 6.0, 5.5],
        rt60=0.55,
        mic_pos=[4.6, 3.1, 2.4],
        source_pos=[[2.1, 3.1, 2.4]],
        source_labels=["near_0"],
    )
    scene = upgrade_hybrid_scene_to_v2(
        geometry, seed=6172, room_type="office", scene_id="directional-screen"
    )
    source = replace(
        scene.sources[0], directivity_id="speech_human", power_db_spl_at_1m=94
    )
    receiver = replace(scene.receivers[0], calibration_gain_db=0.0)
    scene = replace(scene, sources=[source], receivers=[receiver])
    screen = SceneObject(
        object_id="screen",
        family="screen",
        material_id=next(iter(scene.materials)),
        footprint=[[3.31, 1.85], [3.39, 1.85], [3.39, 4.35], [3.31, 4.35]],
        z_min=1.15,
        z_max=3.3,
        absorption=0.65,
        scattering=0.15,
        transmission=0.16,
    )
    return scene, screen


class _ModalProbe(GpuARDPytARDBackend):
    def simulate(self, scene, config):
        self.last_modal_metadata = {"direct_path_source_convention_matched": True}
        n = np.arange(config.num_samples)
        return (0.04 * np.sin(2 * np.pi * 721.0 * n / config.sample_rate))[None, :]


@pytest.mark.parametrize(
    "backend_type",
    [
        PathEventHighFrequencyBackend,
        PathEventFDNHighFrequencyBackend,
    ],
)
def test_same_room_rotation_and_screen_share_the_coherent_early_field(
    directional_room, monkeypatch, backend_type
):
    room, screen = directional_room
    config = HybridRIRConfig(
        sample_rate=16000,
        duration=0.24,
        num_near_sources=1,
        num_far_sources=0,
        output_mode="calibrated",
        rir_algorithm="v2",
    )
    low_backend = _ModalProbe()
    high_backend = backend_type(max_order=2, air_absorption=False)
    original = hybrid.hybrid_crossover_with_metadata
    captured = {}

    def capture(low, high, config, **kwargs):
        captured["low"] = low[0].copy()
        captured["high"] = high[0].copy()
        return original(low, high, config, **kwargs)

    monkeypatch.setattr(hybrid, "hybrid_crossover_with_metadata", capture)
    fs = config.sample_rate
    c = room.environment.sound_speed_m_s
    direct = int(np.floor(room.source_distances()[0] * fs / c))
    # The floor image is the shortest wall reflection. Its leg passes beneath
    # the screen, whose lower edge is above the reflection point.
    floor = int(np.floor(np.hypot(2.5, 4.8) * fs / c))
    direct_window = 28  # Exclude the first diffraction kernel's pre-ringing.
    phasor = np.exp(-2j * np.pi * 1000 * np.arange(direct_window) / fs)
    direct_levels = {}

    for rear in (False, True):
        source = room.sources[0]
        source = replace(
            source, pose=replace(source.pose, orientation_ypr_deg=[180.0 * rear, 0, 0])
        )
        for blocked in (False, True):
            scene = replace(room, sources=[source], objects=[screen] if blocked else [])
            output, metadata = hybrid.generate_hybrid_rir(
                config, scene, low_backend, high_backend
            )
            report = metadata["bands"]["low"]["coherent_early"]["channels"][0]
            assert report["fade_start_sample"] > floor + 36
            low, high = captured["low"], captured["high"]
            stop = report["modal_only_start_sample"]
            np.testing.assert_array_equal(
                low[: report["fade_start_sample"]], high[: report["fade_start_sample"]]
            )
            np.testing.assert_array_equal(
                low[stop:], low_backend.simulate(scene, config)[0, stop:]
            )
            assert not output.numpy()[0, :direct].any()
            direct_levels[rear, blocked] = abs(
                phasor @ low[direct : direct + direct_window]
            )

    # Independent pressure ratios from the transmission power and the
    # measured 1 kHz front/back levels used by the scene's speech pattern.
    for rear in (False, True):
        assert direct_levels[rear, True] / direct_levels[rear, False] == pytest.approx(
            np.sqrt(screen.transmission), rel=1e-6
        )
    assert 20 * np.log10(direct_levels[True, False] / direct_levels[False, False]) == (
        pytest.approx(-6.3, abs=0.3)
    )


def test_v2_scalar_interactions_use_their_own_endpoints(directional_room):
    room, screen = directional_room
    talker = replace(
        room.sources[0],
        directivity_id="cardioid",
        pose=replace(room.sources[0].pose, orientation_ypr_deg=[180, 0, 0]),
    )
    mic = replace(
        room.receivers[0],
        directivity_id="cardioid",
        pose=replace(room.receivers[0].pose, orientation_ypr_deg=[180, 0, 0]),
    )
    room = replace(room, sources=[talker], receivers=[mic], objects=[screen])
    legacy = generate_scene_shoebox_path_events(
        room,
        max_order=1,
        include_scene_interactions=True,
    )
    v2 = generate_scene_shoebox_path_events(
        room,
        max_order=1,
        include_scene_interactions=True,
        rir_algorithm="v2",
    )
    previous = {event.event_id: event for event in legacy.events}
    observed = set()
    for event in v2.events:
        if event.path_type != "diffraction":
            continue
        observed.add(event.path_type)
        assert event.source_directivity_gain == pytest.approx(
            0.5 * (1.0 - event.departure_direction_unit[0])
        )
        assert event.receiver_directivity_gain == pytest.approx(
            0.5 * (1.0 + event.arrival_direction_unit[0])
        )
        assert event.delay_s == previous[event.event_id].delay_s
        if event.path_type == "diffraction":
            assert previous[event.event_id].source_directivity_gain == 0.0
            assert event.source_directivity_gain > 0.0
    assert observed == {"diffraction"}


def test_screen_on_floor_reflection_leaves_omnidirectional_direct_path_unchanged(
    directional_room,
):
    room, screen = directional_room
    source = replace(room.sources[0], directivity_id="omnidirectional")
    clear = replace(room, sources=[source])
    # Center the short screen over the floor-bounce point, below the direct ray.
    blocked = replace(clear, objects=[replace(screen, z_min=0.0, z_max=0.75)])
    config = HybridRIRConfig(
        sample_rate=16000,
        duration=0.24,
        num_near_sources=1,
        num_far_sources=0,
        output_mode="calibrated",
        rir_algorithm="v2",
    )
    low = _ModalProbe()
    high = PathEventHighFrequencyBackend(max_order=2, air_absorption=False)
    clear_rir, _ = hybrid.generate_hybrid_rir(config, clear, low, high)
    blocked_rir, _ = hybrid.generate_hybrid_rir(config, blocked, low, high)

    floor = int(
        np.floor(
            np.hypot(2.5, 4.8) * config.sample_rate / room.environment.sound_speed_m_s
        )
    )
    first_reflection_support = floor - WINDOWED_SINC_HALF_WIDTH + 1
    np.testing.assert_array_equal(
        clear_rir.numpy()[0, :first_reflection_support],
        blocked_rir.numpy()[0, :first_reflection_support],
    )
    assert (
        np.linalg.norm(
            clear_rir.numpy()[0, floor : floor + 25]
            - blocked_rir.numpy()[0, floor : floor + 25]
        )
        > 0.01
    )


def test_small_room_shares_actual_modal_early_field_only_with_complete_orders(
    monkeypatch,
):
    geometry = HybridRIRScene(
        room_dim=[2.6, 2.2, 2.4],
        rt60=0.4,
        mic_pos=[1.9, 1.5, 1.3],
        source_pos=[[0.7, 0.8, 1.2]],
        source_labels=["near_0"],
    )
    room = upgrade_hybrid_scene_to_v2(geometry, seed=5, room_type="office")
    room = replace(
        room,
        sources=[replace(room.sources[0], directivity_id="omnidirectional")],
        receivers=[replace(room.receivers[0], directivity_id="omnidirectional")],
        objects=[],
    )
    config = HybridRIRConfig(
        sample_rate=16000, duration=0.25, rir_algorithm="v2",
        output_mode="calibrated", num_near_sources=1, num_far_sources=0,
    )
    observed = {}
    original = hybrid._share_coherent_early_field

    def capture(low, high, scene, config, backend, channel_gains):
        before = low.copy()
        report = original(low, high, scene, config, backend, channel_gains)
        observed[backend.max_order] = (before[0], low[0].copy())
        return report

    monkeypatch.setattr(hybrid, "_share_coherent_early_field", capture)
    low = GpuARDPytARDBackend()
    reports = {}
    for order in (1, 6, 12):
        high = PathEventHighFrequencyBackend(max_order=order)
        output, metadata = hybrid.generate_hybrid_rir(config, room, low, high)
        report = metadata["bands"]["low"]["coherent_early"]["channels"][0]
        assert not output.numpy()[0, :report["direct_sample"]].any()
        reports[order] = report

    assert reports[1]["status"] == "insufficient_reflection_order"
    assert reports[1]["required_order"] == 6
    np.testing.assert_array_equal(*observed[1])
    assert reports[6]["status"] == reports[12]["status"] == "shared"
    onset = reports[6]["direct_sample"]
    early = slice(onset, onset + round(0.012 * config.sample_rate))
    sos = butter(4, [150, 900], btype="bandpass", fs=config.sample_rate, output="sos")
    energies = [
        np.sum(sosfiltfilt(sos, observed[order][1])[early] ** 2)
        for order in (6, 12)
    ]
    assert abs(10 * np.log10(energies[0] / energies[1])) < 0.1


@pytest.mark.parametrize(
    ("receiver_y", "max_order", "fallback"),
    [
        (3.25, 12, None),
        (3.10, 12, "excluded_edge_or_corner_image"),
        (3.25, 2, "insufficient_reflection_order"),
    ],
)
def test_fdn_shares_only_coherent_pressure_when_transition_paths_are_complete(
    directional_room, monkeypatch, receiver_y, max_order, fallback,
):
    room, _ = directional_room
    source = replace(room.sources[0], directivity_id="omnidirectional", power_db_spl_at_1m=100.0)
    receiver = replace(
        room.receivers[0], directivity_id="omnidirectional",
        pose=replace(room.receivers[0].pose, position_m=[4.6, receiver_y, 2.4]),
    )
    room = replace(room, sources=[source], receivers=[receiver], objects=[])
    config = HybridRIRConfig(
        sample_rate=16000, duration=0.16, rir_algorithm="v2", output_mode="calibrated",
        num_near_sources=1, num_far_sources=0,
    )
    low_backend = _ModalProbe()
    high_backend = PathEventFDNHighFrequencyBackend(max_order=max_order)
    original_crossover = hybrid.hybrid_crossover_with_metadata
    captured = {}

    def capture(low, high, *args, **kwargs):
        captured.update(low=low[0].copy(), high=high[0].copy())
        return original_crossover(low, high, *args, **kwargs)

    monkeypatch.setattr(hybrid, "hybrid_crossover_with_metadata", capture)
    output, metadata = hybrid.generate_hybrid_rir(config, room, low_backend, high_backend)
    share = metadata["bands"]["low"]["coherent_early"]["channels"][0]
    transition = high_backend.last_late_field_metadata["channels"][0]
    start = transition["transition_start_sample"]
    assert not output.numpy()[0, : share["direct_sample"]].any()
    assert share.get("transition_fallback") == fallback
    if fallback is not None:
        assert share["modal_only_start_sample"] == start
        return

    assert share["method"] == "shared_fdn_coherent_transition"
    end = transition["transition_end_sample"]
    assert share["fade_start_sample"] == start
    assert share["modal_only_start_sample"] == end
    gain = room.transducer_channel_gains()[0]
    coherent, weight = high_backend.last_coherent_transition[0]
    modal = gain * low_backend.simulate(room, config)[0]
    np.testing.assert_array_equal(captured["low"][:start], captured["high"][:start])
    np.testing.assert_allclose(
        captured["low"][start:end], gain * coherent + (1.0 - weight) * modal[start:end],
        rtol=0.0, atol=2e-16,
    )
    assert np.linalg.norm(captured["high"][start:end] - gain * coherent) > 1e-3
    np.testing.assert_array_equal(captured["low"][end:], modal[end:])
