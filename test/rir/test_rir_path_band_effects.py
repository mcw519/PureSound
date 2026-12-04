"""Band-limited fractional delay, band gains, speech directivity, occlusion."""

from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.path_events import (
    band_filter,
    PathBandGain,
    PathEvent,
    apply_fresnel_kirchhoff_occlusion,
    causal_fractional_delay_kernel,
    directivity_band_gain,
    directivity_pressure_gain,
    fractional_read,
    generate_scene_shoebox_path_events,
    material_absorption_relaxation_models,
    minimum_phase_band_filter,
    receiver_support_reflector,
    render_path_events,
    screen_insertion_gain,
    windowed_sinc_kernel,
)
from puresound.audio.rir.path_events.directivity import SPEECH_DIRECTIVITY_RELATIVE_DB
from puresound.audio.rir.path_events.fractional_delay import (
    WINDOWED_SINC_HALF_WIDTH,
    causal_wideband_kernel,
)
from puresound.audio.rir.physics.impedance.admittance import FirstOrderRelaxationAdmittance
from puresound.audio.rir.render.high_frequency import PathEventHighFrequencyBackend
from puresound.audio.rir.scene.sampling import (
    HybridRIRScene,
    PolygonObstacle,
    upgrade_hybrid_scene_to_v2,
)
from puresound.audio.rir.scene.schema import MaterialSpectrum, Pose, SceneObject
from puresound.audio.rir.scene.world_presets import world_preset

SR = 16000


def test_band_filter_grid_is_read_only_and_each_response_is_a_fresh_copy():
    bands = (125.0, 1000.0)
    _, *grid_arrays = band_filter._design_grid(bands, SR, band_filter.BAND_FILTER_TAPS)
    assert all(not array.flags.writeable for array in grid_arrays)
    gain = PathBandGain(list(bands), [1.0, 0.5], "test")
    fir = minimum_phase_band_filter(gain, SR)
    expected = fir.copy()
    fir[:] = 0.0
    assert minimum_phase_band_filter(gain, SR).tobytes() == expected.tobytes()


def magnitude_db(taps, frequency, offsets=None):
    offsets = np.arange(len(taps)) if offsets is None else offsets
    w = 2 * np.pi * frequency / SR
    return 20 * np.log10(abs(np.sum(taps * np.exp(-1j * w * offsets))))


@pytest.mark.parametrize("delay", [0.0, 7.25, 20.5, 100.875])
def test_windowed_sinc_kernel_and_read_agree(delay):
    signal = np.random.default_rng(0).standard_normal(2000)
    start, kernel = windowed_sinc_kernel(delay)
    assert start == int(np.floor(delay)) - 15 and kernel.size == 32
    convolved = np.convolve(signal, kernel)
    expected = np.zeros(2100)
    lo = max(start, 0)
    expected[lo : start + convolved.size] = convolved[lo - start :][: 2100 - lo]
    read = fractional_read(signal, np.arange(2100) - delay)
    np.testing.assert_allclose(read, expected, atol=1e-5)


def test_windowed_sinc_is_flat_for_every_fraction():
    for fraction in np.linspace(0, 1, 41)[:-1]:
        start, kernel = windowed_sinc_kernel(50 + fraction)
        offsets = np.arange(kernel.size) + start - (50 + fraction)
        for frequency in (500, 4000, 7000):
            assert abs(magnitude_db(kernel, frequency, offsets)) < 0.02


def test_diffuse_admittance_matches_angle_integrated_power():
    room = world_preset("turn").room
    nodes, weights = np.polynomial.legendre.leggauss(128)
    cosine = (nodes + 1) / 2
    for loss in (0.0, 0.045, 0.665, 0.9, 0.99):
        materials = {
            name: replace(
                material,
                absorption=MaterialSpectrum.constant(loss, material.absorption.center_frequencies_hz),
                transmission=MaterialSpectrum.constant(0, material.transmission.center_frequencies_hz),
            )
            for name, material in room.materials.items()
        }
        models, metadata = material_absorption_relaxation_models(
            replace(room, materials=materials), rir_algorithm="v2"
        )
        admittance = models["west"].normalized_admittance(1000).real
        reflection = (cosine - admittance) / (cosine + admittance)
        integrated_loss = (weights * cosine) @ (1 - reflection**2)
        endpoints = metadata["boundaries"]["west"]["endpoint_properties"]
        assert all(endpoint["diffuse_loss_clamped"] == (loss == 0.99) for endpoint in endpoints)
        assert integrated_loss == pytest.approx(min(loss, 0.951222), abs=1e-7)


def test_diffuse_admittance_fits_octaves_of_a_known_passive_boundary():
    room = world_preset("turn").room
    known = FirstOrderRelaxationAdmittance(0.02, 0.19, 380.0)
    nodes, weights = np.polynomial.legendre.leggauss(128)
    mu = ((nodes + 1) / 2)[:, None]
    centers = next(iter(room.materials.values())).absorption.center_frequencies_hz
    admittance = np.array([known.normalized_admittance(f) for f in centers])
    reflection = (mu - admittance) / (mu + admittance)
    target = (weights * mu[:, 0]) @ (1 - np.abs(reflection) ** 2)
    materials = {
        key: replace(
            material,
            absorption=MaterialSpectrum(centers, target.tolist()),
            transmission=MaterialSpectrum.constant(0.0, centers),
        )
        for key, material in room.materials.items()
    }
    models, _ = material_absorption_relaxation_models(
        replace(room, materials=materials), rir_algorithm="v2",
    )
    np.testing.assert_allclose(
        [models["west"].normalized_admittance(f) for f in centers],
        admittance,
        atol=1e-6,
    )


def test_v2_scene_interactions_keep_wall_reflections_specular():
    room = world_preset("turn").room
    boundaries, _ = material_absorption_relaxation_models(room, rir_algorithm="v2")
    generation = dict(max_order=2, boundary_admittance_models=boundaries, rir_algorithm="v2")
    plain = generate_scene_shoebox_path_events(room, **generation).events
    interactions = generate_scene_shoebox_path_events(
        room, include_scene_interactions=True, **generation,
    ).events
    reflections = [event for event in plain if event.path_type == "specular_reflection"]
    assert reflections and all(event in interactions for event in reflections)
    assert not any(event.path_type == "scattering" for event in interactions)


def test_arrival_safe_sinc_changes_only_reflections_outside_direct_window():
    room = world_preset("turn").room
    events = generate_scene_shoebox_path_events(room, max_order=1).events
    direct = next(event for event in events if event.path_type == "direct")
    reflection = next(event for event in events if event.path_type == "specular_reflection")
    onset = int(np.floor(direct.delay_s * SR))
    direct = replace(direct, visible=False)
    options = dict(sample_rate_hz=SR, num_samples=onset + 100)
    for gap, reference in (
        (WINDOWED_SINC_HALF_WIDTH - 1, "causal_wideband"),
        (WINDOWED_SINC_HALF_WIDTH, "windowed_sinc"),
    ):
        delay = (onset + gap + 0.5) / SR
        event = replace(
            reflection, delay_s=delay, distance_m=delay * reflection.sound_speed_m_s,
            visible=True,
        )
        actual = render_path_events(
            [direct, event], fractional_delay="arrival_safe_sinc", **options
        )
        expected = render_path_events([event], fractional_delay=reference, **options)
        np.testing.assert_array_equal(actual, expected)
        assert not actual[:onset].any()
        assert actual[onset + gap - WINDOWED_SINC_HALF_WIDTH + 1 : onset + gap].any() == (
            reference == "windowed_sinc"
        )


def test_wideband_fractional_delay_improves_complex_response_with_causal_support():
    fractions = (np.arange(257) + 0.5) / 257
    frequencies = np.linspace(0.0, SR / 2, 513)
    omega = 2 * np.pi * frequencies / SR
    ideal_removal = np.exp(1j * fractions[:, None] * omega)
    responses = []
    for kernel in (causal_fractional_delay_kernel, causal_wideband_kernel):
        delays_and_taps = [kernel(11 + fraction) for fraction in fractions]
        assert all(start == 11 for start, _ in delays_and_taps)
        taps = np.stack([taps for _, taps in delays_and_taps])
        indices = np.arange(taps.shape[-1])
        np.testing.assert_allclose(taps.sum(axis=-1), 1.0, atol=1e-13, rtol=0)
        np.testing.assert_allclose(taps @ indices, fractions, atol=1e-12, rtol=0)
        responses.append((taps @ np.exp(-1j * indices[:, None] * omega)) * ideal_removal)

    old, new = responses
    passband = frequencies <= 7000
    crossover = (frequencies >= 700) & (frequencies <= 1300)
    assert np.linalg.norm(new[:, passband] - 1) < 0.55 * np.linalg.norm(old[:, passband] - 1)
    assert np.max(np.abs(np.angle(new[:, passband], deg=True))) < 34
    assert np.max(np.abs(np.angle(new[:, crossover], deg=True))) < 0.55
    assert np.max(np.abs(20 * np.log10(np.abs(new[:, crossover])))) < 0.075
    assert np.max(np.abs(20 * np.log10(np.abs(new[:, passband])))) < 2.6
    assert np.max(np.abs(new)) < 10 ** (1.51 / 20)

    start, taps = causal_wideband_kernel(11.0)
    assert start == 11 and taps[0] == 1.0 and not taps[1:].any()


def test_path_event_backend_only_enables_wideband_delay_in_v2():
    room = world_preset("turn").room
    backend = PathEventHighFrequencyBackend(max_order=0, air_absorption=False)
    config = HybridRIRConfig(sample_rate=SR, duration=0.1)
    options = dict(sample_rate_hz=SR, num_samples=config.num_samples)
    legacy = backend.simulate(room, config)[0]
    v2 = backend.simulate(room, replace(config, rir_algorithm="v2"))[0]
    events = generate_scene_shoebox_path_events(room, max_order=0)
    expected = render_path_events(events, fractional_delay="arrival_safe_sinc", **options)
    np.testing.assert_array_equal(legacy, render_path_events(events, **options).astype("float32"))
    np.testing.assert_array_equal(v2, expected.astype("float32"))
    first = int(np.floor(events.events[0].delay_s * SR))
    assert not np.any(v2[:first])
    assert not np.array_equal(v2, legacy)


def test_fractional_read_is_zero_away_from_the_signal():
    out = fractional_read(np.ones(10), np.array([-100.0, -40.0, 5.0, 60.0]))
    assert out[0] == 0 and out[1] == 0 and out[3] == 0
    assert out[2] == pytest.approx(1.0, abs=0.02)


def test_static_renderer_offers_windowed_sinc_without_changing_its_default():
    spec = world_preset("turn")
    bounds, _ = material_absorption_relaxation_models(spec.room)
    events = generate_scene_shoebox_path_events(
        spec.room, max_order=0, boundary_admittance_models=bounds
    )
    kwargs = dict(sample_rate_hz=SR, num_samples=600)
    lagrange = render_path_events(events, **kwargs)
    sinc = render_path_events(events, fractional_delay="windowed_sinc", **kwargs)
    first = int(np.floor(events.events[0].delay_s * SR))
    assert not np.any(lagrange[:first])  # the causal contract of the default
    assert np.any(sinc[first - 15 : first])  # band-limited pre-ringing
    assert np.sum(sinc) == pytest.approx(np.sum(lagrange), rel=1e-3)
    with pytest.raises(ValueError, match="fractional_delay"):
        render_path_events(events, fractional_delay="cubic", **kwargs)


def test_band_gain_interpolates_in_log_frequency_and_combines():
    gain = PathBandGain([125.0, 1000.0], [1.0, 0.25], "test")
    assert gain.at([0.0, 125.0, np.sqrt(125.0 * 1000.0), 8000.0]) == pytest.approx(
        [1.0, 1.0, 0.625, 0.25]
    )
    product = gain.times(PathBandGain([500.0], [2.0], "flat"))
    assert product.frequencies_hz == [125.0, 500.0, 1000.0]
    assert product.at([1000.0])[0] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        PathBandGain([1000.0, 500.0], [1.0, 1.0], "unordered")
    with pytest.raises(ValueError):
        PathBandGain([1000.0], [-1.0], "negative")


def test_band_gain_round_trips_and_is_absent_from_plain_events():
    spec = world_preset("turn")
    event = generate_scene_shoebox_path_events(spec.room, max_order=0).events[0]
    plain = replace(event, source_directivity_gain=1.0, band_gain=None)
    assert "band_gain" not in plain.to_dict()
    banded = replace(plain, band_gain=PathBandGain([250.0, 4000.0], [0.8, 0.1], "t"))
    assert PathEvent.from_dict(banded.to_dict()) == banded


def test_minimum_phase_band_filter_matches_a_directivity_curve():
    bands = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0]
    target_db = SPEECH_DIRECTIVITY_RELATIVE_DB[-1]
    gain = PathBandGain(bands, list(10 ** (target_db / 20)), "behind")
    taps = minimum_phase_band_filter(gain, SR)
    for band, expected in zip(bands, target_db):
        assert magnitude_db(taps, band) == pytest.approx(expected, abs=0.15)
    energy = np.cumsum(taps**2) / np.sum(taps**2)
    assert energy[7] > 0.9  # minimum phase: the arrival stays at the start


def test_speech_directivity_follows_the_measured_table():
    forward = [0.0, 0.0, 0.0]
    for angle, row in ((0, 0), (90, 6), (180, 12)):
        direction = [np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0.0]
        gain = directivity_band_gain("speech_human", forward, direction)
        assert 20 * np.log10(gain.magnitude) == pytest.approx(
            SPEECH_DIRECTIVITY_RELATIVE_DB[row], abs=1e-9
        )
    with pytest.raises(ValueError, match="frequency"):
        directivity_pressure_gain("speech_human", forward, [1.0, 0.0, 0.0])


def test_generator_attaches_speech_directivity_as_band_gain():
    spec = world_preset("turn")
    bounds, _ = material_absorption_relaxation_models(spec.room)

    def events_with(directivity):
        tr = replace(
            spec.room.sources[0], directivity_id=directivity, pose=Pose([3.0, 2.5, 1.5], [0, 0, 0])
        )
        return generate_scene_shoebox_path_events(
            replace(spec.room, sources=[tr]), max_order=1, boundary_admittance_models=bounds
        )

    human = events_with("speech_human")
    assert all(e.band_gain is not None and e.source_directivity_gain == 1.0 for e in human.events)
    assert human.metadata["source_directivity_model"] == "monson2012_octave_band_table"
    cardioid = events_with("speech_cardioid")
    assert all(e.band_gain is None for e in cardioid.events)
    # Facing away from the microphone: the direct path is 19 dB down at 4 kHz.
    direct = human.events[0]
    assert 20 * np.log10(direct.band_gain.at([4000.0])[0]) == pytest.approx(-18.9, abs=0.5)


def screen(footprint, z_max=3.0):
    return SceneObject("s", "partition", footprint, 0.0, z_max, "m", 0.3, 0.1)


def test_screen_gain_limits():
    start, stop = np.array([1.0, 0.0, 1.5]), np.array([5.0, 0.0, 1.5])
    half_plane = screen([[2.9, -50], [3.0, -50], [3.0, 0], [2.9, 0]])
    gain = screen_insertion_gain(start, stop, half_plane, room_height_m=3.0, sound_speed_m_s=343.0)
    np.testing.assert_allclose(20 * np.log10(np.abs(gain)), -6.02, atol=0.1)
    wall = screen([[2.9, -50], [3.0, -50], [3.0, 50], [2.9, 50]])
    gain = screen_insertion_gain(start, stop, wall, room_height_m=3.0, sound_speed_m_s=343.0)
    assert np.all(20 * np.log10(np.abs(gain)) < -35)
    behind = screen([[6.0, -0.5], [6.5, -0.5], [6.5, 0.5], [6.0, 0.5]])
    gain = screen_insertion_gain(start, stop, behind, room_height_m=3.0, sound_speed_m_s=343.0)
    np.testing.assert_allclose(gain, 1.0)


def test_occlusion_preset_fades_continuously_and_darkens_with_frequency():
    spec = world_preset("occlusion")
    bounds, _ = material_absorption_relaxation_models(spec.room)
    source = spec.sources[0]
    levels = []
    for t in np.arange(0.0, 10.0, 0.02):
        state = source.pose_at(np.array([t]))[0]
        tr = replace(spec.room.sources[0], pose=Pose(state[:3].tolist(), [state[3], 0, 0]))
        events = generate_scene_shoebox_path_events(
            replace(spec.room, sources=[tr, *spec.room.sources[1:]]),
            max_order=0,
            occlusion_model="fresnel_kirchhoff",
            boundary_admittance_models=bounds,
        )
        direct = events.events[0]
        assert direct.visible
        levels.append(20 * np.log10(direct.band_gain.at([250.0, 1000.0, 4000.0])))
    levels = np.array(levels)
    assert np.max(np.abs(np.diff(levels, axis=0))) < 1.0  # no switching
    deepest = levels[len(levels) // 2]
    assert deepest[0] > -4 and deepest[2] < -10  # low frequencies bend around


def test_occlusion_without_objects_leaves_events_untouched():
    spec = world_preset("turn")
    events = generate_scene_shoebox_path_events(spec.room, max_order=1)
    assert apply_fresnel_kirchhoff_occlusion(events, spec.room) is events


def test_fresnel_occlusion_is_exclusive_with_discrete_interactions():
    spec = world_preset("occlusion")
    with pytest.raises(ValueError, match="include_scene_interactions"):
        generate_scene_shoebox_path_events(
            spec.room, occlusion_model="fresnel_kirchhoff", include_scene_interactions=True
        )
    with pytest.raises(ValueError, match="occlusion_model"):
        generate_scene_shoebox_path_events(spec.room, occlusion_model="ray")


def test_interaction_paths_carry_the_speech_directivity_of_their_own_departure():
    spec = world_preset("occlusion")
    behind_screen = Pose([4.0, 2.5, 1.5], [0.0, 0.0, 0.0])  # facing away from the microphone
    talker = replace(spec.room.sources[0], pose=behind_screen)
    blocker = replace(spec.room.objects[0], transmission=0.2)
    room = replace(spec.room, sources=[talker], objects=[blocker])
    bounds, _ = material_absorption_relaxation_models(room)
    events = generate_scene_shoebox_path_events(
        room, max_order=1, boundary_admittance_models=bounds, include_scene_interactions=True
    )
    derived = [e for e in events.events if e.path_type in {"scattering", "transmission", "diffraction"}]
    assert {e.path_type for e in derived} == {"scattering", "transmission", "diffraction"}
    for event in derived:
        expected = directivity_band_gain(
            "speech_human", talker.pose.orientation_ypr_deg, event.departure_direction_unit
        )
        assert event.band_gain is not None, event.event_id
        np.testing.assert_allclose(event.band_gain.magnitude, expected.magnitude)


def test_a_microphone_above_a_table_also_hears_each_arrival_off_the_table_top():
    top, height, source = 0.75, 0.22, np.array([3.6, 2.8, 1.25])
    table = PolygonObstacle(
        footprint=[[2.0, 2.0], [4.0, 2.0], [4.0, 3.6], [2.0, 3.6]],
        z_min=0.0, z_max=top, material="table", absorption=0.5, scattering=0.0,
    )

    def scene(mic_height):
        geometry = HybridRIRScene(
            room_dim=[7.0, 6.0, 3.2], rt60=0.5, mic_pos=[3.0, 2.8, top + mic_height],
            source_pos=[source.tolist()], source_labels=["near_0"], obstacles=[table],
        )
        room = upgrade_hybrid_scene_to_v2(geometry, seed=5, room_type="office")
        return replace(
            room,
            sources=[replace(room.sources[0], directivity_id="omnidirectional")],
            objects=[replace(room.objects[0], absorption=0.5, scattering=0.0, transmission=0.0)],
        )

    room = scene(height)
    mic = np.asarray(room.mic_pos)
    image = np.array([mic[0], mic[1], 2 * top - mic[2]])
    direct, bounce = np.linalg.norm(source - mic), np.linalg.norm(source - image)
    assert len(generate_scene_shoebox_path_events(room, max_order=0).events) == 1
    event_set = generate_scene_shoebox_path_events(room, max_order=0, rir_algorithm="v2")
    events = event_set.events
    assert [event.distance_m for event in events] == pytest.approx([direct, bounce])
    # The bounces are complete only as far as the image's own lattice reaches:
    # the first path it omits runs from the source's floor image.
    assert event_set.metadata["first_image_above_max_order_distance_m"] == pytest.approx(
        np.linalg.norm(source * [1, 1, -1] - image)
    )
    assert events[1].surface_ids == ["object_000:top"] and events[1].visible
    assert receiver_support_reflector(scene(0.5)) is None

    # Every reflection of a higher-order render bounces on the top, inside it.
    for event in generate_scene_shoebox_path_events(room, max_order=2, rir_algorithm="v2").events:
        if event.event_id.endswith(":support"):
            point = event.interaction_points_m[-1]
            assert point[2] == pytest.approx(top, abs=1e-5) and table.contains_xy(point)

    # The two arrivals interfere as a locally reacting plane predicts.
    config = HybridRIRConfig(
        sample_rate=SR, duration=0.25, num_near_sources=1, num_far_sources=0,
        output_mode="calibrated", rir_algorithm="v2",
    )
    rir = PathEventHighFrequencyBackend(
        max_order=0, air_absorption=False, include_scene_interactions=False
    ).simulate(room, config)[0]
    admittance = receiver_support_reflector(room)[2].normalized_admittance(1000.0).real
    cosine = (source[2] - image[2]) / bounce
    reflection = (cosine - admittance) / (cosine + admittance)
    assert 0.5 < reflection < 0.9
    frequency = np.fft.rfftfreq(16384, 1 / SR)
    band = (frequency > 150) & (frequency < 2500)
    phase = -2j * np.pi * frequency[band] / room.environment.sound_speed_m_s
    expected = np.abs(np.exp(phase * direct) / direct + reflection * np.exp(phase * bounce) / bounce)
    rendered = np.abs(np.fft.rfft(rir, 16384))[band]
    assert np.max(np.abs(20 * np.log10(rendered / expected))) < 0.5


@pytest.mark.parametrize("mic_height", [0.20, 0.21])
def test_a_low_top_whose_mirror_image_leaves_the_room_keeps_the_other_paths(mic_height):
    # The bounce mirrors the microphone in the top: 2 * 0.10 - 0.20 m is the floor.
    platform = PolygonObstacle(
        footprint=[[2.0, 2.0], [4.0, 2.0], [4.0, 3.6], [2.0, 3.6]],
        z_min=0.0, z_max=0.10, material="table", absorption=0.5, scattering=0.0,
    )

    def events(height, rir_algorithm):
        geometry = HybridRIRScene(
            room_dim=[7.0, 6.0, 3.2], rt60=0.5, mic_pos=[3.0, 2.8, height],
            source_pos=[[3.6, 2.8, 1.25]], source_labels=["near_0"], obstacles=[platform],
        )
        room = upgrade_hybrid_scene_to_v2(geometry, seed=5, room_type="office")
        return generate_scene_shoebox_path_events(room, max_order=1, rir_algorithm=rir_algorithm)

    assert events(0.19, "v2").metadata["receiver_support_reflection"]["event_count"] > 0
    skipped = events(mic_height, "v2")
    assert skipped.events == events(mic_height, "legacy").events
    assert skipped.metadata["receiver_support_reflection"]["event_count"] == 0
    assert "floor" in skipped.metadata["receiver_support_reflection"]["skipped"]
