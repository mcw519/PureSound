import json
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from puresound.audio.rir.path_events import material_absorption_relaxation_models
from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.path_events.fractional_delay import WINDOWED_SINC_HALF_WIDTH
from puresound.audio.rir.path_events.geometry import shoebox_first_image_above_order_distance
from puresound.audio.rir.render.coupling import (
    PATH_EVENT_FDN_COUPLING_POLICY,
    complete_path_tail_energy_target,
    couple_path_event_rir_with_fdn,
    equal_power_transition_weights,
)
from puresound.audio.rir.render.directional_decay import (
    DirectionalDecay, _systematic_resample, apply_directional_decay, estimate_directional_decay,
    trace_room_energy,
)
from puresound.audio.rir.render.high_frequency import fdn as fdn_module
from puresound.audio.rir.render.high_frequency import path_event as path_event_module
from puresound.audio.rir.scene.sampling import HybridRIRScene, PolygonObstacle, upgrade_hybrid_scene_to_v2
from puresound.audio.rir.scene.schema import MaterialSpectrum


def _path_event_fixture(sample_rate=8000, duration_s=0.8):
    signal = np.zeros(int(round(sample_rate * duration_s)), dtype=np.float64)
    direct = 80
    for offset, amplitude in (
        (0, 1.0),
        (31, -0.45),
        (79, 0.32),
        (151, -0.24),
        (239, 0.18),
        (397, -0.12),
    ):
        if direct + offset < signal.size:
            signal[direct + offset] = amplitude
    return signal, direct


def test_equal_power_weights_are_complementary_and_exact_at_endpoints():
    early, late = equal_power_transition_weights(100, 20, 60)

    assert np.array_equal(early[:21], np.ones(21))
    assert np.array_equal(late[:21], np.zeros(21))
    assert np.array_equal(early[61:], np.zeros(39))
    assert np.array_equal(late[61:], np.ones(39))
    assert np.max(np.abs(early**2 + late**2 - 1.0)) < 5e-16


def test_coupling_preserves_early_samples_and_energy_deterministically():
    signal, direct = _path_event_fixture()
    kwargs = {
        "sample_rate": 8000,
        "direct_sample": direct,
        "target_rt60_s_by_hz": {500.0: 0.45, 1000.0: 0.38, 2000.0: 0.32},
        "mixing_time_s": 0.024,
        "transition_duration_s": 0.016,
    }
    result = couple_path_event_rir_with_fdn(signal, seed=21, **kwargs)
    metadata = result.metadata
    start = metadata["transition_start_sample"]
    end = metadata["transition_end_sample"]

    assert metadata["policy"] == PATH_EVENT_FDN_COUPLING_POLICY
    assert np.array_equal(result.rir[: start + 1], signal[: start + 1])
    assert np.count_nonzero(result.diffuse_component[: start + 1]) == 0
    assert np.count_nonzero(result.coherent_component[end + 1 :]) == 0
    assert metadata["pre_transition_max_abs_error"] == 0.0
    assert metadata["energy"]["relative_energy_error"] < 1e-12
    assert np.all(np.isfinite(result.rir))
    assert np.count_nonzero(result.rir[:direct]) == 0
    json.dumps(metadata, allow_nan=False)

    # Same seed, same output; another seed changes only the late field.
    repeated = couple_path_event_rir_with_fdn(signal, seed=21, **kwargs)
    changed = couple_path_event_rir_with_fdn(signal, seed=23, **kwargs)
    assert np.array_equal(result.rir, repeated.rir)
    assert not np.array_equal(result.rir[start + 1 :], changed.rir[start + 1 :])
    assert np.array_equal(result.rir[: start + 1], changed.rir[: start + 1])

    with pytest.raises(ValueError, match="too short"):
        couple_path_event_rir_with_fdn(
            signal[:320],
            sample_rate=8000,
            direct_sample=direct,
            target_rt60_s_by_hz={1000.0: 0.4},
            mixing_time_s=0.03,
            transition_duration_s=0.03,
        )
    with pytest.raises(ValueError, match="one-dimensional"):
        couple_path_event_rir_with_fdn(
            np.zeros((2, 1000)),
            sample_rate=8000,
            direct_sample=10,
            target_rt60_s_by_hz={1000.0: 0.4},
        )


def test_long_rt60_extrapolates_more_energy_than_short_rt60():
    signal, direct = _path_event_fixture(duration_s=1.0)
    common = {
        "sample_rate": 8000,
        "direct_sample": direct,
        "mixing_time_s": 0.024,
        "transition_duration_s": 0.016,
        "seed": 24,
    }
    short = couple_path_event_rir_with_fdn(
        signal,
        target_rt60_s_by_hz={500.0: 0.3, 1000.0: 0.3, 2000.0: 0.3},
        **common,
    )
    long = couple_path_event_rir_with_fdn(
        signal,
        target_rt60_s_by_hz={500.0: 1.6, 1000.0: 1.6, 2000.0: 1.6},
        **common,
    )
    short_energy = short.metadata["energy"]
    long_energy = long.metadata["energy"]

    assert short_energy["target_original_post_transition_energy"] > short_energy[
        "finite_original_post_transition_energy"
    ]
    assert long_energy["target_original_post_transition_energy"] > short_energy[
        "target_original_post_transition_energy"
    ]
    assert long.metadata["path_tail_extrapolation"]["extrapolated_energy"] > (
        short.metadata["path_tail_extrapolation"]["extrapolated_energy"]
    )


def test_v2_matches_each_fdn_band_and_ignores_energy_below_its_octaves():
    signal, direct = _path_event_fixture()
    kwargs = {
        "sample_rate": 8000,
        "direct_sample": direct,
        "target_rt60_s_by_hz": {500.0: 0.45, 1000.0: 0.38, 2000.0: 0.32},
        "seed": 21,
    }
    result = couple_path_event_rir_with_fdn(signal, rir_algorithm="v2", **kwargs)
    bands = result.metadata["energy"]["bands"].values()
    for band in bands:
        gain = band["fdn_output_gain"]
        realized = (
            band["coherent_energy"]
            + 2 * gain * band["coherent_fdn_cross_inner_product"]
            + gain**2 * band["fdn_energy_before_gain"]
        )
        assert realized == pytest.approx(band["target_post_transition_energy"], rel=1e-12)

    # A slow bump between the crossfade and the last event, below every FDN
    # octave, dominates the full-band tail energy but leaves each band alone.
    end = result.metadata["transition_end_sample"]
    last = int(np.flatnonzero(signal)[-1])
    bump = np.zeros_like(signal)
    bump[end + 1 : last] = 0.2 * np.hanning(last - end - 1)
    shifted = couple_path_event_rir_with_fdn(signal + bump, rir_algorithm="v2", **kwargs)
    np.testing.assert_allclose(
        [band["fdn_output_gain"] for band in shifted.metadata["energy"]["bands"].values()],
        [band["fdn_output_gain"] for band in bands],
        rtol=5e-3,
    )
    legacy = [
        couple_path_event_rir_with_fdn(path, **kwargs).metadata["energy"]["fdn_output_gain"]
        for path in (signal, signal + bump)
    ]
    assert legacy[1] > 2 * legacy[0]


def test_v2_counts_the_rendered_tail_only_where_every_path_is_enumerated():
    signal, direct = _path_event_fixture()
    kwargs = {
        "sample_rate": 8000,
        "direct_sample": direct,
        "target_rt60_s_by_hz": {500.0: 0.45, 1000.0: 0.38, 2000.0: 0.32},
        "seed": 21,
        "rir_algorithm": "v2",
    }
    extrapolated = couple_path_event_rir_with_fdn(signal, **kwargs)
    last = int(np.flatnonzero(signal)[-1])
    # A higher order adds paths only after the complete interval. The
    # extrapolation counts them; the complete-interval target cannot.
    higher = signal.copy()
    higher[last + 40] = 0.3
    assert not np.array_equal(couple_path_event_rir_with_fdn(higher, **kwargs).rir, extrapolated.rir)
    complete = [
        couple_path_event_rir_with_fdn(path, **kwargs, complete_until_sample=last) for path in (signal, higher)
    ]
    np.testing.assert_array_equal(complete[0].rir, complete[1].rir)
    assert "path_tail_fallback" not in complete[0].metadata

    # An interval that ends inside the crossfade keeps the extrapolation.
    end = extrapolated.metadata["transition_end_sample"]
    fallback = couple_path_event_rir_with_fdn(signal, **kwargs, complete_until_sample=end - 1)
    np.testing.assert_array_equal(fallback.rir, extrapolated.rir)
    assert fallback.metadata["path_tail_fallback"] == "complete_image_interval_ends_before_the_crossfade_end"


def test_the_complete_interval_continues_an_exponential_band_tail_exactly():
    rate, rt60, start = 8000, 0.4, 300
    band = 10.0 ** (-3.0 * np.arange(4000) / (rt60 * rate))  # energy falls 60 dB per RT60
    exact = float(np.dot(band[start:], band[start:]))
    # A window cut short by the start, a full window, and an interval complete to the end.
    for complete_until in (500, 900, band.size):
        target, _ = complete_path_tail_energy_target(band, start, complete_until, rate, rt60)
        assert target == pytest.approx(exact, rel=1e-12)


def test_v2_backend_counts_each_channel_until_its_first_omitted_image():
    faces = ("west", "east", "south", "north", "floor", "ceiling")
    room, _ = _uniform_spectrum_room(dict.fromkeys(faces, 0.3), 0.2)
    config = HybridRIRConfig(
        sample_rate=8000, duration=0.3, num_near_sources=1, num_far_sources=0, rir_algorithm="v2",
    )
    dimensions, source, mic = (np.asarray(value) for value in (room.dimensions_m, room.source_pos[0], room.mic_pos))
    for max_order in (1, 8):
        backend = fdn_module.PathEventFDNHighFrequencyBackend(max_order=max_order)
        backend.simulate(room, config)
        (channel,) = backend.last_late_field_metadata["channels"]
        first = shoebox_first_image_above_order_distance(dimensions, source, mic, max_order)
        assert channel["complete_until_sample"] == (
            math.floor(first / room.environment.sound_speed_m_s * 8000) - (WINDOWED_SINC_HALF_WIDTH - 1)
        )
        # Order 1 is incomplete inside the crossfade; order 8 is not.
        assert ("path_tail_fallback" in channel) == (max_order == 1)


@pytest.mark.parametrize(
    "sample_rate, order, support, cut_at_crossfade",
    [
        (8000, 1, False, False),
        (8000, 8, False, False),
        (16000, 8, True, False),
        (48000, 8, True, False),
        (16000, 8, False, True),
    ],
)
def test_v2_path_distance_limit_preserves_all_consumed_samples(
    sample_rate, order, support, cut_at_crossfade, monkeypatch,
):
    table = PolygonObstacle(
        footprint=[[3.4, 2.2], [4.8, 2.2], [4.8, 3.8], [3.4, 3.8]],
        z_min=0.0, z_max=0.75, material="table", absorption=0.2, scattering=0.1,
    )
    scene = upgrade_hybrid_scene_to_v2(
        HybridRIRScene(
            room_dim=[6.0, 5.0, 3.0], rt60=0.5, mic_pos=[4.0, 3.0, 0.95],
            source_pos=[[1.8, 2.9, 1.45]], source_labels=["near_0"],
            obstacles=[table] if support else [],
        ),
        seed=23, room_type="office", source_directivity_id="speech_human",
    )
    config = HybridRIRConfig(
        sample_rate=sample_rate, duration=0.3, num_near_sources=1, num_far_sources=0,
        rir_algorithm="v2",
    )
    backend = fdn_module.PathEventFDNHighFrequencyBackend(max_order=order)
    if cut_at_crossfade:
        speed = scene.environment.sound_speed_m_s
        first_omitted = shoebox_first_image_above_order_distance(
            np.asarray(scene.dimensions_m), np.asarray(scene.source_pos[0]),
            np.asarray(scene.mic_pos), order,
        )
        cut = math.floor(first_omitted / speed * sample_rate) - (WINDOWED_SINC_HALF_WIDTH - 1)
        direct = round(scene.source_distances()[0] / speed * sample_rate)
        width = round(backend.transition_duration_s * sample_rate)
        backend.mixing_time_s = (cut - direct - (width - width // 2)) / sample_rate
    counts = []
    render = fdn_module.render_path_events

    def record_count(event_set, **kwargs):
        counts.append(len(event_set.events))
        return render(event_set, **kwargs)

    monkeypatch.setattr(fdn_module, "render_path_events", record_count)
    optimized = backend.simulate(scene, config)
    metadata = backend.last_late_field_metadata
    monkeypatch.setattr(backend, "_path_distance_limits", lambda *args: {})
    generate = path_event_module.generate_scene_shoebox_path_events

    def full_path_events(*args, **kwargs):
        return generate(*args, **(kwargs | {"_for_render": False}))

    monkeypatch.setattr(path_event_module, "generate_scene_shoebox_path_events", full_path_events)
    exhaustive = backend.simulate(scene, config)

    assert (counts[0] < counts[1]) == (order > 1 and not cut_at_crossfade)
    if cut_at_crossfade:
        (channel,) = metadata["channels"]
        assert channel["complete_until_sample"] == channel["transition_end_sample"]
    np.testing.assert_array_equal(optimized.view(np.uint32), exhaustive.view(np.uint32))
    assert backend.last_late_field_metadata == metadata


def test_directional_decay_keeps_the_transition_and_sets_the_late_band_power():
    signal, direct = _path_event_fixture()
    options = dict(sample_rate=8000, direct_sample=direct, target_rt60_s_by_hz={1000.0: 0.4})
    baseline = couple_path_event_rir_with_fdn(signal, **options)
    start, end = (baseline.metadata[f"transition_{edge}_sample"] for edge in ("start", "end"))
    ramped = 2 * end - start
    tail = baseline.rir[ramped:] ** 2
    # A constant level between the head and the end of the decaying FDN tail
    # needs attenuation first and amplification later.
    power = float(np.sqrt(np.mean(tail[:192]) * np.mean(tail[-192:])))
    shaped = couple_path_event_rir_with_fdn(
        signal, **options, directional_decay=DirectionalDecay(np.array([0.0, 0.8]), np.full((2, 1), power)),
    )
    np.testing.assert_array_equal(shaped.rir[:end + 1], baseline.rir[:end + 1])
    assert shaped.metadata["directional_decay"]["max_band_gain_db"] > 0

    # A carrier inside the projected range must track the power target.
    time = np.arange(signal.size) / options["sample_rate"]
    carrier = np.cos(2 * np.pi * 1000 * time) * np.exp(-10 * time)
    target = 1e-3
    projected, _ = apply_directional_decay(
        carrier,
        {1000.0: carrier},
        DirectionalDecay(np.array([0.0, 0.8]), np.full((2, 1), target)),
        sample_rate=options["sample_rate"],
        transition_start=start,
        transition_end=end,
        mixing_time_s=0.024,
        band_gains=[1.0],
    )
    blocks = np.array_split(projected[ramped + 192 : -192] ** 2, tail.size // 384)
    np.testing.assert_allclose([np.mean(block) for block in blocks], target, rtol=0.2)


def _uniform_spectrum_room(absorption, scattering):
    geometry = HybridRIRScene(
        room_dim=[6, 5, 4],
        rt60=0.4,
        mic_pos=[4.0, 3.0, 2.0],
        source_pos=[[2.0, 3.0, 2.0]],
        source_labels=["near_0"],
    )
    scene = upgrade_hybrid_scene_to_v2(geometry, seed=11, room_type="office")
    surfaces = [replace(surface, material_id=surface.boundary, patches=[])
                for surface in scene.surfaces]
    materials = {
        surface.boundary: replace(
            scene.materials[original.material_id],
            material_id=surface.boundary,
            absorption=MaterialSpectrum([125, 1000, 8000], [absorption[surface.boundary]] * 3),
            transmission=MaterialSpectrum([125, 1000, 8000], [0.0] * 3),
            scattering=MaterialSpectrum([125, 1000, 8000], [scattering] * 3),
        )
        for surface, original in zip(surfaces, scene.surfaces)
    }
    room = replace(scene, surfaces=surfaces, materials=materials, objects=[])
    models, _ = material_absorption_relaxation_models(room, rir_algorithm="v2")
    return room, models


def _transported_power(room, models, duration_s, include_scattering=True, sample_rate=16000):
    decay = estimate_directional_decay(
        room, sample_rate=sample_rate, duration_s=duration_s, centers_hz=(1000.0,), filter_order=4,
        surface_models={surface.surface_id: models[surface.boundary] for surface in room.surfaces},
        include_scattering=include_scattering, air_absorption=False,
    )
    return decay.time_s, decay.band_power[:, 0]


def test_fdn_target_counts_transmitted_energy_in_v2():
    faces = ("west", "east", "south", "north", "floor", "ceiling")
    absorption_only, _ = _uniform_spectrum_room(dict.fromkeys(faces, 0.2), 0.0)
    same_loss_absorbed, _ = _uniform_spectrum_room(dict.fromkeys(faces, 0.4), 0.0)
    transmitting = replace(
        absorption_only,
        materials={
            name: replace(material, transmission=MaterialSpectrum.constant(0.2, [125, 1000, 8000]))
            for name, material in absorption_only.materials.items()
        },
    )
    backend = fdn_module.PathEventFDNHighFrequencyBackend(air_absorption=False)
    config = HybridRIRConfig(sample_rate=16000, rir_algorithm="v2")
    actual = backend._target_rt60_s_by_hz(transmitting, config)
    assert actual == backend._target_rt60_s_by_hz(same_loss_absorbed, config)
    legacy = replace(config, rir_algorithm="legacy")
    assert backend._target_rt60_s_by_hz(transmitting, legacy) == backend._target_rt60_s_by_hz(
        absorption_only, legacy,
    )
    np.testing.assert_allclose(
        list(actual.values()),
        np.array(list(backend._target_rt60_s_by_hz(absorption_only, config).values())) / 2,
    )


def test_directional_decay_separates_fast_and_slow_energy_at_equal_mean_absorption():
    uneven = {face: 0.65 if face in {"floor", "ceiling"} else 0.05
              for face in ("west", "east", "south", "north", "floor", "ceiling")}
    room, _ = _uniform_spectrum_room(uneven, 0.0)
    areas = np.repeat(np.prod(room.room_dim) / np.asarray(room.room_dim), 2)
    faces = ("west", "east", "south", "north", "floor", "ceiling")
    uniform = dict.fromkeys(uneven, np.average([uneven[face] for face in faces], weights=areas))
    (_, separated), (_, blended) = (
        _transported_power(*_uniform_spectrum_room(absorption, 0.0), 0.32, include_scattering=False)
        for absorption in (uneven, uniform)
    )
    assert separated[0] == pytest.approx(blended[0])
    assert separated[-1] > 1.5 * blended[-1]
    assert np.all(np.diff(separated) <= 0)
    assert np.log(separated[0] / separated[80]) > np.log(separated[-81] / separated[-1])


@pytest.mark.parametrize("scattering", [0.0, 0.5, 1.0])
def test_directional_decay_conserves_energy_for_lossless_walls(scattering):
    faces = ("west", "east", "south", "north", "floor", "ceiling")
    _, lossless = _transported_power(*_uniform_spectrum_room(dict.fromkeys(faces, 0.0), scattering), 0.5)
    np.testing.assert_allclose(lossless, lossless[0], rtol=1e-12)


def test_ray_transport_resolves_first_wall_hit_with_the_correct_absorption():
    dimensions = np.array([6.0, 6.0, 4.0])
    distances = np.array([0.0, 0.69, 1.2, 2.0])
    admittance = np.zeros((6, 1), dtype=complex)
    admittance[4, 0] = 0.2 + 0.1j
    scattering = np.ones_like(admittance.real)
    near = trace_room_energy(
        dimensions, np.array([3.0, 3.0, 0.7]), admittance, scattering, distances, ray_power=15,
    )[:, 0]
    far = trace_room_energy(
        dimensions, np.array([3.0, 3.0, 2.1]), admittance, scattering, distances,
    )[:, 0]
    # At 1.2 m only the nearer source can reach the floor, and at most
    # one wall is reached. The floor-facing cosine has density 1/2.
    y = admittance[4, 0]
    absorbed = quad(lambda mu: 1 - abs((mu - y) / (mu + y))**2, 0.7 / 1.2, 1)[0] / 2
    assert near[2] == pytest.approx(1 - absorbed, abs=3e-5)
    assert np.all(np.diff(near) <= 0)
    np.testing.assert_allclose(near[:2], 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(far, np.ones_like(far))


def test_systematic_resampling_keeps_every_copy_in_its_band_for_offsets_next_to_one():
    ray_count = 2048
    weight = np.zeros(ray_count)
    weight[:256] = 8.0  # total 2048, trailing rays carry nothing
    band_powers = np.stack([weight, np.zeros(ray_count), weight[::-1]])

    class FixedDraw:
        def __init__(self, offset):
            self.offset = offset

        def random(self):
            return self.offset

    for offset in (0.5, np.nextafter(1.0, 0.0)):
        resampled = _systematic_resample(band_powers, np.ones(3, dtype=bool), FixedDraw(offset))
        assert [band for band, _ in resampled] == [0, 2]  # the all-zero band is left alone
        for band, selected in resampled:
            local = selected - band * ray_count
            # Neither the next band's first ray nor one past the last band.
            assert 0 <= local.min() and local.max() < ray_count
            copies = np.bincount(local, minlength=ray_count)
            assert np.all(copies[band_powers[band] == 0] == 0)
            # N copies at total / N carry each ray's power: exactly at a
            # generic offset; next to one, rounding k + u moves single copies
            # across a ray boundary, never out of the band.
            expected = band_powers[band] * ray_count / band_powers[band].sum()
            assert np.abs(copies - expected).max() <= (0 if offset == 0.5 else 1)


def test_directional_decay_filters_only_the_correction_and_keeps_silence():
    fs = 8000
    time = np.arange(fs) / fs
    decay = DirectionalDecay(np.array([0.0, 1.0]), np.full((2, 1), 1e-4))
    options = dict(
        sample_rate=fs, transition_start=128, transition_end=256, mixing_time_s=0.024, band_gains=[1.0],
    )
    power = []
    for freq in (500, 1000):
        signal = 1e-3 * np.cos(2 * np.pi * freq * time)
        out, _ = apply_directional_decay(signal, {1000.0: signal}, decay, **options)
        np.testing.assert_array_equal(out[:257], signal[:257])
        power.append(np.mean((out[2000:6000] - signal[2000:6000]) ** 2))
    assert power[1] > 1e-5
    assert power[0] < 1e-4 * power[1]

    silence = np.zeros_like(time)
    out, gain = apply_directional_decay(silence, {1000.0: silence}, decay, **options)
    np.testing.assert_array_equal(out, silence)
    assert gain == 0.0


def test_fdn_uses_each_eligible_sources_position_for_ray_transport(monkeypatch):
    faces = ("west", "east", "south", "north", "floor", "ceiling")
    room, _ = _uniform_spectrum_room(dict.fromkeys(faces, 0.3), 0.2)
    source = replace(room.sources[0], directivity_id="omnidirectional")
    far = replace(
        source, transducer_id="near_1", channel_index=1,
        pose=replace(source.pose, position_m=[1.0, 1.5, 2.0]),
    )
    cardioid = replace(
        source, transducer_id="near_2", channel_index=2, directivity_id="speech_cardioid",
    )
    room = replace(room, sources=[source, far, cardioid])
    calls = []

    def probe(*args, **kwargs):
        calls.append(kwargs["source_index"])
        zeros = np.zeros((2, len(kwargs["centers_hz"])))
        return DirectionalDecay(np.array([0.0, 0.1]), zeros)

    monkeypatch.setattr(fdn_module, "estimate_directional_decay", probe)
    config = HybridRIRConfig(
        sample_rate=8000, duration=0.1, num_near_sources=3, num_far_sources=0, rir_algorithm="v2",
    )
    backend = fdn_module.PathEventFDNHighFrequencyBackend(max_order=1)
    backend.simulate(room, config)
    assert calls == [0, 1]
    assert ["directional_decay" in c for c in backend.last_late_field_metadata["channels"]] == [
        True, True, False,
    ]
