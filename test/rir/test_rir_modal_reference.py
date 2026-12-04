"""Independent rigid-wall Green function for the v2 modal and hybrid renderers."""

import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.render.crossover import (
    clip_rir_before_physical_arrival,
    hybrid_crossover,
)
from puresound.audio.rir.render.hybrid import generate_hybrid_rir
from puresound.audio.rir.render.low_frequency import pytard
from puresound.audio.rir.render.low_frequency.modal_damping import (
    material_modal_decay_rates,
)
from puresound.audio.rir.render.low_frequency.pytard import (
    GpuARDPytARDBackend,
)
from puresound.audio.rir.scene.sampling import (
    HybridRIRScene,
    upgrade_hybrid_scene_to_v2,
)
from puresound.audio.rir.scene.schema import MaterialSpectrum


def test_modal_fft_falls_back_when_compiled_workspace_would_exceed_budget(monkeypatch):
    modal_bins = pytest.importorskip("puresound.audio.rir.render.low_frequency._modal_bins")
    rng = np.random.default_rng(13)
    drive = np.zeros(600)
    drive[0] = 1.0
    angles = np.linspace(0.01, 2.5, 4096)
    radius = np.exp(-0.005)
    readout = rng.normal(size=(2, angles.size))

    monkeypatch.setattr(pytard, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(pytard, "platform", SimpleNamespace(machine=lambda: "arm64"))
    monkeypatch.setattr(pytard, "_MODAL_FFT_WORKSPACE_BYTES", 0)
    expected = pytard._project_modal_impulse_fft(drive, angles, radius, readout)

    def unexpected_compilation():
        pytest.fail("pole updates fit individually, but the compiled workspace does not")

    monkeypatch.setattr(modal_bins, "compatible_accumulator", unexpected_compilation)
    monkeypatch.setattr(
        pytard, "_MODAL_FFT_WORKSPACE_BYTES", 15 * angles.size * np.dtype(np.complex128).itemsize,
    )
    actual = pytard._project_modal_impulse_fft(drive, angles, radius, readout)
    assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()


def test_modal_accumulator_reuses_spectra_without_carrying_previous_bins():
    modal_bins = pytest.importorskip("puresound.audio.rir.render.low_frequency._modal_bins")
    accumulate = modal_bins.compatible_accumulator()
    if accumulate is None:
        pytest.skip("runtime complex multiply does not match the compiled kernel")
    bins = np.array([0, 1, 0], dtype=np.intp)
    updates = np.array([[0.5, 0.25, 0.125]], dtype=np.complex128)
    spectra = np.full((1, 2, 3), np.nan, dtype=np.complex128)
    for sign in (1, -1):
        terms = sign * np.array([[2 + 3j, 4 + 5j, 6 + 7j]])
        accumulate(bins, updates, terms, spectra)
        expected = sign * np.array([[[8 + 10j, 4 + 5j, 0], [1.75 + 2.375j, 1 + 1.25j, 0]]])
        expected[..., -1] = 0
        assert spectra.tobytes() == expected.tobytes()


def test_compatible_modal_accumulator_returns_none_with_numba_jit_disabled():
    pytest.importorskip("puresound.audio.rir.render.low_frequency._modal_bins")
    subprocess.run(
        [
            sys.executable, "-B", "-c",
            "from puresound.audio.rir.render.low_frequency._modal_bins import compatible_accumulator; "
            "assert compatible_accumulator() is None",
        ],
        env=os.environ | {"NUMBA_DISABLE_JIT": "1"},
        check=True,
    )


@pytest.fixture(scope="module")
def rigid_shoebox():
    config = HybridRIRConfig(
        sample_rate=16000,
        duration=0.25,
        sound_speed=343.3,
        crossover_hz=1000,
        low_fmax_hz=1000,
        output_mode="calibrated",
        tail_fade_ms=0,
        num_near_sources=1,
        num_far_sources=0,
        rir_algorithm="v2",
    )
    scene = HybridRIRScene(
        room_dim=[4.3, 3.4, 2.6],
        rt60=0.4,
        mic_pos=[3.02, 2.41, 1.55],
        source_pos=[[1.13, 0.87, 1.31]],
        source_labels=["near_0"],
    )
    dimensions = np.asarray(scene.room_dim)
    radius = config.sound_speed * config.duration + 1.0
    extent = np.ceil(radius / (2 * dimensions)).astype(int) + 1
    nx, ny, nz = np.meshgrid(*(np.arange(-n, n + 1) for n in extent), indexing="ij")
    shifts = 2 * np.column_stack((nx.ravel(), ny.ravel(), nz.ravel())) * dimensions
    signs = np.asarray([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    images = shifts[:, None, :] + signs * scene.source_pos[0]
    distances = np.linalg.norm(images.reshape(-1, 3) - scene.mic_pos, axis=1)
    distances = distances[distances <= radius]
    return scene, config, distances / config.sound_speed, 1 / distances


def _late_window(time, duration):
    # Use the same smooth observation window for the exact images and samples.
    phase = np.clip((time - 0.1) / (duration - 0.1), 0, 1)
    return 0.5 * (1 + np.cos(np.pi * phase))


def _phase_kernel(frequencies, time):
    return np.exp(-2j * np.pi * frequencies[:, None] * time)


def _rigid_transfers(shoebox, config, frequencies):
    scene, _, delays, gains = shoebox
    n = np.arange(config.num_samples)
    time = n / config.sample_rate
    observed = _phase_kernel(frequencies, time) * _late_window(time, config.duration)
    image_transfer = _phase_kernel(frequencies, delays) @ (
        gains * _late_window(delays, config.duration)
    )
    # The constant Neumann eigenfunction contributes a ramp for a velocity impulse.
    zero_mode = (
        4
        * np.pi
        * config.sound_speed**2
        * n
        / (config.sample_rate**2 * np.prod(scene.room_dim))
    )
    return observed, image_transfer - observed @ zero_mode, image_transfer, zero_mode


@pytest.fixture(scope="module")
def rigid_image_samples(rigid_shoebox):
    _, config, delays, gains = rigid_shoebox
    fft_size = 2 * config.num_samples
    frequency = np.fft.rfftfreq(fft_size, 1 / config.sample_rate)
    spectrum = np.empty(frequency.size, dtype=np.complex128)
    for start in range(0, frequency.size, 64):
        bins = frequency[start : start + 64]
        spectrum[start : start + len(bins)] = _phase_kernel(bins, delays) @ gains
    # Exact fractional phase throughout the tested band. Soft ultrasonic
    # rolloff keeps the sampled reference insensitive to a hard Nyquist edge.
    rolloff = np.clip((frequency / config.sample_rate - 0.32) / 0.16, 0, 1)
    spectrum *= 0.5 * (1 + np.cos(np.pi * rolloff))
    return np.fft.irfft(spectrum, n=fft_size)[None, : config.num_samples]


def _error_db(actual, reference):
    return 20 * np.log10(np.linalg.norm(actual - reference) / np.linalg.norm(reference))


@pytest.mark.parametrize("sample_rate", [16000, 48000])
def test_modal_pressure_scale_uses_output_sample_rate(rigid_shoebox, sample_rate, tmp_path):
    scene, original, *_ = rigid_shoebox
    config = replace(original, sample_rate=sample_rate)
    frequencies = np.arange(500.0, 901.0, 4.0)
    observed, reference, _, _ = _rigid_transfers(rigid_shoebox, config, frequencies)
    backend = GpuARDPytARDBackend(
        apply_rt60_decay=False, third_party_root=tmp_path / "missing-pytard",
    )
    actual = observed @ backend.simulate(scene, config)[0]
    level_db = 20 * np.log10(
        abs(np.vdot(reference, actual)) / np.vdot(reference, reference).real
    )
    assert level_db == pytest.approx(0.0, abs=0.05)
    assert _error_db(actual, reference) < (-85.0 if sample_rate == 16000 else -48.0)


def test_hybrid_preserves_modal_level_and_extended_overlap(
    rigid_shoebox, rigid_image_samples
):
    scene, config, *_ = rigid_shoebox
    backend = GpuARDPytARDBackend(apply_rt60_decay=False)
    high_backend = SimpleNamespace(simulate=lambda scene, config: rigid_image_samples)
    output, metadata = generate_hybrid_rir(config, scene, backend, high_backend)

    axis_frequencies = backend.last_excitation_metadata["complete_axis_frequency_hz"]
    assert min(axis_frequencies) >= 2 * config.crossover_hz
    crossover = metadata["crossover"]
    assert crossover["source_convention_preserved"]
    assert crossover["energy_matching_requested"]
    assert not crossover["energy_matching_applied"]
    assert crossover["low_band_gain_by_channel"] == [1.0]
    assert len(crossover["unapplied_low_band_rms_gain_by_channel"]) == 1

    frequencies = np.arange(500.0, 1501.0, 4.0)
    observed, ref_low, ref_high, _ = _rigid_transfers(
        rigid_shoebox, config, frequencies
    )
    warped = np.tan(np.pi * frequencies / config.sample_rate) / np.tan(
        np.pi * config.crossover_hz / config.sample_rate
    )
    lowpass = 1 / (1 - warped**2 + 1j * np.sqrt(2) * warped) ** 2
    expected = lowpass * (ref_low + warped**4 * ref_high)
    actual = observed @ output.numpy()[0]
    below = (frequencies >= 500) & (frequencies <= 900)
    overlap = (frequencies >= 1100) & (frequencies <= 1500)
    assert _error_db(actual[below], expected[below]) < -28.0
    assert _error_db(actual[overlap], expected[overlap]) < -34.0


def test_exact_image_bands_receive_no_heuristic_phase_correction(
    rigid_shoebox, rigid_image_samples
):
    scene, config, *_ = rigid_shoebox
    _, _, _, zero_mode = _rigid_transfers(rigid_shoebox, config, np.array([1000.0]))
    low = rigid_image_samples - zero_mode
    low_backend = SimpleNamespace(
        simulate=lambda scene, config: low,
        last_modal_metadata={"direct_path_source_convention_matched": True},
    )
    high_backend = SimpleNamespace(simulate=lambda scene, config: rigid_image_samples)
    output, metadata = generate_hybrid_rir(config, scene, low_backend, high_backend)
    assert metadata["crossover"]["phase_alignment_policy"] == "physical_backend_timing"
    assert "phase_calibration" not in metadata["crossover"]
    expected = hybrid_crossover(
        clip_rir_before_physical_arrival(low, scene, config),
        rigid_image_samples,
        replace(config, match_crossover_energy=False),
    )
    np.testing.assert_array_equal(output.numpy(), expected)


def test_v2_pressure_calibration_retains_linear_excitation_and_decay(rigid_shoebox):
    scene, config, *_ = rigid_shoebox
    config = replace(config, duration=0.03004)
    lossless = GpuARDPytARDBackend(apply_rt60_decay=False).simulate(scene, config)
    longer = GpuARDPytARDBackend(apply_rt60_decay=False).simulate(
        scene, replace(config, duration=0.04)
    )
    np.testing.assert_allclose(
        lossless, longer[:, : config.num_samples], rtol=1e-12, atol=1e-13
    )
    damped = GpuARDPytARDBackend(amplitude=0.5, rt60_decay_scale=0.8).simulate(
        scene, config
    )
    arrival = round(
        scene.source_distances()[0] * config.sample_rate / config.sound_speed
    )
    elapsed = (
        np.maximum(np.arange(config.num_samples) - arrival, 0) / config.sample_rate
    )
    expected = 0.5 * lossless * 10 ** (-3 * elapsed / (0.8 * scene.rt60))
    np.testing.assert_allclose(damped, expected, rtol=1e-12, atol=1e-13)


def test_v2_modes_decay_at_the_sabine_rate_whatever_their_indices(rigid_shoebox):
    geometry, config, *_ = rigid_shoebox
    scene = upgrade_hybrid_scene_to_v2(geometry, seed=123, room_type="office")
    scene = replace(
        scene,
        environment=replace(scene.environment, sound_speed_m_s=config.sound_speed),
    )
    material = next(iter(scene.materials.values()))
    centers = material.absorption.center_frequencies_hz

    def with_west_loss(absorption, transmission=0.0):
        uniform = replace(
            material,
            absorption=MaterialSpectrum.constant(0.2, centers),
            transmission=MaterialSpectrum.constant(0.0, centers),
        )
        west_material = replace(
            uniform,
            material_id="west",
            absorption=MaterialSpectrum.constant(absorption, centers),
            transmission=MaterialSpectrum.constant(transmission, centers),
        )
        surfaces = [
            replace(
                surface,
                material_id="west"
                if surface.boundary == "west"
                else uniform.material_id,
                patches=[],
            )
            for surface in scene.surfaces
        ]
        return replace(
            scene,
            surfaces=surfaces,
            materials={
                uniform.material_id: uniform,
                "west": west_material,
            },
        )

    frequencies = np.array([250.0, 500.0, 1000.0])
    indices = np.ones((2, 1), dtype=int)

    def gamma(room, algorithm):
        return material_modal_decay_rates(
            room,
            np.array([[1], [0]]),
            indices,
            indices,
            2 * np.pi * frequencies,
            config.sound_speed,
            rir_algorithm=algorithm,
        )

    # Row 0 has three positive indices; row 1 has a zero x index.
    uniform = with_west_loss(0.2)
    baseline = gamma(uniform, "v2")
    sabine = list(uniform.predicted_octave_rt60_s(frequencies).values())
    np.testing.assert_allclose(np.log(1000) / baseline[0], sabine, rtol=0.01)
    np.testing.assert_array_equal(baseline[1], baseline[0])
    legacy = gamma(uniform, "legacy")
    np.testing.assert_array_equal(legacy[0], 2 * baseline[0])
    absorbed = with_west_loss(0.4)
    transmitted = with_west_loss(0.2, transmission=0.2)
    # Legacy keeps the rigid-wall participation: the west wall counts half
    # for the mode with a zero x index.
    change = gamma(absorbed, "legacy") - legacy
    np.testing.assert_allclose(change[1], 0.5 * change[0], rtol=1e-12)
    np.testing.assert_array_equal(gamma(transmitted, "v2"), gamma(absorbed, "v2"))
    np.testing.assert_array_equal(gamma(transmitted, "legacy"), gamma(uniform, "legacy"))
    assert transmitted.predicted_octave_rt60_s(
        frequencies, include_transmission=True,
    ) == absorbed.predicted_octave_rt60_s(frequencies)
    np.testing.assert_array_equal(
        gamma(with_west_loss(0.8, transmission=0.6), "v2"),
        gamma(with_west_loss(1.0), "v2"),
    )
