"""Receiver electronics contracts independent of room rendering."""

from dataclasses import FrozenInstanceError, asdict, replace

import numpy as np
import pytest

from puresound.audio.rir.render.device import device_reference, process_device
from puresound.audio.rir.scene.device import DEVICE_PRESETS, DeviceSettings


SR = 16000


def process(samples, **kwargs):
    return process_device(samples, SR, DeviceSettings(**kwargs), seed=42)


def test_ideal_preserves_samples_and_input():
    source = np.random.default_rng(42).normal(size=4096).astype(np.float32)
    original = source.copy()
    output = process(source)
    assert output.dtype == np.float32
    np.testing.assert_array_equal(output, source)
    output[0] += 1
    np.testing.assert_array_equal(source, original)
    assert process([]).shape == (0,)


def test_presets_are_independent_and_serializable():
    assert set(DEVICE_PRESETS) == {
        "ideal",
        "smartphone",
        "laptop",
        "headset",
        "conference",
    }
    for settings in DEVICE_PRESETS.values():
        assert DeviceSettings(**asdict(settings)) == settings
        with pytest.raises(FrozenInstanceError):
            settings.gain_db = 4
        result = process_device(np.zeros(1024), SR, settings, 42)
        assert result.shape == (1024,)
        assert np.isfinite(result).all()
    changed = replace(DEVICE_PRESETS["laptop"], gain_db=5)
    assert DEVICE_PRESETS["laptop"].gain_db == 0
    assert changed.gain_db == 5


@pytest.mark.parametrize(
    "field,value",
    [
        ("low_cut_hz", -1),
        ("high_cut_hz", 20001),
        ("self_noise_dbfs", -161),
        ("self_noise_dbfs", True),
        ("sensitivity_db", 61),
        ("gain_db", float("nan")),
        ("saturation_drive_db", -1),
        ("clip_level", 0),
        ("clip_level", 1.01),
        ("agc", 1),
        ("agc_target_dbfs", -2),
        ("agc_attack_ms", 0),
        ("agc_release_ms", 0),
        ("agc_max_gain_db", 61),
        ("quantization_bits", 1),
        ("quantization_bits", 25),
        ("quantization_bits", 16.0),
    ],
)
def test_invalid_settings_raise(field, value):
    with pytest.raises(ValueError):
        DeviceSettings(**{field: value})


def test_invalid_cutoff_order_and_nyquist_raise():
    with pytest.raises(ValueError):
        DeviceSettings(low_cut_hz=1000, high_cut_hz=500)
    with pytest.raises(ValueError, match="Nyquist"):
        process([0.1], high_cut_hz=8000)


@pytest.mark.parametrize("samples", [[np.nan], [np.inf], [[0.1]], [1j], ["audio"]])
def test_invalid_audio_raises(samples):
    with pytest.raises(ValueError):
        process(samples)


@pytest.mark.parametrize("rate", [0, 999, 384001, True, 16000.0])
def test_invalid_rate_raises(rate):
    with pytest.raises(ValueError):
        process_device([0], rate, DeviceSettings(), 42)


def test_gain_and_relative_sensitivity_are_independent():
    source = np.array([0.01, -0.01, 0.02])
    np.testing.assert_allclose(
        process(source, sensitivity_db=6, gain_db=-3),
        source * 10 ** (3 / 20),
        rtol=1e-7,
    )


def test_noise_rms_reproducibility_and_seed():
    settings = DeviceSettings(self_noise_dbfs=-60)
    source = np.zeros(SR * 4)
    a = process_device(source, SR, settings, 42)
    b = process_device(source, SR, settings, 42)
    c = process_device(source, SR, settings, 43)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert 20 * np.log10(np.sqrt(np.mean(a.astype(float) ** 2))) == pytest.approx(
        -60, abs=0.1
    )
    assert abs(np.mean(a)) < 2e-5


def test_causal_frequency_response_attenuates_out_of_band_tones():
    time = np.arange(SR) / SR
    for kwargs, frequency in [
        ({"low_cut_hz": 1000}, 100),
        ({"high_cut_hz": 1000}, 6000),
    ]:
        signal = np.sin(2 * np.pi * frequency * time) * 0.1
        output = process(signal, **kwargs)
        assert (
            np.linalg.norm(output[SR // 2 :]) / np.linalg.norm(signal[SR // 2 :]) < 0.02
        )
        impulse = np.zeros(1024)
        impulse[500] = 1
        assert not np.any(process(impulse, **kwargs)[:500])
    passband = np.sin(2 * np.pi * 1000 * time) * 0.1
    output = process(passband, low_cut_hz=100, high_cut_hz=6000)
    assert (
        np.linalg.norm(output[SR // 2 :]) / np.linalg.norm(passband[SR // 2 :]) > 0.99
    )


def test_saturation_clipping_and_quantization_are_independently_controlled():
    samples = np.linspace(-2, 2, 10001)
    saturated = process(samples, saturation_drive_db=12)
    assert np.isfinite(saturated).all()
    np.testing.assert_allclose(saturated, -saturated[::-1], atol=1e-7)
    assert np.max(np.abs(saturated)) < 1.01
    clipped = process(samples, clip_level=0.5)
    assert np.max(clipped) == 0.5 and np.min(clipped) == -0.5
    quantized = process(samples, quantization_bits=8)
    step = 2**-7
    np.testing.assert_array_equal(quantized / step, np.rint(quantized / step))
    assert np.max(quantized) == 1 - step and np.min(quantized) == -1
    in_range = np.abs(samples) < 0.9
    assert np.max(np.abs(quantized[in_range] - samples[in_range])) <= step / 2


def test_agc_reaches_target_rms_for_quiet_and_loud_signals():
    time = np.arange(SR * 2) / SR
    for amplitude in (0.02, 0.5):
        source = amplitude * np.sin(2 * np.pi * 1000 * time)
        output = process(source, agc=True, agc_attack_ms=100, agc_release_ms=100)
        level = 20 * np.log10(np.sqrt(np.mean(output[-SR:].astype(float) ** 2)))
        assert level == pytest.approx(-20, abs=0.1)
    assert not np.any(process(np.zeros(SR), agc=True))


def test_agc_maximum_gain_and_causality():
    source = np.zeros(SR)
    source[SR // 2 :] = 1e-6
    output = process(source, agc=True, agc_max_gain_db=12)
    assert not np.any(output[: SR // 2])
    np.testing.assert_allclose(
        output[SR // 2 :], source[SR // 2 :] * 10 ** (12 / 20), rtol=1e-7
    )


def test_reference_takes_the_linear_stages_with_the_agc_gain_of_the_input():
    time = np.arange(SR * 2) / SR
    speech = 0.05 * np.sin(2 * np.pi * 200 * time)
    noise = np.random.default_rng(42).normal(0, 0.01, time.size)
    noise[SR:] *= 10
    settings = DeviceSettings(
        low_cut_hz=120, high_cut_hz=6000, sensitivity_db=-3, gain_db=6, agc=True
    )
    output, gain = process_device(speech + noise, SR, settings, 42, return_gain=True)
    voice = device_reference(speech, SR, settings, gain)
    np.testing.assert_allclose(
        voice + device_reference(noise, SR, settings, gain), output, rtol=0, atol=1e-6
    )
    # The gain follows the input, so the louder noise turns the steady tone down.
    level = [np.sqrt(np.mean(voice[a : a + SR // 2] ** 2.0)) for a in (SR // 2, SR * 3 // 2)]
    assert level[0] > 2 * level[1]


def test_overflow_and_invalid_seed_are_rejected():
    with pytest.raises(ValueError):
        process([1e308], gain_db=60)
    with pytest.raises(ValueError):
        process([1e40])
    for seed in (-1, True, 1.5):
        with pytest.raises(ValueError):
            process_device([0], SR, DeviceSettings(), seed)
