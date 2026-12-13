"""Causal receiver electronics with reproducible full-scale noise."""

import numpy as np
from scipy.signal import butter, sosfilt

from puresound.audio.rir.scene.device import DeviceSettings


DEVICE_PROCESSING_POLICY = "puresound.device.causal_mono.v1"
DEVICE_REFERENCE_POLICY = "puresound.device_linear_reference.v2"


def _agc_gain(samples, sample_rate, settings):
    attack = np.exp(-1 / (sample_rate * settings.agc_attack_ms / 1000))
    release = np.exp(-1 / (sample_rate * settings.agc_release_ms / 1000))
    target = 10 ** (settings.agc_target_dbfs / 20)
    maximum = 10 ** (settings.agc_max_gain_db / 20)
    envelope = 0.0
    gain = np.empty_like(samples)
    for index, sample in enumerate(samples):
        power = sample * sample
        coefficient = attack if power > envelope else release
        envelope = coefficient * envelope + (1 - coefficient) * power
        gain[index] = np.clip(target / max(np.sqrt(envelope), 1e-12), 0.001, maximum)
    return gain


def _filter(samples, sample_rate, settings):
    for cutoff, kind in (
        (settings.low_cut_hz, "highpass"),
        (settings.high_cut_hz, "lowpass"),
    ):
        if cutoff:
            samples = sosfilt(
                butter(2, cutoff, fs=sample_rate, btype=kind, output="sos"), samples
            )
    return samples


def process_device(samples, sample_rate, settings, seed, return_gain=False):
    """Apply filters, self-noise, sensitivity/gain, AGC, tanh, clip and ADC.

    Inputs are finite mono normalized audio. Output keeps the input length and
    is float32. Filters start from rest. The entire call is one device stream.
    Noise is Gaussian with the specified RMS in expectation. Its seed changes
    only noise. Cutoffs must be below Nyquist for the supplied sample rate.
    With ``return_gain`` the call also returns the gain applied after the
    filters: sensitivity and gain, times the AGC gain of each sample.
    """
    if type(sample_rate) is not int or not 1000 <= sample_rate <= 384000:
        raise ValueError("sample rate must be an integer in [1000, 384000]")
    if not isinstance(settings, DeviceSettings):
        raise ValueError("settings must be DeviceSettings")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    source = np.asarray(samples)
    if (
        source.ndim != 1
        or source.dtype.kind not in "fiu"
        or not np.isfinite(source).all()
    ):
        raise ValueError("device input must be finite real mono audio")
    for cutoff in (settings.low_cut_hz, settings.high_cut_hz):
        if cutoff >= sample_rate / 2:
            raise ValueError("device cutoffs must be below Nyquist")
    output = source.astype(np.float64, copy=True)
    gain = 10 ** ((settings.sensitivity_db + settings.gain_db) / 20)
    if not output.size:
        output = output.astype(np.float32)
        return (output, gain) if return_gain else output
    try:
        with np.errstate(over="raise", invalid="raise"):
            output = _filter(output, sample_rate, settings)
            if settings.self_noise_dbfs is not None:
                output += np.random.default_rng(seed).normal(
                    0, 10 ** (settings.self_noise_dbfs / 20), output.size
                )
            output *= gain
            if settings.agc:
                agc = _agc_gain(output, sample_rate, settings)
                output *= agc
                gain = gain * agc
            if settings.saturation_drive_db is not None:
                drive = 10 ** (settings.saturation_drive_db / 20)
                output = np.tanh(output * drive) / np.tanh(drive)
            if settings.clip_level is not None:
                output = np.clip(output, -settings.clip_level, settings.clip_level)
            if settings.quantization_bits is not None:
                step = 2.0 ** (1 - settings.quantization_bits)
                output = np.clip(
                    np.rint(np.clip(output, -1, 1) / step) * step, -1, 1 - step
                )
            if not np.isfinite(output).all() or np.any(
                np.abs(output) > np.finfo(np.float32).max
            ):
                raise ValueError("device output exceeds finite float32 range")
    except FloatingPointError as error:
        raise ValueError("device processing overflow") from error
    output = output.astype(np.float32)
    return (output, gain) if return_gain else output


def device_reference(samples, sample_rate, settings, gain):
    """A signal the device input contains, such as a talker reference, through
    the linear stages only: the filters, then ``gain`` from ``process_device``.
    Self-noise, saturation, clipping and quantization are not applied. Returns
    float32 of the same length."""
    filtered = _filter(np.asarray(samples, dtype=np.float64), sample_rate, settings)
    return (filtered * gain).astype(np.float32)
