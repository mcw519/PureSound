"""Opt-in band interpolation and shared isotropic dynamic late fields.

The spatial model uses finite plane-wave quadrature. It is a statistical
approximation of a diffuse field, with envelopes calibrated to the existing
PathEvent/FDN coupling at each pose.
"""

import numpy as np
from scipy.fft import irfft, rfftfreq
from scipy.signal import butter, fftconvolve, sosfilt

from puresound.audio.rir.path_events.directivity import (
    FREQUENCY_DEPENDENT_DIRECTIVITIES,
    directivity_band_gain,
    directivity_pressure_gain,
)
from puresound.audio.rir.render.spatial_late_field import (
    _causal_rms_envelope,
    fibonacci_sphere_directions,
)


BAND_INTERPOLATION_POLICY = "puresound.dynamic_late.band_energy.v1"
SPATIAL_CORRELATION_POLICY = "puresound.dynamic_late.plane_waves.v3"


def complementary_bands(response, sample_rate):
    """Split into causal bands whose sum reconstructs the original response."""
    response = np.asarray(response, dtype=np.float64)
    previous = np.zeros_like(response)
    bands = []
    for edge in (176.7767, 353.5534, 707.1068, 1414.2136, 2828.4271, 5656.8542):
        if edge >= sample_rate / 2:
            break
        low = sosfilt(butter(2, edge, fs=sample_rate, output="sos"), response)
        bands.append(low - previous)
        previous = low
    bands.append(response - previous)
    return bands


def diffuse_carrier(
    length,
    sample_rate,
    position,
    *,
    sound_speed=343.0,
    seed=0,
    orientation=(0, 0, 0),
    directivity="omnidirectional",
    receiver=None,
    receiver_pattern="omnidirectional",
    with_pressure=False,
    transport_m=None,
):
    """Sample shared plane-wave noise at a source pose.

    Isotropic spatial coherence tends to sin(k d)/(k d). The same room seed,
    position and orientation produce the same carrier without source IDs.
    Directional sources weight the same waves through their departure pattern.
    """
    frequencies = rfftfreq(length, 1 / sample_rate)
    rng = np.random.default_rng(seed)
    directions = fibonacci_sphere_directions(128, seed=seed)
    spectrum = np.zeros(len(frequencies), dtype=np.complex128)
    pressure = np.zeros_like(spectrum) if with_pressure else None
    # An independent permutation avoids pairing each departure with the
    # same arrival direction. Keep the random spectra common to all sensors.
    arrivals = directions.copy()
    np.random.default_rng(seed).shuffle(arrivals)
    if receiver is not None and transport_m is None:
        transport_m = np.linalg.norm(np.subtract(receiver[:3], position))
    for direction, arrival in zip(directions, arrivals):
        noise = rng.standard_normal(len(frequencies)) + 1j * rng.standard_normal(
            len(frequencies)
        )
        if directivity in FREQUENCY_DEPENDENT_DIRECTIVITIES:
            pattern = directivity_band_gain(directivity, orientation, direction)
            gain = np.interp(frequencies, pattern.frequencies_hz, pattern.magnitude)
        else:
            gain = directivity_pressure_gain(directivity, orientation, direction)
        distance = np.dot(direction, position)
        sensitivity = 1.0
        if receiver is not None:
            # Direct transport subsequently delays the entire response.
            # Remove that delay from the carrier only, keeping the causal envelope.
            distance += np.dot(arrival, receiver[:3]) - transport_m
            sensitivity = directivity_pressure_gain(
                receiver_pattern, (*receiver[3:5], 0), -arrival
            )
        phase = np.exp(-2j * np.pi * frequencies * distance / sound_speed)
        wave = noise * gain * phase
        if with_pressure:
            pressure += wave
        spectrum += wave * sensitivity

    def waveform(values):
        values /= np.sqrt(len(directions))
        values[0] = values[0].real
        if length % 2 == 0:
            values[-1] = values[-1].real
        return irfft(values, length)

    if with_pressure:
        return waveform(spectrum), waveform(pressure)
    return waveform(spectrum)


def spatial_responses(
    responses,
    poses,
    sample_rate,
    *,
    sound_speed,
    seed,
    directivity,
    receivers=None,
    receiver_pattern="omnidirectional",
    return_pressure=False,
    transport_distances=None,
):
    """Use one room field with causal per-band envelopes and target energies."""
    output, references = [], []
    for i, (response, pose) in enumerate(zip(responses, poses)):
        carrier, pressure = diffuse_carrier(
            len(response),
            sample_rate,
            pose[:3],
            sound_speed=sound_speed,
            seed=seed,
            orientation=(*pose[3:5], 0),
            directivity=directivity,
            receiver=None if receivers is None else receivers[i],
            receiver_pattern=receiver_pattern,
            with_pressure=True,
            transport_m=None if transport_distances is None else transport_distances[i],
        )
        target_bands = complementary_bands(response, sample_rate)
        noise_bands = complementary_bands(carrier, sample_rate)
        reference_bands = complementary_bands(pressure, sample_rate)
        mixed = np.zeros_like(response)
        reference = np.zeros_like(response)
        window = max(1, int(round(sample_rate * 0.01)))
        for target, noise, omni in zip(target_bands, noise_bands, reference_bands):
            energy = np.dot(target, target)
            if energy <= np.finfo(float).tiny:
                continue
            envelope = _causal_rms_envelope(target, window)
            shaped = omni * envelope
            realized = np.dot(shaped, shaped)
            if realized > np.finfo(float).tiny:
                scale = np.sqrt(energy / realized)
                mixed += noise * envelope * scale
                reference += shaped * scale
        # Preserve the FDN's causal onset despite independent diffuse carriers.
        onset = np.flatnonzero(np.abs(response) > np.max(np.abs(response)) * 1e-12)
        if onset.size:
            mixed[: onset[0]] = 0
            reference[: onset[0]] = 0
        energy = np.dot(response, response)
        realized = np.dot(reference, reference)
        if realized > np.finfo(float).tiny:
            mixed *= np.sqrt(energy / realized)
            reference *= np.sqrt(energy / realized)
        output.append(mixed)
        references.append(reference)
    return (output, references) if return_pressure else output


def render_band_compensated(
    excitation,
    positions,
    knots,
    responses,
    sample_rate,
    window,
    blend_weights,
    pressure=None,
    *,
    reference_kernel=None,
):
    """Interpolate each causal band with its own energy and cross inner product."""
    length = excitation.shape[-1]
    split = [complementary_bands(response, sample_rate) for response in responses]
    out = np.zeros((3, length))
    refs = (
        split
        if pressure is None
        else [complementary_bands(r, sample_rate) for r in pressure]
    )
    for responses_in_band, omni in zip(zip(*split), zip(*refs)):
        shares = blend_weights(positions, knots, omni)
        for response, (support, share) in zip(responses_in_band, shares):
            if not np.any(share):
                continue
            drives = np.zeros_like(excitation)
            drives[:, support] = excitation[:, support] * share[None, :]
            out[0] += fftconvolve(drives[0], response)[:length]
            kept = _reference(response, sample_rate, window, reference_kernel)
            if kept.size:
                out[1] += fftconvolve(drives[0], kept)[:length]
                out[2] += fftconvolve(drives[1], kept)[:length]
    return out


def _active_drive(excitation, support, share):
    """Trim leading and trailing silence within the emission support slice."""
    drives = excitation[:, support] * share
    nonzero = np.nonzero(np.any(drives, axis=0))[0]
    if not nonzero.size:
        return 0, drives[:, :0]
    start, end = nonzero[0], nonzero[-1] + 1
    return int(support.start + start), drives[:, start:end]


def _reference(kernel, sample_rate, window, reference_kernel):
    if window is None:
        return kernel
    if reference_kernel is not None:
        return reference_kernel(kernel)
    return kernel[:round(window * sample_rate)]


def _projected_convolutions(drives, response, length, sample_rate, window, compensate, reference_kernel):
    kernels = complementary_bands(response, sample_rate) if compensate else [response]
    for (start, drive), kernel in zip(drives, kernels):
        if not drive.size:
            continue
        end = min(length, start + len(kernel) + drive.shape[1] - 1)
        full = fftconvolve(drive[0], kernel)[: end - start]
        kept = _reference(kernel, sample_rate, window, reference_kernel)
        ref = (
            full if window is None else fftconvolve(drive[0], kept) if kept.size else ()
        )
        near = fftconvolve(drive[1], kept) if kept.size and np.any(drive[1]) else ()
        yield start, (full, ref, near)


def render_moving_spatial_late(
    excitation,
    emission_positions,
    emission_knots,
    responses,
    source_poses,
    receive_knots,
    receive_poses,
    direct_receivers,
    *,
    sample_rate,
    sound_speed,
    seed,
    source_pattern,
    receiver_pattern,
    window,
    compensate,
    blend_weights,
    reference_kernel=None,
):
    """Convolve at emission knots and project that sound at reception knots.

    The calibrated pressure, emission weights and transport delay of a term
    are invariant across listening poses. The receiving aperture multiplies
    the output, so movement also affects sound emitted before it began.
    Keep at most two adjacent projections in memory per source pose.
    """
    length = excitation.shape[-1]
    output = np.zeros((3, length))
    transport_distances = np.linalg.norm(
        source_poses[:, :3] - direct_receivers[:, :3], axis=1
    )
    kwargs = dict(
        sound_speed=sound_speed,
        seed=seed,
        directivity=source_pattern,
        receiver_pattern=receiver_pattern,
        return_pressure=True,
    )
    # Emission blending uses an omni reference at the direct reception poses.
    _, anchor_pressure = spatial_responses(
        responses,
        source_poses,
        sample_rate,
        sound_speed=sound_speed,
        seed=seed,
        directivity=source_pattern,
        receivers=direct_receivers,
        return_pressure=True,
    )
    bands = (
        list(zip(*(complementary_bands(r, sample_rate) for r in anchor_pressure)))
        if compensate
        else [anchor_pressure]
    )
    emission_shares = [
        blend_weights(emission_positions, emission_knots, band) for band in bands
    ]
    for i, (pose, response) in enumerate(zip(source_poses, responses)):
        drives = [_active_drive(excitation, *shares[i]) for shares in emission_shares]
        if not np.any(response) or not any(drive.size for _, drive in drives):
            continue
        begin = min(start for start, drive in drives if drive.size)
        end = min(
            length,
            max(
                start + drive.shape[1] + response.size - 1
                for start, drive in drives
                if drive.size
            ),
        )
        first = max(0, np.searchsorted(receive_knots, begin, side="right") - 1)
        last = min(len(receive_knots) - 1, np.searchsorted(receive_knots, end - 1))
        previous = None
        for index in range(first, last + 1):
            if np.array_equal(receive_poses[index], direct_receivers[i]):
                omni = anchor_pressure[i]
                if receiver_pattern == "omnidirectional":
                    projected = omni
                else:
                    projected = spatial_responses(
                        [response],
                        [pose],
                        sample_rate,
                        receivers=receive_poses[index : index + 1],
                        transport_distances=transport_distances[i : i + 1],
                        **kwargs,
                    )[0][0]
            else:
                projected_list, omni_list = spatial_responses(
                    [response],
                    [pose],
                    sample_rate,
                    receivers=receive_poses[index : index + 1],
                    transport_distances=transport_distances[i : i + 1],
                    **kwargs,
                )
                projected, omni = projected_list[0], omni_list[0]
            current = list(
                _projected_convolutions(
                    drives,
                    projected,
                    end,
                    sample_rate,
                    window,
                    compensate,
                    reference_kernel,
                )
            )
            split = int(np.ceil(receive_knots[index]))
            if previous is None:
                stop = min(end, split)
                _accumulate_projection(output, current, begin, stop)
            else:
                start = max(begin, int(np.ceil(receive_knots[index - 1])))
                stop = min(end, split)
                if stop > start:
                    samples = np.arange(start, stop)
                    shares = blend_weights(
                        samples,
                        receive_knots[index - 1 : index + 1],
                        [previous[1], omni],
                    )
                    for projection, (support, weight) in zip(
                        (previous[0], current), shares
                    ):
                        _accumulate_projection(
                            output,
                            projection,
                            start + support.start,
                            start + support.stop,
                            weight,
                        )
            previous = current, omni
        _accumulate_projection(output, previous[0], max(begin, split), end)
    return output


def _accumulate_projection(out, convolutions, start, stop, weights=1.0):
    """Accumulate the intersection of each cropped convolution and aperture."""
    for offset, channels in convolutions:
        first = max(offset, start)
        for target, samples in zip(out, channels):
            last = min(offset + len(samples), stop)
            if first >= last:
                continue
            gain = (
                weights
                if np.isscalar(weights)
                else weights[first - start : last - start]
            )
            target[first:last] += samples[first - offset : last - offset] * gain
