"""Opt-in late-field interpolation and spatial coherence contracts."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.fft import rfft, rfftfreq

from puresound.audio.rir.render.dynamic import _blend_weights, render_dynamic_scene
from puresound.audio.rir.render.dynamic_late import (
    complementary_bands,
    diffuse_carrier,
    render_band_compensated,
    spatial_responses,
)
from tools.benchmark_world import fixture


def test_complementary_bands_are_causal_and_reconstruct():
    response = np.zeros(4096)
    response[400] = 1
    bands = complementary_bands(response, 16000)
    np.testing.assert_allclose(sum(bands), response, atol=2e-16)
    assert all(not np.any(band[:400]) for band in bands)


def test_band_interpolation_preserves_single_response_and_reference_window():
    rng = np.random.default_rng(4)
    excitation = np.zeros((2, 4096))
    excitation[:, 100] = [1, 0.5]
    response = np.zeros(1024)
    response[300:] = rng.normal(size=724)
    output = render_band_compensated(
        excitation, np.arange(4096), [0], [response], 16000, 0.025, _blend_weights
    )
    np.testing.assert_allclose(output[0, 100:1124], response, atol=1e-14)
    np.testing.assert_allclose(output[1, :500], output[0, :500], atol=1e-14)
    assert np.max(np.abs(output[1, 500:])) < 1e-14
    np.testing.assert_allclose(output[2], output[1] * 0.5, atol=1e-14)


def test_carrier_identity_and_frequency_dependent_spatial_correlation():
    n, sr = 65536, 16000
    a = diffuse_carrier(n, sr, [1, 2, 1])
    np.testing.assert_array_equal(a, diffuse_carrier(n, sr, [1, 2, 1]))
    b = diffuse_carrier(n, sr, [1.02, 2, 1])
    c = diffuse_carrier(n, sr, [1.5, 2, 1])
    frequency = rfftfreq(n, 1 / sr)

    def coherence(x, low, high):
        mask = (frequency > low) & (frequency < high)
        aa, xx = rfft(a)[mask], rfft(x)[mask]
        return np.real(np.vdot(aa, xx)) / np.sqrt(
            np.vdot(aa, aa).real * np.vdot(xx, xx).real
        )

    assert coherence(b, 125, 500) > 0.97
    assert coherence(b, 4000, 7000) < coherence(b, 125, 500) - 0.3
    assert abs(coherence(c, 1000, 7000)) < 0.1
    assert np.corrcoef(a, b)[0, 1] > np.corrcoef(a, c)[0, 1]


def test_spatial_envelopes_preserve_energy_silence_and_onset():
    n = 4096
    response = np.zeros(n)
    response[400:] = np.random.default_rng(4).normal(size=n - 400) * np.exp(
        -np.arange(n - 400) / 500
    )
    poses = np.array([[1, 2, 1, 0, 0], [1, 2, 1, 0, 0]])
    outputs = spatial_responses(
        [response, response],
        poses,
        16000,
        sound_speed=343,
        seed=4,
        directivity="speech_human",
    )
    np.testing.assert_array_equal(outputs[0], outputs[1])
    assert not np.any(outputs[0][:400])
    assert np.dot(outputs[0], outputs[0]) == pytest.approx(
        np.dot(response, response), rel=1e-12
    )
    silent = spatial_responses(
        [np.zeros(n)],
        poses[:1],
        16000,
        sound_speed=343,
        seed=4,
        directivity="omnidirectional",
    )
    assert not np.any(silent)


@pytest.mark.parametrize("band,spatial", [(True, False), (False, True), (True, True)])
def test_v2_late_options_are_deterministic_and_keep_full_reference(band, spatial):
    spec, assets = fixture("static", "v2")
    spec = replace(
        spec,
        reference_rir="full",
        render_settings=replace(
            spec.render_settings,
            band_energy_compensation=band,
            spatial_late_correlation=spatial,
        ),
    )
    a = render_dynamic_scene(spec, assets)
    b = render_dynamic_scene(spec, assets)
    np.testing.assert_array_equal(a.mixture, b.mixture)
    np.testing.assert_array_equal(a.mixture, a.references["target"])
    assert np.isfinite(a.mixture).all()


def test_band_compensation_keeps_low_and_high_energy_during_spectral_change():
    sr, n = 16000, 8192
    time = np.arange(n) / sr
    low = np.sin(2 * np.pi * 100 * time) * np.hanning(n)
    high = np.sin(2 * np.pi * 4000 * time) * np.hanning(n)
    responses = [low + 0.1 * high, 0.1 * low + high]
    excitation = np.zeros((2, n * 2))
    excitation[:, 0] = 1
    output = render_band_compensated(
        excitation,
        np.full(n * 2, 0.5),
        np.array([0, 1]),
        responses,
        sr,
        None,
        _blend_weights,
    )[0]
    frequency = rfftfreq(n * 2, 1 / sr)
    for mask in (frequency < 200, frequency > 3000):
        target = sum(np.sum(np.abs(rfft(r, n * 2)[mask]) ** 2) for r in responses) / 2
        measured = np.sum(np.abs(rfft(output)[mask]) ** 2)
        assert measured == pytest.approx(target, rel=1e-3)


def test_colocated_sources_share_the_same_spatial_tail():
    spec, assets = fixture("static", "v2")
    source = spec.sources[0]
    second = replace(source, source_id="second")
    transducer = replace(spec.room.sources[0], directivity_id="omnidirectional")
    spec = replace(
        spec,
        sources=(source, second),
        room=replace(
            spec.room, sources=[transducer, replace(transducer, transducer_id="second")]
        ),
        render_settings=replace(spec.render_settings, spatial_late_correlation=True),
    )
    result = render_dynamic_scene(spec, assets)
    np.testing.assert_array_equal(
        result.stems[source.source_id], result.stems["second"]
    )


def test_legacy_ignores_opt_in_v2_settings():
    spec, assets = fixture("static", "legacy")
    original = render_dynamic_scene(spec, assets)
    configured = replace(
        spec,
        render_settings=replace(
            spec.render_settings,
            band_energy_compensation=True,
            spatial_late_correlation=True,
        ),
    )
    result = render_dynamic_scene(configured, assets)
    for name, samples in original.audio().items():
        np.testing.assert_array_equal(samples, result.audio()[name])


def test_spatial_carrier_changes_continuously_with_pose():
    params = dict(length=8192, sample_rate=16000, directivity="speech_human")
    base = diffuse_carrier(position=[1, 2, 1], orientation=[0, 0, 0], **params)
    moved = diffuse_carrier(
        position=[1.000001, 2, 1], orientation=[0.0001, 0, 0], **params
    )
    assert np.linalg.norm(moved - base) / np.linalg.norm(base) < 1e-3


def test_moving_spatial_band_render_is_finite_and_preserves_full_reference():
    spec, assets = fixture("approach", "v2")
    spec = replace(
        spec,
        reference_rir="full",
        render_settings=replace(
            spec.render_settings,
            band_energy_compensation=True,
            spatial_late_correlation=True,
        ),
    )
    result = render_dynamic_scene(spec, assets)
    assert all(np.isfinite(samples).all() for samples in result.audio().values())
    for source in spec.sources:
        np.testing.assert_array_equal(
            result.stems[source.source_id], result.reference_stems[source.source_id]
        )
