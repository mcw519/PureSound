import cmath
import json
import math

import numpy as np
import pytest

from puresound.audio.rir.path_events import locally_reacting_reflection_coefficient
from puresound.audio.rir.physics.impedance import admittance
from puresound.audio.rir.physics.impedance.admittance import (
    DigitalBoundaryReflectionFilter,
    FirstOrderRelaxationAdmittance,
    PassiveMultiPoleAdmittance,
    PassiveResonantAdmittance,
    characteristic_impedance_pa_s_m,
    digital_locally_reacting_reflection_filter,
    digital_normalized_admittance_filter,
    first_order_reflection_polynomials,
    impedance_from_absorption_and_phase,
    impedance_from_normal_incidence_reflection,
    normal_incidence_absorption_coefficient,
    normal_incidence_reflection_coefficient,
)


AIR_DENSITY = 1.204
SOUND_SPEED = 343.0


@pytest.mark.parametrize("cosine", [1.0, 0.37, 1e-16, 1e-310])
def test_passive_reflection_at_grazing_incidence(cosine):
    for ratio in (0j, 1j, -2j, 1.0, 0.5 + 0.25j):
        gamma = locally_reacting_reflection_coefficient(cosine * ratio, cosine)
        assert gamma == pytest.approx((1 - ratio) / (1 + ratio), abs=1e-12)
        assert 1 - abs(gamma)**2 == pytest.approx(
            4 * ratio.real / abs(1 + ratio)**2, abs=1e-12
        )


def test_extreme_finite_impedance_and_admittance_remain_bounded():
    load = complex(1e308, 1e308)
    assert locally_reacting_reflection_coefficient(load, 1.0) == pytest.approx(-1)
    assert normal_incidence_reflection_coefficient(load, AIR_DENSITY, SOUND_SPEED) == pytest.approx(1)
    with pytest.raises(ValueError, match="denominator"):
        locally_reacting_reflection_coefficient(-0.5, 0.5)


def test_first_order_batch_polynomials_match_scalar_at_normal_and_grazing_angles():
    angles = np.array([1.0, 0.5, 1e-7])
    for model in (
        FirstOrderRelaxationAdmittance(0.0, 0.0, 1000.0),
        FirstOrderRelaxationAdmittance(0.2, -0.1, 1000.0),
        FirstOrderRelaxationAdmittance(0.1, 0.2, 1000.0),
    ):
        expected = [digital_locally_reacting_reflection_filter(model, angle, 16000) for angle in angles]
        b, a = first_order_reflection_polynomials(model, angles, np.asarray(16000.0))
        assert b.tobytes() == np.asarray([response.numerator for response in expected]).tobytes()
        assert a.tobytes() == np.asarray([response.denominator for response in expected]).tobytes()
        assert all(
            not values.flags.writeable
            for values in admittance._reflection_admittance_coefficients(model, 16000.0)
        )


def test_normal_incidence_conversions_round_trip_and_bound_the_boundary():
    z0 = characteristic_impedance_pa_s_m(AIR_DENSITY, SOUND_SPEED)
    assert z0 == pytest.approx(AIR_DENSITY * SOUND_SPEED)
    # A matched surface reflects nothing and absorbs everything.
    assert normal_incidence_reflection_coefficient(
        z0, AIR_DENSITY, SOUND_SPEED
    ) == pytest.approx(0.0j)
    assert normal_incidence_absorption_coefficient(
        z0, AIR_DENSITY, SOUND_SPEED
    ) == pytest.approx(1.0)

    expected_reflection = 0.62 * cmath.exp(0.73j)
    impedance = impedance_from_normal_incidence_reflection(
        expected_reflection, AIR_DENSITY, SOUND_SPEED
    )
    assert impedance.real > 0.0
    assert normal_incidence_reflection_coefficient(
        impedance, AIR_DENSITY, SOUND_SPEED
    ) == pytest.approx(expected_reflection)
    assert normal_incidence_absorption_coefficient(
        impedance, AIR_DENSITY, SOUND_SPEED
    ) == pytest.approx(1.0 - abs(expected_reflection) ** 2)

    # Rigid and pressure-release limits; active surfaces are refused.
    assert normal_incidence_reflection_coefficient(
        float("inf"), AIR_DENSITY, SOUND_SPEED
    ) == pytest.approx(1.0 + 0.0j)
    assert normal_incidence_reflection_coefficient(
        0.0, AIR_DENSITY, SOUND_SPEED
    ) == pytest.approx(-1.0 + 0.0j)
    with pytest.raises(ValueError, match="negative real"):
        normal_incidence_reflection_coefficient(
            complex(-1.0, 4.0), AIR_DENSITY, SOUND_SPEED
        )
    with pytest.raises(ValueError, match="magnitude"):
        impedance_from_normal_incidence_reflection(1.01, AIR_DENSITY, SOUND_SPEED)


def test_absorption_does_not_determine_reflection_phase_or_impedance():
    absorption = 0.35
    phases = (0.0, 0.8)
    impedances = [
        impedance_from_absorption_and_phase(
            absorption,
            phase,
            AIR_DENSITY,
            SOUND_SPEED,
        )
        for phase in phases
    ]

    assert impedances[0] != pytest.approx(impedances[1])
    assert impedances[0].imag == pytest.approx(0.0)
    assert impedances[1].imag != pytest.approx(0.0)
    for phase, impedance in zip(phases, impedances):
        reflection = normal_incidence_reflection_coefficient(
            impedance,
            AIR_DENSITY,
            SOUND_SPEED,
        )
        assert abs(reflection) == pytest.approx(math.sqrt(1.0 - absorption))
        assert cmath.phase(reflection) == pytest.approx(phase)
        assert normal_incidence_absorption_coefficient(
            impedance,
            AIR_DENSITY,
            SOUND_SPEED,
        ) == pytest.approx(absorption)


def test_relaxation_admittance_is_passive_and_its_digital_filter_matches_the_analog_band():
    model = FirstOrderRelaxationAdmittance(
        normalized_admittance_infinite=0.2,
        normalized_admittance_relaxation=0.6,
        relaxation_frequency_hz=120.0,
    )

    assert model.normalized_admittance(0.0) == pytest.approx(0.8 + 0.0j)
    assert model.normalized_admittance(1e12) == pytest.approx(
        0.2 + 0.0j,
        abs=1e-9,
    )
    for frequency_hz in np.linspace(0.0, 2000.0, 1001):
        impedance = model.surface_impedance_pa_s_m(
            frequency_hz,
            AIR_DENSITY,
            SOUND_SPEED,
        )
        reflection = model.reflection_coefficient(frequency_hz)
        assert impedance.real >= 0.0
        assert abs(reflection) <= 1.0 + 1e-12
        assert 0.0 <= model.absorption_coefficient(frequency_hz) <= 1.0
    # A negative relaxation term is allowed while the zero-frequency
    # admittance stays non-negative.
    compliant = FirstOrderRelaxationAdmittance(0.2, -0.15, 100.0)
    assert compliant.normalized_admittance_zero == pytest.approx(0.05)

    sample_rate_hz = 16000
    num_samples = sample_rate_hz
    model = FirstOrderRelaxationAdmittance(
        normalized_admittance_infinite=0.18,
        normalized_admittance_relaxation=0.55,
        relaxation_frequency_hz=110.0,
    )
    impulse = model.reflection_impulse_response(sample_rate_hz, num_samples)
    spectrum = np.fft.rfft(impulse)
    frequencies_hz = np.fft.rfftfreq(num_samples, 1.0 / sample_rate_hz)

    assert np.all(np.isfinite(impulse))
    for frequency_hz in (0.0, 40.0, 110.0, 300.0):
        index = int(np.argmin(np.abs(frequencies_hz - frequency_hz)))
        discrete = model.digital_reflection_coefficient(
            frequency_hz,
            sample_rate_hz,
        )
        analog = model.reflection_coefficient(frequency_hz)
        assert spectrum[index] == pytest.approx(discrete, abs=1e-10)
        assert discrete == pytest.approx(analog, abs=0.003)

    numerator, denominator = model.digital_reflection_filter(sample_rate_hz)
    pole = -denominator[1]
    assert abs(pole) < 1.0
    assert numerator != denominator


def test_multi_pole_admittance_is_passive_and_has_expected_endpoints():
    model = PassiveMultiPoleAdmittance(
        normalized_admittance_static=0.02,
        pole_frequencies_hz=(80.0, 400.0),
        normalized_admittance_lowpass=(0.10, 0.03),
        normalized_admittance_highpass=(0.40, 0.70),
    )

    assert model.normalized_admittance(0.0) == pytest.approx(0.15 + 0.0j)
    assert model.normalized_admittance(1e12) == pytest.approx(
        1.12 + 0.0j,
        abs=1e-8,
    )
    assert model.normalized_admittance_zero == pytest.approx(0.15)
    assert model.normalized_admittance_infinite == pytest.approx(1.12)
    for frequency_hz in np.linspace(0.0, 4000.0, 2001):
        admittance = model.normalized_admittance(frequency_hz)
        reflection = model.reflection_coefficient(frequency_hz)
        assert admittance.real >= 0.0
        assert abs(reflection) <= 1.0 + 1e-12
    assert len(model.digital_lowpass_coefficients(16000.0)) == 2
    assert model.metadata()["passive"] is True


def test_resonant_admittance_is_passive_and_bilinear_sections_are_stable():
    model = PassiveResonantAdmittance(
        normalized_admittance_static=0.03,
        resonance_frequencies_hz=(1600.0,),
        quality_factors=(12.0,),
        peak_normalized_admittances=(7.5,),
    )

    assert model.normalized_admittance(0.0) == pytest.approx(0.03 + 0.0j)
    assert model.normalized_admittance(1600.0).real == pytest.approx(7.53)
    assert model.normalized_admittance(1600.0).imag == pytest.approx(0.0)
    assert model.maximum_normalized_admittance_bound == pytest.approx(7.53)
    for frequency_hz in np.linspace(1.0, 6000.0, 3001):
        admittance = model.normalized_admittance(frequency_hz)
        assert admittance.real >= -1e-12
        assert abs(model.reflection_coefficient(frequency_hz)) <= 1.0 + 1e-12

    sample_rate_hz = 192000.0
    for frequency_hz in (500.0, 1600.0, 2500.0):
        assert model.digital_normalized_admittance(
            frequency_hz,
            sample_rate_hz,
        ) == pytest.approx(
            model.normalized_admittance(frequency_hz),
            abs=0.01,
        )
    _, _, _, a1, a2 = model.digital_biquad_coefficients(sample_rate_hz)[0]
    assert np.max(np.abs(np.roots((1.0, a1, a2)))) < 1.0
    assert model.metadata()["analog_branch"] == "series_r_l_c"


@pytest.mark.parametrize(
    "build,match",
    [
        (lambda: FirstOrderRelaxationAdmittance(-0.1, 0.2, 100.0), "cannot be negative"),
        (lambda: FirstOrderRelaxationAdmittance(0.1, -0.2, 100.0), "zero-frequency"),
        (lambda: FirstOrderRelaxationAdmittance(0.1, 0.2, 0.0), "must be positive"),
        (lambda: PassiveMultiPoleAdmittance(0.1, (), (), ()), "at least one pole"),
        (lambda: PassiveMultiPoleAdmittance(0.1, (100.0,), (), (0.2,)), "lengths"),
        (
            lambda: PassiveMultiPoleAdmittance(0.1, (200.0, 100.0), (0.0, 0.0), (0.2, 0.2)),
            "strictly increasing",
        ),
        (lambda: PassiveMultiPoleAdmittance(0.1, (100.0,), (-0.1,), (0.2,)), "non-negative"),
        (lambda: PassiveResonantAdmittance(0.0, (), (), ()), "at least one branch"),
        (lambda: PassiveResonantAdmittance(0.0, (1000.0,), (), (1.0,)), "lengths"),
        (lambda: PassiveResonantAdmittance(0.0, (1000.0,), (0.0,), (1.0,)), "quality factors"),
        (lambda: PassiveResonantAdmittance(0.0, (1000.0,), (10.0,), (-1.0,)), "non-negative"),
    ],
)
def test_admittance_models_reject_non_passive_or_invalid_parameters(build, match):
    with pytest.raises(ValueError, match=match):
        build()


@pytest.mark.parametrize(
    "model,sample_rate_hz,frequencies_hz",
    [
        (
            FirstOrderRelaxationAdmittance(0.18, 0.55, 110.0),
            16000.0,
            (0.0, 40.0, 110.0, 300.0, 1000.0),
        ),
        (
            PassiveMultiPoleAdmittance(
                normalized_admittance_static=0.02,
                pole_frequencies_hz=(80.0, 400.0),
                normalized_admittance_lowpass=(0.10, 0.03),
                normalized_admittance_highpass=(0.40, 0.70),
            ),
            16000.0,
            (0.0, 80.0, 240.0, 1000.0, 3000.0),
        ),
        (
            PassiveResonantAdmittance(
                normalized_admittance_static=0.03,
                resonance_frequencies_hz=(1600.0,),
                quality_factors=(12.0,),
                peak_normalized_admittances=(7.5,),
            ),
            192000.0,
            (0.0, 500.0, 1600.0, 2500.0, 6000.0),
        ),
    ],
)
def test_angle_reflection_filter_is_causal_stable_and_bounded_real(
    model,
    sample_rate_hz,
    frequencies_hz,
):
    incidence_cosine = 0.37
    admittance_numerator, admittance_denominator = (
        digital_normalized_admittance_filter(model, sample_rate_hz)
    )
    reflection_filter = digital_locally_reacting_reflection_filter(
        model,
        incidence_cosine,
        sample_rate_hz,
    )

    assert reflection_filter.maximum_pole_magnitude < 1.0
    assert reflection_filter.to_dict()["passive_by_construction"] is True
    for frequency_hz in frequencies_hz:
        delay = np.exp(-2j * np.pi * frequency_hz / sample_rate_hz)
        digital_admittance = (
            sum(
                value * delay**index
                for index, value in enumerate(admittance_numerator)
            )
            / sum(
                value * delay**index
                for index, value in enumerate(admittance_denominator)
            )
        )
        expected = (
            incidence_cosine - digital_admittance
        ) / (
            incidence_cosine + digital_admittance
        )
        actual = reflection_filter.frequency_response(frequency_hz)

        assert actual == pytest.approx(expected, abs=1e-11)
        assert abs(actual) <= 1.0 + 1e-10

    sweep = np.linspace(0.0, 0.5 * sample_rate_hz, 2049)
    assert max(
        abs(reflection_filter.frequency_response(float(frequency)))
        for frequency in sweep
    ) <= 1.0 + 1e-10


def test_angle_reflection_filter_impulse_matches_its_transfer_function():
    sample_rate_hz = 16000.0
    num_samples = 16384
    model = FirstOrderRelaxationAdmittance(
        normalized_admittance_infinite=0.18,
        normalized_admittance_relaxation=0.55,
        relaxation_frequency_hz=110.0,
    )
    reflection_filter = digital_locally_reacting_reflection_filter(
        model,
        0.42,
        sample_rate_hz,
    )
    restored = DigitalBoundaryReflectionFilter.from_dict(
        json.loads(json.dumps(reflection_filter.to_dict()))
    )
    impulse = reflection_filter.impulse_response(num_samples)
    spectrum = np.fft.rfft(impulse)
    frequencies = np.fft.rfftfreq(num_samples, 1.0 / sample_rate_hz)

    assert np.all(np.isfinite(impulse))
    assert np.count_nonzero(impulse[:1]) == 1
    assert restored.to_dict() == reflection_filter.to_dict()
    for frequency_hz in (0.0, 40.0, 110.0, 300.0):
        index = int(np.argmin(np.abs(frequencies - frequency_hz)))
        assert spectrum[index] == pytest.approx(
            reflection_filter.frequency_response(float(frequencies[index])),
            abs=1e-10,
        )


@pytest.mark.parametrize("rate", [16000.0, 48000.0])
def test_relaxation_exact_warp_and_digital_endpoints(rate):
    model = PassiveMultiPoleAdmittance(
        normalized_admittance_static=0.03,
        pole_frequencies_hz=(0.06 * rate, 0.35 * rate),
        normalized_admittance_lowpass=(0.6, 0.05),
        normalized_admittance_highpass=(0.2, 0.8),
    )
    b, a = digital_normalized_admittance_filter(model, rate)
    for ratio in (0, 0.06, 0.25, 0.35, 0.49, 0.5):
        delay = cmath.exp(-2j * math.pi * ratio)
        actual = np.polynomial.polynomial.polyval(
            delay, b
        ) / np.polynomial.polynomial.polyval(delay, a)
        expected = (
            model.normalized_admittance_infinite
            if ratio == 0.5
            else model.normalized_admittance(rate * math.tan(math.pi * ratio) / math.pi)
        )
        assert actual == pytest.approx(expected, abs=2e-13, rel=0)


@pytest.mark.parametrize("ratio,quality", [(0.01, 0.25), (0.125, 80.0), (0.49, 12.0)])
def test_prewarped_peak_and_poles(ratio, quality):
    rate = 48000.0
    peak = 2.5
    model = PassiveResonantAdmittance(
        normalized_admittance_static=0.0,
        resonance_frequencies_hz=(ratio * rate,),
        quality_factors=(quality,),
        peak_normalized_admittances=(peak,),
    )
    ((b0, b1, b2, a1, a2),) = model.digital_biquad_coefficients(rate)
    a = math.tan(math.pi * ratio)
    d = a / quality
    expected = np.array([peak * d, 0, -peak * d, 2 * (a * a - 1), 1 - d + a * a]) / (
        1 + d + a * a
    )
    np.testing.assert_allclose([b0, b1, b2, a1, a2], expected, rtol=2e-14, atol=1e-15)
    assert np.all(np.abs(np.roots([1, a1, a2])) < 1)
    assert model.digital_normalized_admittance(ratio * rate, rate) == pytest.approx(
        peak, abs=2e-11, rel=0
    )


def test_parallel_prewarp_passivity_on_and_outside_unit_circle():
    rate = 48000.0
    static = 0.03
    ratios, qualities, peaks = (0.08, 0.39), (3.0, 24.0), (0.8, 1.4)
    model = PassiveResonantAdmittance(
        normalized_admittance_static=static,
        resonance_frequencies_hz=tuple(r * rate for r in ratios),
        quality_factors=qualities,
        peak_normalized_admittances=peaks,
    )
    b, a = digital_normalized_admittance_filter(model, rate)
    assert np.all(np.abs(np.roots(a)) < 1)
    cosine = 0.013
    reflection = digital_locally_reacting_reflection_filter(model, cosine, rate)
    assert reflection.maximum_pole_magnitude < 1
    for radius in (1.0, 1.01, 2.0):
        z = radius * np.exp(1j * np.linspace(0, np.pi, 1025))
        z[-1] = -radius

        def response(num, den):
            return np.polynomial.polynomial.polyval(
                1 / z, num
            ) / np.polynomial.polynomial.polyval(1 / z, den)

        actual = response(b, a)
        expected = np.full_like(z, static)
        for ratio, quality, peak in zip(ratios, qualities, peaks):
            # Each resonance has a different bilinear rate.
            mask = z != -1
            s = (z[mask] - 1) / (z[mask] + 1) / math.tan(math.pi * ratio)
            expected[mask] += peak * s / quality / (1 + s / quality + s * s)
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
        assert actual.real.min() >= -1e-13
        gamma = response(reflection.numerator, reflection.denominator)
        np.testing.assert_allclose(
            gamma, (cosine - expected) / (cosine + expected), atol=2e-12, rtol=0
        )
        assert np.abs(gamma).max() <= 1 + 1e-12
