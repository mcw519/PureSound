"""The geometric torso shadow composes with the measured talker baseline."""

import math

import numpy as np
import pytest

from puresound.audio.rir.path_events.directivity import (
    SPEECH_DIRECTIVITY_BANDS_HZ,
    directivity_band_gain,
    directivity_pressure_gain,
    orientation_forward_unit,
)

BODY = "speech_body_3d"
HEAD = "speech_human"
NEUTRAL = [0, 0, 0]


def gain(pattern, direction, orientation=NEUTRAL):
    return np.asarray(directivity_band_gain(pattern, orientation, direction).magnitude)


def shadow(direction, orientation=NEUTRAL):
    return gain(BODY, direction, orientation) / gain(HEAD, direction, orientation)


@pytest.mark.parametrize("azimuth", np.linspace(0, 2 * math.pi, 25))
def test_horizontal_pattern_still_agrees_with_measured_plane(azimuth):
    direction = [math.cos(azimuth), math.sin(azimuth), 0]
    np.testing.assert_array_equal(gain(BODY, direction), gain(HEAD, direction))


def test_body_shadow_depends_on_elevation_and_blocks_high_frequencies_more():
    torso_centre = np.array([-0.10, 0, -0.40])
    behind_and_below = torso_centre / np.linalg.norm(torso_centre)
    behind_and_above = behind_and_below * [1, 1, -1]
    # These directions have equal angles to the mouth axis. Only the one
    # below the mouth passes through the torso.
    np.testing.assert_array_equal(gain(HEAD, behind_and_below), gain(HEAD, behind_and_above))
    np.testing.assert_array_equal(shadow(behind_and_above), 1.0)
    ratio = shadow(behind_and_below)
    assert np.all(np.diff(ratio) < 0)
    assert 0.97 < ratio[0] < 0.99
    assert 0.25 < ratio[-1] < 0.27
    assert directivity_band_gain(BODY, NEUTRAL, behind_and_below).frequencies_hz == list(
        SPEECH_DIRECTIVITY_BANDS_HZ
    )


def test_yaw_rotates_torso_and_head_while_pitch_moves_only_head():
    direction = np.array([-0.24, 0.22, -0.94])
    direction /= np.linalg.norm(direction)
    yaw = math.radians(137)
    matrix = np.array([
        [math.cos(yaw), -math.sin(yaw), 0],
        [math.sin(yaw), math.cos(yaw), 0],
        [0, 0, 1],
    ])
    np.testing.assert_allclose(gain(BODY, matrix @ direction, [137, 25, 0]),
                               gain(BODY, direction, [0, 25, 0]), atol=2e-15)
    np.testing.assert_allclose(shadow(direction, [0, 25, 0]), shadow(direction))
    assert not np.allclose(gain(BODY, direction, [0, 25, 0]), gain(BODY, direction))
    for pitch in [-90, 0, 90]:
        facing = orientation_forward_unit([360, pitch, 0])
        assert np.all(np.isfinite(gain(BODY, facing, [360, pitch, 0])))


def test_torso_shadow_transitions_continuously_across_the_silhouette():
    # In radius-normalized coordinates, this ray is tangent to the unit
    # torso sphere. The shadow should approach unity with zero first derivative.
    center = np.array([-0.10 / 0.17, -0.40 / 0.25])
    tangent = math.atan2(center[1], center[0]) + math.asin(1 / np.linalg.norm(center))

    def ray(angle):
        vector = np.array([0.17 * math.cos(angle), 0, 0.25 * math.sin(angle)])
        return vector / np.linalg.norm(vector)

    np.testing.assert_allclose(shadow(ray(tangent)), 1, atol=2e-15)
    np.testing.assert_allclose(shadow(ray(tangent + 1e-4)), 1, atol=2e-15)
    delta_coarse = 1 - shadow(ray(tangent - 1e-3))[-1]
    delta_fine = 1 - shadow(ray(tangent - 1e-4))[-1]
    assert 0 < delta_fine < delta_coarse / 90


def test_body_pattern_requires_frequency_dependent_api_and_a_unit_direction():
    with pytest.raises(ValueError, match="depends on frequency"):
        directivity_pressure_gain(BODY, NEUTRAL, [1, 0, 0])
    with pytest.raises(ValueError):
        gain(BODY, [0, 0, 0])
    with pytest.raises(ValueError):
        gain(BODY, [1, 0, 0], [float("nan"), 0, 0])
