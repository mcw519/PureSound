"""Acoustic maps expose physical geometry and explicit availability per cell."""

from dataclasses import replace
import json
from math import log10

import numpy as np
import pytest

from puresound.audio.rir.render.dynamic_maps import acoustic_map
from puresound.audio.rir.scene.dynamic import MotionKeyframe
from puresound.audio.rir.scene.openings import OpeningKeyframe
from puresound.audio.rir.scene.schema import Pose
from puresound.audio.rir.scene.world_presets import world_preset


def _spec(preset="turn", layout=None):
    base = world_preset(preset)
    if layout is None:
        layout = [((2.0, 2.5, 1.4), 0, 0)]
    sources, transducers = [], []
    for source, config, (position, gain, start) in zip(
        base.sources, base.room.sources, layout
    ):
        sources.append(
            replace(
                source,
                keyframes=(MotionKeyframe(0, position),),
                gain_db=gain,
                start_s=start,
            )
        )
        transducers.append(
            replace(
                config,
                directivity_id="omnidirectional",
                power_db_spl_at_1m=65,
                pose=Pose(list(position)),
            )
        )
    return replace(
        base,
        room=replace(base.room, sources=transducers),
        sources=tuple(sources),
        rir_algorithm="v2",
        max_order=0,
        late_reverb=False,
        render_settings=replace(base.render_settings, air_absorption=False),
    )


def test_relative_free_field_level_and_unavailable_metrics():
    spec = _spec()
    source_id = spec.sources[0].source_id
    result = acoustic_map(spec, 0, source_id, 1000, 3)
    assert result["x_m"] == [1.0, 3.0, 5.0]
    assert result["levels_db"][1] == pytest.approx([0, 0, -20 * log10(3)])
    assert result["snr_db"][1] == result["drr_db"][1] == result["mode"][1] == [None] * 3
    assert result["occlusion"][1] == [0, 0, 0]
    assert result["mode_hz"] is None
    json.dumps(result, allow_nan=False)


def test_source_gain_and_start_affect_snr_and_levels():
    spec = _spec(layout=[((2.0, 2.5, 1.4), -6, 0), ((4.0, 2.5, 1.4), 0, 1)])
    source_id = spec.sources[0].source_id
    early = acoustic_map(spec, 0.5, source_id, 1000, 3)
    late = acoustic_map(spec, 1.5, source_id, 1000, 3)
    assert early["snr_db"][1] == [None] * 3
    assert late["levels_db"][1][1] == pytest.approx(-6)
    assert late["snr_db"][1][1] == pytest.approx(-6)
    inactive = acoustic_map(spec, 0.5, spec.sources[1].source_id, 1000, 3)
    assert inactive["levels_db"][1] == [None] * 3
    assert inactive["occlusion"][1] == [0, 0, 0]


def test_opening_changes_shadow_and_fresnel_drr():
    spec = _spec("occlusion", [((4.0, 2.5, 1.4), 0, 0)])
    panel = replace(
        spec.room.objects[0], footprint=[[2.6, 2.1], [3.2, 2.1], [3.2, 2.9], [2.6, 2.9]]
    )
    spec = replace(
        spec,
        room=replace(spec.room, objects=[panel]),
        opening_keyframes=(OpeningKeyframe("screen", 1, 1),),
    )
    source_id = spec.sources[0].source_id
    spec = replace(spec, max_order=1, late_reverb=True)
    closed = acoustic_map(spec, 0, source_id, 1000, 5)
    opened = acoustic_map(spec, 1, source_id, 1000, 5)
    assert closed["occlusion"][2][0] == 1
    assert closed["occlusion"][2][2] is None  # center of panel
    assert opened["occlusion"][2][0] == opened["occlusion"][2][2] == 0
    assert opened["levels_db"][2][0] > closed["levels_db"][2][0]
    assert opened["drr_db"][2][0] > closed["drr_db"][2][0]


def test_mode_nodes_and_moving_microphone_height():
    spec = _spec()
    origin = spec.room.mic_pos
    spec = replace(
        spec,
        receiver_keyframes=(
            MotionKeyframe(1.0, (origin[0], origin[1], origin[2] + 0.4)),
        ),
    )
    frequency = float(spec.room.environment.sound_speed_m_s) / (
        2 * spec.room.dimensions_m[0]
    )
    result = acoustic_map(spec, 0.5, spec.sources[0].source_id, frequency, 3)
    assert result["z_m"] == pytest.approx(origin[2] + 0.2)
    assert result["mode_hz"] == pytest.approx(frequency)
    np.testing.assert_allclose(
        result["mode"][1], [np.sqrt(3) / 2, 0, np.sqrt(3) / 2], atol=1e-12
    )


@pytest.mark.parametrize(
    "parameters",
    [
        (-1, "speaker-a", 60, 3),
        (0, [], 60, 3),
        (0, "speaker-a", 8000, 3),
        (0, "speaker-a", 60, 18),
    ],
)
def test_invalid_map_query(parameters):
    with pytest.raises(ValueError):
        acoustic_map(_spec(), *parameters)
