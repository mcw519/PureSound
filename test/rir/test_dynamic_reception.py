"""An emitted impulse remains audible while the listener changes position."""

from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.audio.rir.scene.dynamic import MotionKeyframe
from tools.benchmark_world import fixture


@pytest.mark.parametrize("compensate", [True, False])
def test_motion_after_direct_arrival_changes_only_subsequent_tail(compensate):
    spec, _ = fixture("static", "v2")
    spec = replace(
        spec,
        duration_s=0.65,
        sources=(replace(spec.sources[0], repeat=False),),
        reference_rir="full",
        render_settings=replace(
            spec.render_settings,
            spatial_late_correlation=True,
            band_energy_compensation=compensate,
        ),
    )
    mic = np.array(spec.room.mic_pos)
    keys = (
        MotionKeyframe(0.1, tuple(mic)),
        MotionKeyframe(0.6, tuple(mic + [0, 0.75, 0])),
    )
    assets = {spec.sources[0].asset_id: np.ones(1)}
    fixed = render_dynamic_scene(spec, assets)
    moved = render_dynamic_scene(replace(spec, receiver_keyframes=keys), assets)
    a = fixed.mixture / fixed.metadata["input_gain"]
    b = moved.mixture / moved.metadata["input_gain"]
    np.testing.assert_allclose(a[:1600], b[:1600], atol=1e-6)
    assert np.linalg.norm((a - b)[8000:]) > 0.2 * np.linalg.norm(a[8000:])
    np.testing.assert_allclose(moved.references["target"], moved.mixture, atol=1e-6)
