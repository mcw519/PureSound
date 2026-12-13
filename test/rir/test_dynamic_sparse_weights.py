"""Late-field interpolation preserves audio while bounding weight storage."""

import numpy as np
import pytest

from puresound.audio.rir.render import dynamic
from tools.benchmark_world import fixture


def dense_weights(positions, knots, responses):
    if len(responses) == 1:
        return [np.ones_like(positions)]
    energy = np.array([np.dot(r, r) for r in responses])
    cross = np.array([np.dot(a, b) for a, b in zip(responses, responses[1:])])
    index = np.clip(np.searchsorted(knots, positions, side="right") - 1, 0, len(knots) - 2)
    u = np.clip((positions - knots[index]) / (knots[index + 1] - knots[index]), 0.0, 1.0)
    e0, e1, c = energy[index], energy[index + 1], cross[index]
    plain = (1 - u) ** 2 * e0 + u**2 * e1 + 2 * u * (1 - u) * c
    floor = 0.25 * ((1 - u) ** 2 * e0 + u**2 * e1)
    scale = np.sqrt(((1 - u) * e0 + u * e1) / np.maximum(plain, np.maximum(floor, 1e-30)))
    shares = [np.zeros_like(positions) for _ in responses]
    for k in range(len(responses) - 1):
        here = index == k
        shares[k][here] += (1 - u[here]) * scale[here]
        shares[k + 1][here] += u[here] * scale[here]
    return shares


@pytest.mark.parametrize("count", [1, 2, 20])
@pytest.mark.parametrize("kind", ["random", "silent", "opposite"])
def test_sparse_weights_match_dense_and_bound_storage(count, kind):
    rng = np.random.default_rng(42)
    responses = rng.normal(size=(count, 64))
    if kind == "silent":
        responses[:] = 0
    elif kind == "opposite":
        responses[:] = np.array([(-1) ** k for k in range(count)])[:, None]
    knots = np.arange(count, dtype=float)
    # Include endpoints, values outside the knots and skipped intervals.
    positions = np.sort(np.r_[np.linspace(-2, count + 2, 1001), knots])
    sparse = dynamic._blend_weights(positions, knots, responses)
    for (support, weights), expected in zip(sparse, dense_weights(positions, knots, responses)):
        actual = np.zeros_like(positions)
        actual[support] = weights
        np.testing.assert_array_equal(actual, expected)
    assert sum(w.nbytes for _, w in sparse) <= 2 * positions.nbytes


@pytest.mark.parametrize("name", ["static", "approach", "turn", "occlusion", "busy"])
def test_sparse_late_field_preserves_render(name, monkeypatch):
    spec, assets = fixture(name, "legacy")
    sparse = dynamic.render_dynamic_scene(spec, assets)

    def dense_supports(positions, knots, responses):
        return [(slice(0, len(positions)), w) for w in dense_weights(positions, knots, responses)]

    monkeypatch.setattr(dynamic, "_blend_weights", dense_supports)
    dense = dynamic.render_dynamic_scene(spec, assets)
    for name, samples in sparse.audio().items():
        np.testing.assert_array_equal(samples, dense.audio()[name])
