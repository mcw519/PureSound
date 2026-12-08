"""What `OverlapGating` promises, pinned one contract at a time.

Which signals each regime may touch, what a row that gates nothing costs, and
that the number it reports is the overlap that actually happened rather than
the one that was drawn.
"""

import math
import random

import pytest
import torch

from puresound.config.augmentation import OverlapControlConfig
from puresound.task.overlap_gating import OverlapGating, _Envelope, _runs

SR = 16000
HOP = 160


class _Labeler:
    """Stands in for the energy VAD: the real one is a threshold on frame power
    and every test here needs to state the activity pattern, not discover it."""

    hop_length = HOP

    def __init__(self, active):
        self.active = active

    def __call__(self, wav, sample_rate):
        return self.active.float()


def _speech(n_frames=100):
    length = n_frames * HOP
    time = torch.arange(length, dtype=torch.float32) / SR
    return (0.3 * torch.sin(2 * torch.pi * 220.0 * time)).view(1, -1)


def _cfg(**overrides):
    base = dict(
        used=True,
        no_overlap_prob=0.0,
        high_overlap_prob=0.0,
        mid_overlap_range=[0.5, 0.5],
        high_overlap_range=[0.9, 1.0],
        fill_on_silent_range=[0.4, 0.4],
        fade_samples=64,
        turn_taking_prob=0.0,
        turn_near_seconds=[0.2, 0.2],
        turn_far_seconds=[0.2, 0.2],
        turn_gap_seconds=[0.0, 0.0],
        turn_overlap_seconds=[0.0, 0.0],
        far_first_prob=0.5,
    )
    base.update(overrides)
    return OverlapControlConfig(**base)


def _gating(active_frames=100, **overrides):
    active = torch.ones(active_frames, dtype=torch.bool)
    return OverlapGating(_cfg(**overrides), _Labeler(active))


def _draws(build, *, n_interferers=1):
    """The next value off the shared stream after one `apply`.

    Counted this way rather than by comparing audio: the point of the
    pass-through contract is that a row which gates nothing costs *nothing*,
    not merely that it produces the same signal.
    """
    torch.manual_seed(0)
    random.seed(0)
    build().apply(
        _speech(), [_speech() for _ in range(n_interferers)], sr=SR, target_mix=_speech()
    )
    return float(torch.rand(1))


def _nothing_at_all():
    torch.manual_seed(0)
    random.seed(0)
    return float(torch.rand(1))


# --------------------------------------------------------------------------- #
# What a row that gates nothing costs
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "build,n_interferers",
    [
        (lambda: _gating(used=False), 1),
        (lambda: OverlapGating(None, _Labeler(torch.ones(8))), 1),
        (lambda: OverlapGating(_cfg(), None), 1),
        (lambda: _gating(), 0),
        (lambda: OverlapGating(_cfg(), _Labeler(torch.zeros(100, dtype=torch.bool))), 1),
    ],
    ids=["block-disabled", "no-block", "no-labeler", "no-interferers", "silent-target"],
)
def test_a_row_that_gates_nothing_is_free_and_says_so(build, n_interferers):
    """No randomness drawn -- otherwise turning gating off would shift every
    later stage's draw and an old recipe would stop regenerating what it used
    to -- and NaN rather than 0.0 for the overlap, because eval skips a missing
    measurement and averages a zero."""
    assert _draws(build, n_interferers=n_interferers) == _nothing_at_all()
    result = build().apply(_speech(), [_speech() for _ in range(n_interferers)], sr=SR)
    assert math.isnan(result.overlap_fraction)
    assert result.turn_taking == 0.0


# --------------------------------------------------------------------------- #
# Which signals each regime may touch
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("turn_taking_prob", [0.0, 1.0], ids=["blocks", "turn-taking"])
def test_playback_plays_through_while_the_talker_beside_it_is_gated(turn_taking_prob):
    """A television does not wait for a pause or take a turn. The interferer a
    row marks as playback comes back as it went in, the talker beside it is
    gated as ever, and all of the target's speech counts as talked over."""
    talker, playback = _speech(), _speech()
    result = _gating(turn_taking_prob=turn_taking_prob, no_overlap_prob=1.0).apply(
        _speech(), [talker.clone(), playback.clone()], sr=SR, plays_through=(False, True)
    )
    assert torch.equal(result.interferers[1], playback)
    assert not torch.equal(result.interferers[0], talker)
    assert result.overlap_fraction == 1.0


@pytest.mark.parametrize(
    "block_rate,apply_kwargs,turn_taking",
    [
        (0.0, {}, 0.0),
        (1.0, {}, 1.0),
        # the foreground is subtracted from the mixture later from a pre-gating
        # snapshot, so gating a target-absent row would leave a residual of the
        # voice the row claims is not there
        (1.0, {"allow_turn_taking": False}, 0.0),
        # row types that want more far-solo stretches ask per row, so every row
        # type that does not override keeps the block's rate
        (0.0, {"turn_taking_prob": 1.0}, 1.0),
        (1.0, {"turn_taking_prob": 0.0}, 0.0),
    ],
    ids=["blocks", "turn-taking", "target-absent", "row-forces-on", "row-forces-off"],
)
def test_blocks_gate_the_interferer_and_turn_taking_gates_the_target(
    block_rate, apply_kwargs, turn_taking
):
    """Block rows change only who talks over the target, which stays the
    reference. Turn-taking rows gate the target and its mix with one envelope:
    gating the label alone would claim the near speaker talked through frames
    the mixture has silence in."""
    target, mix, interferer = _speech(), _speech(), _speech()
    result = _gating(turn_taking_prob=block_rate).apply(
        target.clone(), [interferer.clone()], sr=SR, target_mix=mix.clone(), **apply_kwargs
    )
    assert result.turn_taking == turn_taking
    if turn_taking:
        assert not torch.equal(result.target, target)
        assert torch.equal(result.target, result.target_mix)
    else:
        assert torch.equal(result.target, target)
        assert torch.equal(result.target_mix, mix)
        assert not torch.equal(result.interferers[0], interferer)


# --------------------------------------------------------------------------- #
# The number the row reports about itself
# --------------------------------------------------------------------------- #


def test_the_reported_overlap_is_the_realized_one_not_the_drawn_one():
    """The drawn probability is not the answer: the target's own silences move
    the outcome, and eval buckets on this number."""
    # Half the frames active, and an interferer that fires on every frame it is
    # offered. Overlap is measured against the ACTIVE half only, so it is 1.0 --
    # a metric that counted the whole row would report 0.5.
    active = torch.zeros(100, dtype=torch.bool)
    active[:50] = True
    gating = OverlapGating(
        _cfg(mid_overlap_range=[1.0, 1.0], fill_on_silent_range=[1.0, 1.0]),
        _Labeler(active),
    )
    result = gating.apply(_speech(), [_speech()], sr=SR)
    assert result.overlap_fraction == pytest.approx(1.0)

    silent_interferer = OverlapGating(
        _cfg(mid_overlap_range=[0.0, 0.0], fill_on_silent_range=[1.0, 1.0]),
        _Labeler(active),
    )
    # Fires only in the target's silences: full activity, zero overlap.
    assert silent_interferer.apply(
        _speech(), [_speech()], sr=SR
    ).overlap_fraction == pytest.approx(0.0)


def test_the_gate_fades_rather_than_switching():
    """A frame mask flips in one sample, and a step in a speech waveform is a
    click. Every gate boundary is tapered instead."""
    fade = 64
    mask = torch.zeros(100, dtype=torch.bool)
    mask[50:] = True
    curve = _Envelope(HOP, fade).curve(mask, 100 * HOP)

    boundary = 50 * HOP
    edge = curve[boundary - fade : boundary + fade]
    # A hard switch has exactly two distinct values across the boundary; a
    # taper walks between them, monotonically.
    assert len(torch.unique(edge)) > 10
    assert bool((edge[1:] >= edge[:-1] - 1e-6).all())
    # ...and it is still a gate: fully closed before the fade, fully open after.
    # The last `fade` samples are excluded because the convolution zero-pads,
    # so every gated signal also tapers out over its own final 4 ms.
    assert float(curve[: boundary - fade].abs().max()) == pytest.approx(0.0)
    assert float(curve[boundary + fade : -fade].min()) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# The stretches an interferer talks in
# --------------------------------------------------------------------------- #


def test_an_interferer_talks_and_pauses_like_conversational_speech():
    """ITU-T P.59, conversational speech: talk-spurts of 1.004 s and pauses of
    1.587 s on average, a talker active 38.53 % of the time. A gate at that rate
    gives stretches of those lengths, each fully on or fully off."""
    n_frames, rate, fps = 300_000, 0.3853, SR / HOP
    torch.manual_seed(0)
    wanted = _gating()._draw_blocks(torch.ones(n_frames, dtype=torch.bool), rate, rate, fps)

    talks = [count / fps for on, count in _runs(wanted) if on]
    pauses = [count / fps for on, count in _runs(wanted) if not on]
    assert sum(talks) / len(talks) == pytest.approx(1.004, rel=0.1)
    assert sum(pauses) / len(pauses) == pytest.approx(1.587, rel=0.1)
    assert min(talks + pauses) >= 0.2 - 1e-9

    curve = _Envelope(HOP, 400).curve(wanted[:20_000], 20_000 * HOP)
    settled = (curve < 1e-6) | (curve > 1.0 - 1e-6)
    assert float(settled.float().mean()) > 0.9


def test_an_interferer_takes_a_real_pause_and_not_the_gap_between_two_words():
    """In the no-overlap regime the interferer talks only where the target does
    not. A pause too short for a block is not such a place."""
    active = torch.ones(300, dtype=torch.bool)
    active[50:60] = False  # 0.1 s between two words
    active[150:250] = False  # a 1 s pause
    gating = OverlapGating(
        _cfg(no_overlap_prob=1.0, fill_on_silent_range=[1.0, 1.0]), _Labeler(active)
    )

    interferer = gating.apply(_speech(300), [_speech(300)], sr=SR).interferers[0]

    heard = interferer.view(300, HOP).abs().amax(dim=-1) > 0.1
    assert not bool(heard[50:60].any())
    assert bool(heard[151:249].all())
    assert not bool(heard[:149].any()) and not bool(heard[251:].any())


def test_a_block_cannot_average_less_than_its_minimum():
    with pytest.raises(ValueError, match="block_mean_seconds"):
        _cfg(block_min_seconds=0.5, block_mean_seconds=0.3)


def test_the_turn_taking_coin_is_inside_the_short_circuit():
    """A row that cannot take the turn-taking branch must not pay for the coin.

    The pass-through cases above return before the branch entirely, so none of
    them can see this: it is the *default* block row, where gating
    runs but turn-taking is off, that would silently shift if the draw were
    hoisted above the `allow_turn_taking and prob > 0.0` guard. Pinned as an
    absolute count, because "off" and "did not trigger" both draw nothing and so
    cannot be told apart by comparing them to each other.

    With `no_overlap_prob` at 1.0 the block path's consumption is exactly: the
    regime roll, the fill rate, and the blocks' own draws.
    """
    n_frames, fill = 100, 0.4
    gating = OverlapGating(
        _cfg(no_overlap_prob=1.0, fill_on_silent_range=[fill, fill], turn_taking_prob=0.0),
        _Labeler(torch.ones(n_frames, dtype=torch.bool)),
    )

    torch.manual_seed(0)
    gating.apply(_speech(n_frames), [_speech(n_frames)], sr=SR)
    after_apply = float(torch.rand(1))

    torch.manual_seed(0)
    torch.rand(1)  # which overlap regime
    torch.empty(1).uniform_(fill, fill)  # rate for the target's silences
    gating._draw_blocks(torch.ones(n_frames, dtype=torch.bool), 0.0, fill, SR / HOP)
    assert after_apply == float(torch.rand(1))
