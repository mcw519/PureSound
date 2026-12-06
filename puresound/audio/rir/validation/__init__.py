"""Renderer validation against analytic references.

Layer 2, beside ``metrics``: functions take rendered arrays plus the scene
that should have produced them; nothing here calls a renderer.
"""

from puresound.audio.rir.validation.analytic import (
    DirectSoundCase,
    MovingSourceScore,
    Multitone,
    ToneScore,
    score_moving_source,
    static_gain_error_db,
)

__all__ = [
    "DirectSoundCase",
    "MovingSourceScore",
    "Multitone",
    "ToneScore",
    "score_moving_source",
    "static_gain_error_db",
]
