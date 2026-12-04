from typing import Optional

import torch
import torchaudio

from puresound.audio.rir.contracts import RIRAlgorithm, validate_rir_algorithm
from puresound.audio.rir.metrics import compute_drr_db as _compute_drr_db
from puresound.utils import fftconvolve


def compute_drr_db(
    rir: torch.Tensor,
    sample_rate: int,
    direct_window_ms: float = 2.5,
    *,
    direct_index: int | None = None,
) -> float:
    """Direct-to-reverberant ratio (dB) of an RIR.

    Direct energy starts at the supplied arrival or the absolute peak.
    Energy after the direct window belongs to the reverberant tail. Returns ``+inf``
    when the tail carries no energy (e.g. anechoic or trimmed RIR).
    """
    return _compute_drr_db(
        rir,
        sample_rate=sample_rate,
        direct_window_ms=direct_window_ms,
        direct_index=direct_index,
    )


def wav_apply_rir(
    wav: torch.Tensor,
    impaulse: torch.Tensor,
    sample_rate: int,
    rir_mode: str = "full",
    *,
    direct_index: int | None = None,
    rir_algorithm: RIRAlgorithm = "legacy",
):
    """Convolve with the full RIR or keep 6 ms (direct) or 50 ms (early).

    The v2 profile uses one arrival for the window and output crop. For microphone arrays
    the first channel is the timing reference, preserving inter-channel delays.
    The full response sets the normalization for every window.
    """
    validate_rir_algorithm(rir_algorithm)
    if rir_algorithm == "legacy":
        return _apply_legacy_rir(wav, impaulse, sample_rate, rir_mode)

    rir_mode = rir_mode.lower()
    assert rir_mode in {"full", "direct", "early"}
    wav_channels, length = wav.shape
    rir_channels, rir_length = impaulse.shape
    if direct_index is None:
        direct_index = int(impaulse[0].abs().argmax())
    if not 0 <= direct_index < rir_length:
        raise ValueError("direct_index lies outside the RIR")

    peak = impaulse.abs().max()
    if rir_mode != "full":
        window_s = 0.006 if rir_mode == "direct" else 0.05
        window_samples = max(1, int(sample_rate * window_s))
        impaulse = impaulse[:, : direct_index + window_samples]
    if peak > 1e-12:
        impaulse = impaulse / peak

    if rir_channels > 1:
        assert wav_channels == 1, "a microphone array requires a mono source"
    convolved = fftconvolve(wav, impaulse, mode="full")
    return convolved[..., direct_index : direct_index + length]


def _apply_legacy_rir(
    wav: torch.Tensor,
    impaulse: torch.Tensor,
    sample_rate: int,
    rir_mode: str = "full",
):
    """Reproduce the historical window, gain and delay for existing recipes."""
    rir_mode = rir_mode.lower()
    wav_ch, _ = wav.shape
    rir_ch, _ = impaulse.shape

    assert rir_mode in ["full", "direct", "early"]

    if rir_mode == "full":
        pass

    elif rir_mode == "direct":
        peak_idx = impaulse.argmax().item()
        direct_range = peak_idx + int(sample_rate * 0.006)  # 6ms range
        impaulse = impaulse[:, : int(direct_range)]

    elif rir_mode == "early":
        peak_idx = impaulse.argmax().item()
        early_range = peak_idx + int(sample_rate * 0.05)  # 50ms range
        impaulse = impaulse[:, : int(early_range)]

    peak = impaulse.abs().max()
    if peak > 1e-12:
        impaulse = impaulse / peak

    out = []
    if rir_ch == 1:
        for i in range(wav_ch):
            tmp_wav = fftconvolve(wav[i].view(1, -1), impaulse, mode="full")
            propagation_delays = impaulse.abs().argmax(dim=-1, keepdim=False)[0]
            tmp_wav = tmp_wav[
                ..., propagation_delays : propagation_delays + wav.shape[-1]
            ]
            out.append(tmp_wav)

    else:
        assert wav.shape[0] == 1, "when rir chaneels not equal to 1 (ex: mic array inpaulse), wav must be single channel case."
        for i in range(rir_ch):
            tmp_wav = fftconvolve(wav, impaulse[i].view(1, -1), mode="full")
            propagation_delays = impaulse.abs().argmax(dim=-1, keepdim=False)[0]
            tmp_wav = tmp_wav[
                ..., propagation_delays : propagation_delays + wav.shape[-1]
            ]
            out.append(tmp_wav)

    out = torch.cat(out, dim=0)
    assert wav.shape[-1] == out.shape[-1]

    return out

def rand_add_2nd_filter_response(
    wav: torch.Tensor,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
):
    """
    Filter ``wav`` with a random 2nd-order pole/zero response, a cheap model of
    a transducer's frequency response. Pass ``a`` / ``b`` to reuse a response.

    Reference:
        [1] A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement
    """
    if a is None or b is None:
        r = torch.Tensor(4).uniform_(-3 / 8, 3 / 8)
        a = torch.Tensor([1, r[0], r[1]])
        b = torch.Tensor([1, r[2], r[3]])

    # clamp=False: this models a transducer's frequency response, and a
    # frequency response is linear. `lfilter` hard-clips to [-1, 1] by default,
    # which on a hot mixture is a waveshaper the recipe never asked for -- and
    # one that hits the mixture without touching the quieter target it is scored
    # against. `puresound.audio.dsp.apply_linear` is the same guarantee for the
    # backends that expose no such flag.
    wav = torchaudio.functional.lfilter(
        wav, a_coeffs=a.to(wav.device), b_coeffs=b.to(wav.device), clamp=False
    )

    return wav, a, b


def smear_direct_arrival(
    impaulse: torch.Tensor,
    sample_rate: int,
    *,
    smear_ms: float,
    generator: Optional[torch.Generator] = None,
    direct_index: int | None = None,
) -> torch.Tensor:
    """Scramble the structure just after the direct arrival, keeping everything else.

    A model's near/far distance cue sits mostly in the fine TIMING of the first
    few milliseconds after the direct arrival, and reverberation masks that
    cue. This removes it on purpose, on a fraction of rows, so the model cannot
    rely on it alone. Whether a substitute (spectral tilt, for one) is then
    learnable is an open question -- timing and spectrum are read jointly, not
    independently -- so no recipe sets this knob.

    What is preserved, so the manipulation is about TIMING and nothing else:

    * **the arrival anchor**, supplied by the renderer when available.
      Peak-anchored input keeps its dominant peak at the same index;
    * **the window's energy**, restored after smearing, so this is not a level
      change (the pipeline peak-normalises RIRs anyway, deliberately removing the
      1/r level cue);
    * **the late tail**, untouched past ``smear_ms``.

    Applied to the RIR before `wav_apply_rir` slices it, so the ``full`` mixture
    and the ``early`` target inherit the same smear from the same impulse -- the
    target stays the near component of the smeared mixture.
    """
    if smear_ms <= 0.0:
        return impaulse
    n = int(round(smear_ms * sample_rate / 1000.0))
    if n < 2:
        return impaulse
    out = impaulse.clone()
    for ch in range(out.shape[0]):
        h = out[ch]
        peak = int(h.abs().argmax()) if direct_index is None else direct_index
        end = min(h.shape[-1], peak + n)
        if end - peak < 2:
            continue
        window = h[peak:end]
        energy = window.pow(2).sum()
        if float(energy) <= 0.0:
            continue
        # A random unit-energy kernel spreads the window in time. Causal, so
        # nothing arrives before the direct path did.
        kernel = torch.randn(end - peak, generator=generator,
                             dtype=h.dtype, device=h.device)
        kernel = kernel / kernel.pow(2).sum().sqrt().clamp_min(1e-12)
        smeared = torch.nn.functional.conv1d(
            torch.nn.functional.pad(window.view(1, 1, -1), (kernel.shape[-1] - 1, 0)),
            kernel.flip(-1).view(1, 1, -1),
        ).view(-1)
        # Keep the fallback peak at its original index before restoring energy.
        # A supplied physical arrival remains fixed independently of the peak.
        biggest = smeared.abs().max()
        if direct_index is None and float(smeared[0].abs()) < float(biggest):
            sign = torch.sign(smeared[0]) if float(smeared[0]) != 0.0 else 1.0
            smeared[0] = sign * biggest * 1.001
        smeared = smeared * (energy / smeared.pow(2).sum().clamp_min(1e-12)).sqrt()
        h[peak:end] = smeared
    return out
