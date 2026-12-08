# puresound.audio.noise

繁體中文版本：[noise.zh-TW.md](noise.zh-TW.md)

Additive-mixing primitives. `add_bg_noise` scales a noise bed so the mixture
reaches a requested SNR. `add_bg_white_noise` adds Gaussian noise at an SNR.
Both take a **list** of ratios and return **lists**, one result per ratio.
`mix_at_sir` mixes interfering talkers at one SIR between talking levels.

[`AudioEffectAugmentor`](augmentation.md) wraps both with noise-pool handling
and resampling; the task datasets (`puresound/task/ns.py`,
`voice_isolation.py`) and `puresound.evaluation.tools.mix_paired_set` call
`add_bg_noise` directly when the second signal is already in hand.

## `add_bg_noise(wav, noise, snr_list) -> (noisy_list, noise_list)`

For `wav: [1, L]` (or `[L]`) and a list of noise tensors:

1. Each noise tensor is reduced to its first channel, RMS-normalised, and the
   list is concatenated along time into one bed, which is RMS-normalised again.
   Passing two clips gives one bed made of both, end to end.
2. The bed is fitted to `L`: a random crop (offset from `torch.randint`) if
   longer, repeated and cut if shorter, each repeat cross-faded into the next
   over 400 samples at equal power.
3. For each `snr_db`:

   ```
   g        = rms(wav) / 10^(snr_db / 20)
   noisy    = wav + g · bed
   noise    = g · bed
   ```

Returns `(noisy_list, noise_list)`, each of length `len(snr_list)`.

The ratio is a whole-clip energy ratio: `rms(wav)` includes the pauses in
`wav`, and the bed has unit RMS over its full length. It is not an active-speech
level (ITU-T P.56); a clip with long silences reaches a lower speech-active SNR
than the nominal value.

## `mix_at_sir(wav, interferers, talkers, sir_db) -> (noisy, added)`

Adds the summed `interferers` to `wav` with one gain,

```
gain = sqrt(P(talkers[0]) / P(Σ talkers[1])) · 10^(−sir_db/20)
```

where `P` is `puresound.audio.vad.active_power`: the mean power of the frames within
40 dB of the loudest. `talkers = (foreground, [interferer, ...])` are the same
signals before any gating, so `sir_db` is the foreground's level over the
interferers' while each is talking, whatever share of `wav` and `interferers`
is left audible. Returns the mixture and the scaled interferer sum; a silent
side adds nothing.

## `add_bg_white_noise(wav, snr_list) -> (noisy_list, noise_list)`

For each `snr_db`, draws `n ~ N(0, σ²)` of shape `[1, L]` with
`σ = rms(wav) / 10^(snr_db/20)` from the torch generator, and returns
`wav + n` and `n`. Mono input only (`σ` is converted to a Python float). There
is no pool and no file I/O. Coloured noise is not implemented.

## Example

```python
from puresound.audio.noise import add_bg_noise, add_bg_white_noise, mix_at_sir

(noisy_0db, noisy_10db), _ = add_bg_noise(wav=speech, noise=[noise_wav], snr_list=[0.0, 10.0])
mix, itf_scaled = mix_at_sir(near_gated, [far_gated], (near, [far]), sir_db=5.0)
(noisy_5db,), _ = add_bg_white_noise(wav=speech, snr_list=[5.0])
```
