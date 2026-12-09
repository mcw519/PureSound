# WER benchmarks — four reverberation regimes

Built entirely from public corpora, so the sets themselves are not tracked: 391 MB of
derived mix/ref pairs that `build_wer_set.py` regenerates. What matters is
that all four exist, because reverberation is the axis that separates the checkpoints and
a single set hides the split.

| set (under `../data_report/`) | RIRs | reverberation | role |
|---|---|---|---|
| `indomain_wer_set/` | synthetic, training bank | in-domain | sanity: does the model help where it was trained |
| `wer_set_moderate_test/` | synthetic, held-out rooms | RT60 0.20–0.65, p50 0.44 | **the primary WER gate** |
| `but_wer_set_office/` | **measured** (BUT ReverbDB) | RT30 0.56–0.69 | measured-RIR monitor |
| `but_wer_set/` | **measured** | corpus `RelRT60` 1.15–1.84, p50 1.48; T20 of the same rooms 0.45–2.13 | extreme-reverb monitor, well past training |

## Read the interval, not the point estimate

`eval_wer.py` reports a 95% bootstrap interval on the enh-vs-mix difference, flags a
difference the set cannot resolve, and prints the share of the set's headroom the
checkpoint captured. Both matter, because these sets differ enormously in how much they can
resolve: at n=200 the released models' gains on `wer_set_moderate_test` sit well clear of
zero, while on `but_wer_set_office` the interval spans zero for most models, so a
difference there is not a ranking. That is why the moderate set is the gate and BUT-OFFICE
a monitor.

**Known confound.** Our sets vary reverberation level and measured-vs-synthetic RIRs
together, so we cannot yet say whether BUT-OFFICE collapses because RT is higher or because
its impulse responses are measured. The missing cell is a measured-RIR set at RT60 0.2–0.45
(or a synthetic one at 0.56–0.69); build it before concluding anything about measured
acoustics from these numbers. `but_wer_set` does not settle it either: its label is the
corpus `RelRT60`, which reads the noise floor of the four small rooms as decay (their T20 is
0.45–0.68 s), and a fifth of the near channels in its bank peak more than
2.5 ms after their first arrival, so the foreground is not always a line-of-sight talker.

Foreground is LibriTTS test-clean, so the reference transcript is ground truth rather than
another model's guess. Interferers are other LibriTTS speakers on the same room's far
channels; noise is DNS-5.

## Rebuild

```bash
uv run python egs/voice_isolate/scripts/build_wer_set.py \
    --libritts-dir /path/to/audio/LibriTTS/test-clean \
    --noise-dir /path/to/audio/dns-5/datasets_fullband_16k/noise_fullband \
    --rir-dir <PreGeneratedRoomBank folder> \
    --out egs/voice_isolate/data_report/<set name>
```

The RIR folder is what distinguishes the four: a measured BUT ReverbDB bank for the two
`but_*` sets, the synthetic training bank for `indomain_wer_set`, and a held-out
moderate-RT60 bank for `wer_set_moderate_test`.

## Score

```bash
uv run python egs/voice_isolate/scripts/eval_wer.py \
    egs/voice_isolate/config/infer_dpcrn.yaml \
    --ckpt egs/voice_isolate/pretrained_ckpt/dpcrn_v8.ckpt --dry-blend 0.9 \
    --set-dir egs/voice_isolate/data_report/but_wer_set_office
```

The summary (WER, deletion/insertion/substitution rates, the bootstrap interval) is printed
to stdout. Per-utterance transcripts land in the set directory as
`transcripts_<asr>_<checkpoint>_ctx-<context>.jsonl`, next to the cached mixture transcripts
(`mix_hyp_<asr>.jsonl`).
