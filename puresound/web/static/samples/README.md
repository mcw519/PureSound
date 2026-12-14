# Web playground samples

Built by `tools/build_web_samples.py`; do not edit by hand.

Speech: LibriSpeech (Panayotov et al., 2015), CC BY 4.0, via the utterances in
`test/test_case/` (dev-clean reader 1272, test-clean reader 61). Rooms and noise
are synthesised by the build script from a fixed seed.

Additional World voices (C–H): [LibriSpeech test-clean](https://www.openslr.org/12/),
Panayotov et al. (2015), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Full utterances peak-normalized to -3 dBFS by `tools/build_world_voices.py`.
Additional World noises are synthesized by `tools/build_world_noise_samples.py`.
