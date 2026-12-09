"""Target-policy comparisons for reproducible dynamic acoustic scenes."""

import numpy as np

from puresound.evaluation.reference import reference_metrics


def si_sdr(target, candidate):
    target = np.asarray(target, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    target = target - target.mean()
    candidate = candidate - candidate.mean()
    energy = float(target @ target)
    if energy < 1e-10:
        return None
    projected = target * float(candidate @ target) / energy
    residual = candidate - projected
    return float(
        10
        * np.log10(
            max(float(projected @ projected), 1e-12)
            / max(float(residual @ residual), 1e-12)
        )
    )


PURPOSES = {
    "target": "target talkers",
    "speech": "all speech",
    "near": "near-region speech",
}


def _dbfs(samples):
    power = float(np.mean(np.asarray(samples, dtype=np.float64) ** 2))
    return float(10 * np.log10(max(power, 1e-12)))


def world_levels(rendered):
    """RMS level over the whole render of the mixture and of each source at
    the microphone, with the level of all talkers over all noise and of the
    target talkers over the other talkers (``None`` without both sides)."""
    roles = {name: source["role"] for name, source in rendered.timeline["sources"].items()}

    def together(*wanted):
        stems = [rendered.stems[name] for name, role in roles.items() if role in wanted]
        return _dbfs(np.sum(stems, axis=0)) if stems else None

    def ratio(over, under):
        return None if over is None or under is None else over - under

    return {
        "mixture_dbfs": _dbfs(rendered.mixture),
        "sources_dbfs": {name: _dbfs(stem) for name, stem in rendered.stems.items()},
        "speech_to_noise_db": ratio(together("target", "interferer"), together("noise")),
        "target_to_interferer_db": ratio(together("target"), together("interferer")),
    }


def world_metrics(rendered, enhanced):
    """Scores of ``enhanced`` against each reference, whole-file and per 1 s
    window (0.5 s hop).  A silent reference reports the output's level."""
    sr = rendered.metadata["sample_rate"]
    result = {}
    for policy, reference in rendered.references.items():
        windows = []
        for start in range(0, len(reference), sr // 2):
            end = min(start + sr, len(reference))
            if end - start < sr // 4:
                break
            target, raw, out = (
                reference[start:end],
                rendered.mixture[start:end],
                enhanced[start:end],
            )
            base, score = si_sdr(target, raw), si_sdr(target, out)
            windows.append(
                {
                    "start_s": start / sr,
                    "end_s": end / sr,
                    "input_si_sdr_db": base,
                    "output_si_sdr_db": score,
                    "improvement_db": None if score is None else score - base,
                    "residual_dbfs": float(
                        10
                        * np.log10(max(float(np.mean(out.astype(float) ** 2)), 1e-12))
                    )
                    if score is None
                    else None,
                }
            )
        active = np.mean(reference.astype(float) ** 2) > 1e-12
        result[policy] = {
            "windows": windows,
            "input": reference_metrics(reference, rendered.mixture, sr)
            if active
            else None,
            "output": reference_metrics(reference, enhanced, sr) if active else None,
            "purpose": PURPOSES[policy],
        }
    return result
