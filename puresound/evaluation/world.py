"""Target-policy comparisons for reproducible dynamic acoustic scenes."""

import numpy as np

from puresound.evaluation.reference import reference_metrics, si_sdr as si_sdr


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
    roles = {
        name: source["role"] for name, source in rendered.timeline["sources"].items()
    }

    def together(*wanted):
        stems = [rendered.stems[name] for name, role in roles.items() if role in wanted]
        return _dbfs(np.sum(stems, axis=0)) if stems else None

    def ratio(over, under):
        return None if over is None or under is None else over - under

    return {
        "mixture_dbfs": _dbfs(rendered.mixture),
        "sources_dbfs": {name: _dbfs(stem) for name, stem in rendered.stems.items()},
        "speech_to_noise_db": ratio(
            together("target", "interferer"), together("noise")
        ),
        "target_to_interferer_db": ratio(together("target"), together("interferer")),
    }


FAILURE_THRESHOLDS = {
    "active_dbfs": -55.0,
    "speech_loss_db": -12.0,
    "residual_dbfs": -45.0,
    "residual_reduction_db": 6.0,
}


def _window_evidence(target, raw, out):
    """Estimate coherent speech retention and incoherent interference leakage.

    Report candidates for listening, including other speakers and late sound
    excluded by the chosen policy. A weak reference is not evidence of loss.
    """
    gates = FAILURE_THRESHOLDS
    ref = np.asarray(target, dtype=float)
    mic = np.asarray(raw, dtype=float)
    signal = np.asarray(out, dtype=float)
    ref = ref - ref.mean()
    mic = mic - mic.mean()
    signal = signal - signal.mean()
    active = _dbfs(ref) >= gates["active_dbfs"]
    events = []
    gain_db = None
    speech_collapse = False
    if active:
        power = ref @ ref
        incoming, retained = float(mic @ ref / power), float(signal @ ref / power)
        mic = mic - incoming * ref
        signal = signal - retained * ref
        if abs(incoming) >= 0.1:
            speech_collapse = bool(np.max(out) == np.min(out))
            gain_db = -120.0 if speech_collapse else 20 * np.log10(max(abs(retained / incoming), 1e-6))
            if gain_db <= gates["speech_loss_db"]:
                events.append("speech_loss")
    before, after = _dbfs(mic), _dbfs(signal)
    reduction = before - after
    if (
        before >= gates["residual_dbfs"]
        and after >= gates["residual_dbfs"]
        and reduction < gates["residual_reduction_db"]
    ):
        events.append("noise_leakage")
    return {
        "reference_active": active,
        "speech_gain_db": gain_db,
        "speech_collapse": speech_collapse,
        "interference_dbfs": after,
        "interference_reduction_db": reduction,
        "flags": events,
    }


def failure_intervals(windows):
    """Merge adjacent flagged frames without mixing different failure kinds."""
    intervals = []
    for flag in ("speech_loss", "noise_leakage"):
        current = None
        for window in windows:
            if flag not in window["flags"]:
                current = None
                continue
            if current is None or window["start_s"] > current["end_s"]:
                current = {
                    "kind": flag,
                    "start_s": window["start_s"],
                    "end_s": window["end_s"],
                    "windows": 0,
                }
                intervals.append(current)
            current["end_s"] = window["end_s"]
            current["windows"] += 1
            if flag == "speech_loss" and window.get("speech_collapse"):
                current["speech_collapse_windows"] = current.get("speech_collapse_windows", 0) + 1
    return sorted(intervals, key=lambda event: event["start_s"])


def world_metrics(rendered, enhanced):
    """Scores of ``enhanced`` against each reference, whole-file and per 1 s
    window (0.5 s hop). Undefined window scores report the output's level."""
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
                    **_window_evidence(target, raw, out),
                    "start_s": start / sr,
                    "end_s": end / sr,
                    "input_si_sdr_db": base,
                    "output_si_sdr_db": score,
                    "improvement_db": score - base if score is not None and base is not None else None,
                    "residual_dbfs": float(
                        10
                        * np.log10(max(float(np.mean(out.astype(float) ** 2)), 1e-12))
                    )
                    if score is None
                    else None,
                }
            )
        active = np.var(reference.astype(float)) > 1e-12
        unavailable = {}
        result[policy] = {
            "windows": windows,
            "failure_intervals": failure_intervals(windows),
            "failure_thresholds": dict(FAILURE_THRESHOLDS),
            "input": reference_metrics(reference, rendered.mixture, sr)
            if active
            else None,
            "output": reference_metrics(reference, enhanced, sr, unavailable=unavailable)
            if active
            else None,
            "purpose": PURPOSES[policy],
        }
        if unavailable:
            result[policy]["unavailable"] = unavailable
    return result
