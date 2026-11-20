import numpy as np
import torch
from mir_eval.separation import bss_eval_sources
from pesq import pesq
from pystoi.stoi import stoi

from puresound.nnet.loss.sdr import si_snr


_DNSMOS_METRICS = {}

# onnxruntime session config key that turns off its KleidiAI (Arm) kernels.
_ORT_DISABLE_KLEIDIAI = "mlas.disable_kleidiai"


def _keep_dnsmos_off_kleidiai() -> None:
    """Make torchmetrics build its DNSMOS sessions with KleidiAI turned off.

    With the KleidiAI kernels (onnxruntime 1.26.0 on an Apple M4), every DNSMOS
    run whose input differs from the previous one leaves memory behind. That is
    about 250 MB per 20 s clip, and dropping the session does not give it back.
    Scoring the 921-clip DNS dev set in one process therefore outgrows the
    machine, and the OS kills it. Rerunning the same input does not grow, which
    is why a short smoke test never shows it.

    Without KleidiAI the scores match to 1e-5 and memory stays flat. The cost is
    speed: about 2.7x slower on an M4, roughly 0.15 real-time factor per thread.
    The product's streaming frame graphs do not grow and keep the fast kernels;
    only the DNSMOS sessions are changed. On builds without KleidiAI the setting
    does nothing.

    torchmetrics creates the sessions itself and accepts no session options, so
    this wraps the ``InferenceSession`` name its loader calls. The wrap happens
    once, and the loader's cache is emptied then, so a session built before the
    wrap is never reused.
    """
    import onnxruntime
    import torchmetrics.functional.audio.dnsmos as functional

    real = functional.InferenceSession
    if getattr(real, "_puresound_kleidiai_off", False):
        return

    def session(path, *args, sess_options=None, **kwargs):
        options = sess_options if sess_options is not None else onnxruntime.SessionOptions()
        options.add_session_config_entry(_ORT_DISABLE_KLEIDIAI, "1")
        return real(path, *args, sess_options=options, **kwargs)

    session._puresound_kleidiai_off = True
    functional.InferenceSession = session
    functional._cached_load_session.cache_clear()


def _mono_audio_tensor(wav: torch.Tensor) -> torch.Tensor:
    wav = wav.detach().cpu().float()
    while wav.dim() > 1 and wav.shape[0] == 1:
        wav = wav.squeeze(0)
    if wav.dim() > 1:
        wav = wav[0]
    return wav.clamp(min=-1.0, max=1.0)


class Metrics:
    def __init__(self):
        pass

    @staticmethod
    def check_shape(
        clean: torch.Tensor, enhanced: torch.Tensor, retun_as_tensor: bool = False
    ):
        if clean.shape[0] != 1:
            clean = clean[0, ...]
        if enhanced.shape[0] != 1:
            enhanced = enhanced[0, ...]

        if clean.dim() != 1:
            clean = clean.squeeze()
        if enhanced.dim() != 1:
            enhanced = enhanced.squeeze()

        # align from start
        if clean.shape != enhanced.shape:
            if clean.shape[-1] > enhanced.shape[-1]:
                clean = clean[: enhanced.shape[-1]]
            else:
                enhanced = enhanced[: clean.shape[-1]]

        # convert to numpy
        clean = clean.detach().numpy()
        enhanced = enhanced.detach().numpy()

        # normalize
        clean = clean / abs(clean).max()
        enhanced = enhanced / abs(enhanced).max()

        if retun_as_tensor:
            clean = torch.from_numpy(clean)
            enhanced = torch.from_numpy(enhanced)

        return clean, enhanced

    @staticmethod
    def pesq_wb(clean: np.array, enhanced: np.array):
        clean, enhanced = Metrics.check_shape(clean, enhanced)

        return pesq(16000, clean, enhanced, "wb")

    @staticmethod
    def pesq_nb(clean: np.array, enhanced: np.array):
        clean, enhanced = Metrics.check_shape(clean, enhanced)

        return pesq(8000, clean, enhanced, "nb")

    @staticmethod
    def stoi(clean: np.array, enhanced: np.array, sr: int = 16000):
        clean, enhanced = Metrics.check_shape(clean, enhanced)

        return stoi(clean, enhanced, sr)

    @staticmethod
    def estoi(clean: np.array, enhanced: np.array, sr: int = 16000):
        clean, enhanced = Metrics.check_shape(clean, enhanced)

        return stoi(clean, enhanced, sr, extended=True)

    @staticmethod
    def bss_sdr(clean: np.array, enhanced: np.array):
        clean, enhanced = Metrics.check_shape(clean, enhanced)

        return bss_eval_sources(clean, enhanced, False)[0][0]

    @staticmethod
    def sisnr(clean: np.array, enhanced: np.array):
        clean, enhanced = Metrics.check_shape(clean, enhanced)

        return si_snr(
            torch.from_numpy(enhanced).view(1, -1), torch.from_numpy(clean).view(1, -1)
        ).item()

    @staticmethod
    def sisnr_imp(clean: np.array, enhanced: np.array, noisy: np.array):
        clean, enhanced = Metrics.check_shape(clean, enhanced, retun_as_tensor=True)
        clean, noisy = Metrics.check_shape(
            clean.view(1, -1), noisy, retun_as_tensor=True
        )
        improvement = si_snr(enhanced.reshape(1, -1), clean.reshape(1, -1)).reshape(
            -1
        ) - si_snr(noisy.reshape(1, -1), clean.reshape(1, -1)).reshape(-1)

        return improvement.item()

    @staticmethod
    def dnsmos_p835(
        clean: torch.Tensor,
        enhanced: torch.Tensor,
        sr: int = 16000,
        personalized: bool = False,
        num_threads: int | None = None,
    ):
        """DNSMOS P.835 (SIG / BAK / OVR) plus P.808 on ``enhanced``.

        ``num_threads`` is the onnxruntime intra/inter-op thread count of the two
        DNSMOS sessions. Left ``None`` (all cores) it is right for one process; a
        worker pool must pass 1, because ``torch.set_num_threads(1)`` in the worker
        does not reach onnxruntime, so every worker would otherwise start a full
        set of threads and oversubscribe the machine.

        The sessions are built with onnxruntime's KleidiAI kernels turned off,
        which stops a per-clip memory leak; see ``_keep_dnsmos_off_kleidiai``.
        """
        del clean
        try:
            from torchmetrics.audio.dnsmos import (
                DeepNoiseSuppressionMeanOpinionScore,
            )
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "DNSMOS requires torchmetrics audio dependencies. "
                "Install with `uv sync`, or install librosa, onnxruntime, and requests."
            ) from exc

        key = (int(sr), bool(personalized), num_threads)
        if key not in _DNSMOS_METRICS:
            _keep_dnsmos_off_kleidiai()
            _DNSMOS_METRICS[key] = DeepNoiseSuppressionMeanOpinionScore(
                fs=int(sr),
                personalized=bool(personalized),
                device="cpu",
                num_threads=num_threads,
            )

        wav = _mono_audio_tensor(enhanced)
        score = _DNSMOS_METRICS[key](wav)
        names = ["dnsmos_p808", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovr"]
        return {name: float(value) for name, value in zip(names, score)}

    @staticmethod
    def f1_score(y_true: torch.Tensor, y_pred: torch.Tensor):
        y_true, y_pred = Metrics.check_shape(y_true, y_pred, retun_as_tensor=True)
        tp = torch.sum(torch.logical_and(y_pred, y_true))
        tn = torch.sum(
            torch.logical_and(torch.logical_not(y_pred), torch.logical_not(y_true))
        )
        fp = torch.sum(torch.logical_and(torch.logical_xor(y_pred, y_true), y_pred))
        fn = torch.sum(torch.logical_and(torch.logical_xor(y_pred, y_true), y_true))
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp + 1e-7)
        recall = tp / (tp + fn + 1e-7)

        f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
        f1 = f1.clamp(min=1e-7, max=1 - 1e-7)

        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
        }

    @staticmethod
    def noise_reduction(noisy: torch.Tensor, enhanced: torch.Tensor):
        noisy, enhanced = Metrics.check_shape(noisy, enhanced, retun_as_tensor=True)

        return 10 * torch.log10(
            torch.sum(enhanced ** 2, -1, keepdim=True)
            / torch.sum(noisy ** 2, -1, keepdim=True)
        )
