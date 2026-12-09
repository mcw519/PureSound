import math
import os
import random
import tempfile
from collections import OrderedDict
from itertools import count
from typing import List, NamedTuple, Optional, Tuple

import torch
import torchaudio

from puresound.audio.dsp import apply_linear, wav_resampling
from puresound.audio.impulse_response import (
    compute_drr_db,
    smear_direct_arrival,
    rand_add_2nd_filter_response,
    wav_apply_rir,
)
from puresound.audio.io import AudioIO
from puresound.audio.noise import add_bg_noise, add_bg_white_noise
from puresound.audio.rir.contracts import RIRAlgorithm, validate_rir_algorithm
from puresound.audio.room_simulator import RoomImpulseResponseSimulator
from puresound.audio.volume import rand_gain_distortion, wav_clipping
from puresound.utils import iter_files_recursive


class RirDetail(NamedTuple):
    """Which channel ``apply_rir`` used, and what is known about it.

    A plain 2-tuple by construction, so ``wav, (rir_id, info) = apply_rir(...)``
    unpacking works and ``info`` is a plain dict. Prefer
    ``result.detail.metadata`` over digging in that dict.
    """

    rir_id: str
    info: dict

    @property
    def metadata(self) -> Optional[dict]:
        """Realized placement of this channel (distance, DRR, RT60, lineage).

        None for folder RIRs, which carry no simulator/bank metadata.
        """
        return self.info.get("metadata") if isinstance(self.info, dict) else None


class RirApplied(NamedTuple):
    """Return of ``apply_rir``: the convolved waveform plus its channel detail.

    Also a plain 2-tuple, so ``wav, (rir_id, info) = ...`` unpacking works.
    """

    wav: torch.Tensor
    detail: RirDetail


class AudioEffectAugmentor:
    """
    Audio data augmentation on waveform.

    Includes:
        Noise:
            Background noise
            White Gaussian noise
        Reverberation:
            Full / Early / Direct
        Volume:
            Gain distortion
            Clipping distortion
        Sox effects:
            volume up/down
            speech up / slow down
            pitch shift
        Filters:
            Random Biquad Filter
            sample rate convert
            High-pass Filter

    Ex:
        augmentor = AudioAugmentor()
        augmentor._load_rir_from_folder(RIR_folder)
        wav = augmentor.apply_rir(wav)
    """

    def __init__(self, *, rir_algorithm: RIRAlgorithm = "legacy"):
        validate_rir_algorithm(rir_algorithm)
        self._rir_algorithm = rir_algorithm
        self.bg_noise = {}
        # [(keys, weight)] when noise comes from weighted sources; None = draw
        # uniformly over every file in `bg_noise`.
        self.bg_noise_groups = None
        self.rir = {}
        self.room_simulator = None
        self.room_bank = None
        self.room_bank_kind = None
        self._last_bank_kind = None
        self.drr_contrast = None
        self.direct_smear = None
        self.simulated_rir = OrderedDict()
        self.simulated_rir_cache_size = 32
        self.simulated_rir_counter = count()
        # Debug/introspection convenience: the metadata of the most recent
        # apply_rir call. Nothing in the library reads it -- callers take the
        # metadata off the return value (``RirApplied.detail.metadata``), which
        # is the only way to attribute it to a specific call. Kept because it is
        # useful when poking at an augmentor from a REPL or an eval script.
        # None for non-simulated RIRs.
        self._last_rir_meta: Optional[dict] = None

    def _cache_simulated_rir(self, rir_id: str, value: dict) -> None:
        self.simulated_rir[rir_id] = value
        self.simulated_rir.move_to_end(rir_id)
        while len(self.simulated_rir) > int(self.simulated_rir_cache_size):
            self.simulated_rir.popitem(last=False)

    def load_bg_noise_from_folder(self, folder: str, suffix: str = ".wav"):
        """load bg-noise from folder path"""
        self.bg_noise = self._load_wav_folder(folder, suffix=suffix)
        self.bg_noise_groups = None

    def load_bg_noise_sources(self, sources, suffix: str = ".wav"):
        """Load ``[(name, folder, weight)]`` as one pool drawn by source weight.

        Keys are prefixed with the source name, so two corpora that reuse a
        basename cannot overwrite each other's files in the pool.
        """
        self.bg_noise = {}
        groups = []
        for name, folder, weight in sources:
            found = self._load_wav_folder(folder, suffix=suffix)
            if not found:
                raise ValueError(f"noise source {name!r}: no {suffix} files under {folder}")
            keys = [f"{name}/{key}" for key in found]
            self.bg_noise.update({f"{name}/{key}": value for key, value in found.items()})
            groups.append((keys, float(weight)))
        self.bg_noise_groups = groups

    def _draw_noise_id(self) -> str:
        if self.bg_noise_groups is None:
            return random.sample(list(self.bg_noise.keys()), k=1)[0]
        keys, _ = random.choices(self.bg_noise_groups, weights=[w for _, w in self.bg_noise_groups], k=1)[0]
        return random.choice(keys)

    def load_rir_from_folder(self, folder: str, suffix: str = ".wav"):
        """load RIR from folder path"""
        self.rir = self._load_wav_folder(folder, suffix=suffix)

    def init_room_simulator(self, config: dict):
        """initialize physics-based shoebox RIR simulator."""
        simulator_config = dict(config)
        simulator_config.pop("used", None)
        simulator_config.pop("source_level", None)
        simulator_config.pop("pregenerated", None)
        self.room_simulator = RoomImpulseResponseSimulator(
            rir_algorithm=self._rir_algorithm, **simulator_config
        )

    def init_room_bank(self, config: dict):
        """Initialize a room bank, a release-recipe bank, or a union of banks.

        ``bank_type`` defaults to ``release`` when ``recipe_id`` is present,
        otherwise to ``room``. A ``banks`` list
        instead builds each entry the same way and serves them as one pool at
        the given ``weight``s (see UnionRoomBank).
        """
        from puresound.audio.rir.bank.loader import UnionRoomBank

        bank_config = dict(config)
        bank_config.pop("used", None)
        members = bank_config.pop("banks", None)
        if members is None:
            self.room_bank = self._build_room_bank(bank_config)
            self.room_bank_kind = self._last_bank_kind
            return

        if not isinstance(members, list) or not members:
            raise ValueError("pregenerated banks must be a non-empty list")
        shared = {
            key: value
            for key, value in bank_config.items()
            if key in {"usage_role"}
        }
        leftover = sorted(set(bank_config) - set(shared))
        if leftover:
            raise ValueError(
                "pregenerated banks list cannot be combined with per-bank "
                "options at the top level: " + ", ".join(leftover)
            )
        built = []
        for index, member in enumerate(members):
            member_config = dict(shared)
            member_config.update(member)
            name = str(member_config.pop("name", f"bank{index}"))
            weight = member_config.pop("weight", 1.0)
            built.append(
                {
                    "name": name,
                    "weight": weight,
                    "bank": self._build_room_bank(member_config),
                }
            )
        self.room_bank = UnionRoomBank(built)
        self.room_bank_kind = "union"

    def _build_room_bank(self, config: dict):
        """Build one bank from a single pregenerated config block."""
        from puresound.audio.rir.bank.loader import (
            PreGeneratedReleaseBank,
            PreGeneratedRoomBank,
        )

        bank_config = dict(config)
        bank_config.pop("used", None)
        requested_type = bank_config.pop("bank_type", None)
        usage_role = bank_config.pop("usage_role", None)
        bank_type = requested_type or (
            "release" if "recipe_id" in bank_config else "room"
        )
        if bank_type not in {"room", "release"}:
            raise ValueError("pregenerated bank_type must be 'room' or 'release'")
        if bank_type == "release":
            if usage_role not in {"train", "validation", "test"}:
                raise ValueError(
                    "release pregenerated bank requires usage_role to be one "
                    "of train, validation, or test"
                )
            if not str(bank_config.get("recipe_id", "")).strip():
                raise ValueError("release pregenerated bank requires recipe_id")
            if not str(bank_config.get("split", "")).strip():
                raise ValueError("release pregenerated bank requires an explicit split")
            if str(bank_config["split"]) != str(usage_role):
                raise ValueError(
                    "release pregenerated split must match its dataset usage_role"
                )
            bank = PreGeneratedReleaseBank(rir_algorithm=self._rir_algorithm, **bank_config)
        else:
            release_only = {
                "recipe_id",
                "release_manifest_name",
                "require_production",
                "production_decision_name",
                "usage_role",
                "audit",
                "audit_cache",
            }
            invalid = sorted(release_only.intersection(bank_config))
            if invalid:
                raise ValueError(
                    "room pregenerated bank received release-only options: "
                    + ", ".join(invalid)
                )
            bank = PreGeneratedRoomBank(rir_algorithm=self._rir_algorithm, **bank_config)
        self._last_bank_kind = bank_type
        return bank

    def sample_room_scene(self) -> Optional[dict]:
        if self.room_bank is not None:
            return self.room_bank.sample_scene()
        if self.room_simulator is None:
            return None
        return self.room_simulator.sample_scene()

    def init_drr_contrast(self, config: dict) -> None:
        """Enable DRR-contrast augmentation on freshly served RIR channels.

        Scales the reverberant tail (everything past the direct window) so a
        foreground channel gains DRR and a far-source channel loses it, which
        widens the near/far separation the model trains on. The direct sound is
        left alone, so under ``physical`` mixing a source keeps its direct level
        and its reverberant level moves.
        """
        options = dict(config)
        options.pop("used", None)
        mode = str(options.pop("mode", "random"))
        window_ms = float(options.pop("direct_window_ms", 2.5))
        if window_ms <= 0.0:
            raise ValueError("drr_contrast direct_window_ms must be positive")
        if mode == "random":
            prob = float(options.pop("prob", 0.5))
            near = options.pop("near_boost_db", [0.0, 4.0])
            far = options.pop("far_cut_db", [0.0, 4.0])
            if options:
                raise ValueError(f"unknown drr_contrast options: {sorted(options)}")
            if not 0.0 < prob <= 1.0:
                raise ValueError("drr_contrast prob must lie in (0, 1]")
            near = (float(near[0]), float(near[1]))
            far = (float(far[0]), float(far[1]))
            for low, high in (near, far):
                if low < 0.0 or high < low:
                    raise ValueError("drr_contrast ranges must satisfy 0 <= low <= high dB")
            self.drr_contrast = {
                "mode": "random",
                "prob": prob,
                "near_boost_db": near,
                "far_cut_db": far,
                "direct_window_ms": window_ms,
            }
        elif mode == "deterministic":
            # DRR shift as a FIXED function of the channel's realized distance:
            # shift = extra_db_per_decade * log10(distance / pivot_m). Negative
            # extra steepens the pool's distance->DRR gradient (near of the
            # pivot gains DRR, far of it loses), keeping one consistent mapping.
            # The random mode's per-draw jitter decouples DRR from distance,
            # which makes the model conservative.
            extra = float(options.pop("extra_db_per_decade"))
            pivot = float(options.pop("pivot_m", 1.0))
            if options:
                raise ValueError(f"unknown drr_contrast options: {sorted(options)}")
            if pivot <= 0.0:
                raise ValueError("drr_contrast pivot_m must be positive")
            self.drr_contrast = {
                "mode": "deterministic",
                "extra_db_per_decade": extra,
                "pivot_m": pivot,
                "direct_window_ms": window_ms,
            }
        else:
            raise ValueError("drr_contrast mode must be 'random' or 'deterministic'")

    def init_direct_smear(self, config: dict) -> None:
        """Store the direct-arrival smear knob. See DirectSmearConfig."""
        options = set(config) - {"used", "prob", "smear_ms_range"}
        if options:
            raise ValueError(f"unknown direct_smear options: {sorted(options)}")
        prob = config.get("prob")
        span = config.get("smear_ms_range")
        if prob is None or not 0.0 < float(prob) <= 1.0:
            raise ValueError(f"direct_smear prob must lie in (0, 1], got {prob}")
        if not span or float(span[0]) <= 0.0 or float(span[1]) < float(span[0]):
            raise ValueError(f"direct_smear smear_ms_range invalid: {span}")
        self.direct_smear = {"prob": float(prob),
                             "smear_ms_range": (float(span[0]), float(span[1]))}

    def _resample_rir(
        self,
        impulse: torch.Tensor,
        origin_sr: int,
        target_sr: int,
        metadata: Optional[dict],
    ) -> tuple[torch.Tensor, Optional[dict]]:
        impulse, _ = wav_resampling(
            wav=impulse, origin_sr=origin_sr, target_sr=target_sr, backend="sox"
        )
        if metadata is not None and self._rir_algorithm == "v2":
            metadata = dict(metadata)
            direct = metadata.get("direct_sample")
            if direct is not None:
                direct = round(direct * target_sr / origin_sr)
                direct = min(direct, impulse.shape[-1] - 1)
                metadata["direct_sample"] = direct
            metadata["drr_db"] = compute_drr_db(
                impulse, target_sr, metadata.get("drr_window_ms", 2.5), direct_index=direct
            )
        return impulse, metadata

    @staticmethod
    def _with_physical_gain(impaulse: torch.Tensor, rir_metadata: dict) -> dict:
        """Record the gain that returns this source to its level in the scene.

        ``wav_apply_rir`` divides every channel by its own peak. The channels
        of a rendered or simulated scene share one amplitude scale, so that
        peak is the gain taken away; a measured channel also needs the
        ``level_gain`` its bank reports, and has no physical gain without it.
        """
        level_gain = rir_metadata.get("level_gain", 1.0)
        return {
            **rir_metadata,
            "physical_gain": (
                None if level_gain is None else float(impaulse.abs().max()) * level_gain
            ),
        }

    def _apply_direct_smear(self, impaulse, sample_rate, rir_metadata):
        """Scramble the direct arrival's timing on a fraction of impulses.

        Applied where `_apply_drr_contrast` is, and for the same reason: BEFORE
        the impulse is cached under its `rir_id`. The target re-fetches that id to
        get the same room in a different window, so smearing here is what makes
        the ``early`` target the near component of the smeared ``full`` mixture.
        Smearing after the cache would give the two different impulses.

        The draw is inside the short circuit, so a disabled knob consumes no
        randomness and a recipe without it regenerates bit-identically.
        """
        if self.direct_smear is None:
            return impaulse, rir_metadata
        if random.random() >= self.direct_smear["prob"]:
            return impaulse, rir_metadata
        low, high = self.direct_smear["smear_ms_range"]
        smear_ms = random.uniform(low, high)
        meta = dict(rir_metadata or {})
        direct = meta.get("direct_sample")
        impaulse = smear_direct_arrival(
            impaulse, sample_rate, smear_ms=smear_ms, direct_index=direct
        )
        meta["direct_smear_ms"] = smear_ms
        if direct is not None:
            meta["drr_db"] = compute_drr_db(
                impaulse, sample_rate, meta.get("drr_window_ms", 2.5), direct_index=direct
            )
        return impaulse, meta

    def _apply_drr_contrast(
        self,
        impulse: torch.Tensor,
        sr: int,
        source_role: str,
        metadata: Optional[dict],
    ) -> tuple[torch.Tensor, Optional[dict]]:
        """Shift one fresh RIR channel's DRR by a sampled amount, exactly.

        Runs before the RIR enters the cache, so the clean-target reuse via
        rir_id sees the same impulse. Consumes NO randomness when the knob is
        off, so a recipe without it regenerates bit-identically. Only
        role-aware channels are touched; the tail boundary matches
        compute_drr_db's convention, so the shift lands exactly on the
        pipeline's own DRR measure.
        """
        if self.drr_contrast is None:
            return impulse, metadata
        if self.drr_contrast["mode"] == "deterministic":
            # Distance-keyed, role-free, RNG-free: the same channel always gets
            # the same shift, so the pool keeps ONE distance->DRR mapping.
            distance = (metadata or {}).get("source_receiver_distance")
            if distance is None or distance <= 0.0:
                return impulse, metadata
            shift_db = self.drr_contrast["extra_db_per_decade"] * math.log10(
                float(distance) / self.drr_contrast["pivot_m"]
            )
            if shift_db == 0.0:
                return impulse, metadata
        else:
            role = (source_role or "").lower()
            if role == "foreground":
                low, high = self.drr_contrast["near_boost_db"]
                sign = 1.0
            elif role in ("interferer", "media", "echo"):
                low, high = self.drr_contrast["far_cut_db"]
                sign = -1.0
            else:
                return impulse, metadata
            if random.random() >= self.drr_contrast["prob"]:
                return impulse, metadata
            shift_db = sign * random.uniform(low, high)
            if shift_db == 0.0:
                return impulse, metadata
        window_ms = self.drr_contrast["direct_window_ms"]
        direct = (metadata or {}).get("direct_sample")
        if direct is None:
            direct = int(impulse.abs().argmax())
        tail_start = direct + max(1, int(round(window_ms * 1e-3 * float(sr))))
        if tail_start >= impulse.shape[-1]:
            return impulse, metadata
        shifted = impulse.clone()
        shifted[..., tail_start:] *= 10.0 ** (-shift_db / 20.0)
        if isinstance(metadata, dict):
            metadata = dict(metadata)
            metadata["drr_contrast_shift_db"] = float(shift_db)
            if self._rir_algorithm == "v2":
                metadata["direct_sample"] = direct
                metadata["drr_window_ms"] = window_ms
                metadata["drr_db"] = compute_drr_db(
                    shifted, sr, window_ms, direct_index=direct
                )
            else:
                metadata["drr_db"] = compute_drr_db(shifted, sr, window_ms)
        return shifted, metadata

    def _load_wav_folder(self, folder: str, suffix: str = ".wav"):
        """load all waveform in folder, and split the waveform id to be key"""
        temp = {}
        for name, path in iter_files_recursive(folder, suffix):
            uttid = "_".join(name.split(".")[0:-1])
            temp[uttid] = {"wav_path": path}

        return temp

    def sox_volume_perturbed(self, wav: torch.Tensor, vol_ratio: float, sr: int):
        """
        Getting Sox volume adjustation by a specific parameter.

        Args:
            wav: input waveform tensor with time dimension in the last tensor shape, i.e., [..., L]
            vol_ratio: the ratio for volume up/down. The general range is in [0.125, 2]
            sr: waveform sampling rate

        Returns:
            waveform has been done volume adjusted.
        """
        # sox's ``vol <ratio>`` is a plain linear gain; the multiply is
        # exactly equivalent, and unlike sox it cannot clip.
        wav = wav * vol_ratio

        return wav, (vol_ratio)

    def sox_speed_perturbed(self, wav: torch.Tensor, speed: float, sr: int):
        """
        Getting Sox speed up/slow down adjustation by a specific parameter.

        Args:
            wav: input waveform tensor with time dimension in the last tensor shape, i.e., [..., L]
            speed: the ratio for speed up or slow down. The general range is in [0.8, 1.2]
            sr: waveform sampling rate

        Returns:
            waveform has been done speed up or slow down.
        """
        # sox's ``speed f`` then ``rate sr`` is one resampling: reinterpret
        # the clip at ``sr * f`` and convert back to ``sr``.  Length scales
        # by ``1 / f`` and pitch moves with it, as with sox's ``speed``.
        # Round, not truncate: speeds come from a float32 grid (0.95 arrives as
        # 0.94999999), and a truncated 15199 Hz shares no factor with 16000, so
        # the polyphase kernel grows to 16000 phases -- seconds and gigabytes
        # per clip. Rounded, 15200 Hz gives 20 phases.
        # The corpus-load resampler, not torchaudio's default: that one is
        # 3 dB down at 7 kHz and leaves images 8-30 dB below a tone above 6.4 kHz.
        wav, _ = wav_resampling(
            wav, origin_sr=max(1, round(sr * speed)), target_sr=sr, backend="sox"
        )

        return wav, (speed)

    def sox_pitch_perturbed(self, wav: torch.Tensor, shift_ratio: int, sr: int):
        """
        Getting Sox pitch shift adjustation by a specific parameter.

        Args:
            wav: input waveform tensor with time dimension in the last tensor shape, i.e., [..., L]
            shift_ratio: the value for shifting. The general range is in [-100, 100]
            sr: waveform sampling rate

        Returns:
            waveform has been done pitch shifted.
        """
        # sox's ``pitch`` argument is in cents, so 1200 bins per octave
        # keeps ``shift_ratio`` in sox's unit.  sox shifts with WSOLA; this
        # is a phase vocoder, so the artefacts differ from sox's.
        if int(shift_ratio) != 0:
            wav = torchaudio.functional.pitch_shift(
                wav,
                sample_rate=sr,
                n_steps=int(shift_ratio),
                bins_per_octave=1200,
            )

        return wav, (shift_ratio)

    def add_bg_noise(
        self,
        wav: torch.Tensor,
        snr_list: List,
        sr: int,
        dynamic_type: bool = False,
        noise_id: Optional[List[str]] = None,
        noise_transform=None,
        level_reference: str = "clip",
        min_segment_level_db: Optional[float] = None,
        segment_redraws: int = 10,
        overlay_db: Optional[float] = None,
    ):
        """
        Injected additive background noise with a SNR list.\n
        Numbers of augmented outputs must same as length of SNR list.

        Args:
            wav: input waveform tensor with time dimension in the last tensor shape, i.e., [..., L]
            snr_list: list of SNR ratio in dB
            sr: speech sample rate
            dynamic_type: if true, cascade 2 or more noises
            noise_id: which noise id would be used: the id this method returned
                (a string for one clip), or a list of ids (one, or two with ``dynamic_type``)
            noise_transform: optional callable applied to each loaded noise
                waveform BEFORE the SNR mixing (e.g. convolve it with a room
                channel so the noise shares the speech's acoustic space).
                None = the noise is mixed as loaded (dry).
            level_reference, min_segment_level_db, segment_redraws: where the
                noise level the SNR refers to is measured, and which windows of a
                longer noise are accepted; see ``puresound.audio.noise.add_bg_noise``.
            overlay_db: when set, a second noise drawn the same way is heard at
                the same time as the first, this many dB relative to it, and the
                SNR refers to the sum. Its draw comes after the first's.

        Returns:
            List of waveform has been add noise background
        """
        if noise_id is not None:
            assert isinstance(noise_id, (list, str))
        else:
            if self.bg_noise_groups is not None:
                noise_id = (
                    [self._draw_noise_id(), self._draw_noise_id()]
                    if dynamic_type
                    else self._draw_noise_id()
                )
            elif dynamic_type:
                noise_id = random.sample(list(self.bg_noise.keys()), k=2)
            else:
                noise_id = random.sample(list(self.bg_noise.keys()), k=1)[0]

        if dynamic_type:
            noise = [self._load_noise(i, sr) for i in noise_id]
        else:
            noise = [self._load_noise(noise_id[0] if isinstance(noise_id, list) else noise_id, sr)]
        if noise_transform is not None:
            noise = [noise_transform(n) for n in noise]

        overlay = None
        if overlay_db is not None:
            overlay_id = (
                self._draw_noise_id()
                if self.bg_noise_groups is not None
                else random.sample(list(self.bg_noise.keys()), k=1)[0]
            )
            overlay = [self._load_noise(overlay_id, sr)]
            if noise_transform is not None:
                overlay = [noise_transform(n) for n in overlay]

        noisy_speech, added_noise = add_bg_noise(
            wav=wav,
            noise=noise,
            snr_list=snr_list,
            level_reference=level_reference,
            min_segment_level_db=min_segment_level_db,
            segment_redraws=segment_redraws,
            overlay=overlay,
            overlay_db=overlay_db if overlay_db is not None else 0.0,
        )
        return noisy_speech, (added_noise, noise_id, snr_list)

    def _load_noise(self, noise_id: str, sr: int) -> torch.Tensor:
        bg_noise, noise_sr = AudioIO.open(f_path=self.bg_noise[noise_id]["wav_path"], normalized=False)
        if noise_sr != sr:
            bg_noise, noise_sr = wav_resampling(
                wav=bg_noise, origin_sr=noise_sr, target_sr=sr, backend="sox"
            )
        return bg_noise

    def add_bg_white_noise(
        self,
        wav: torch.Tensor,
        snr_list: List,
    ):
        """
        Injected additive background white noise with a SNR list.\n
        Numbers of augmented outputs must same as length of SNR list.

        Args:
            wav: input waveform tensor with time dimension in the last tensor shape, i.e., [..., L]
            snr_list: list of SNR ratio in dB
            sr: speech sample rate

        Returns:
            List of waveform has been add noise background
        """
        noisy_speech, noise = add_bg_white_noise(wav=wav, snr_list=snr_list)
        return noisy_speech, (noise, snr_list)

    def apply_rir(
        self,
        wav: torch.Tensor,
        rir_mode: str = "full",
        sr: int = 16000,
        rir_id: Optional[str] = None,
        room_scene: Optional[dict] = None,
        source_role: str = "source",
        distance_range_override: Optional[list[float]] = None,
    ) -> RirApplied:
        """
        Simulate reverberation data by convolue RIR in waveform by some specific paramters.

        Args:
            wav: input waveform tensor with time dimension in the last tensor shape, i.e., [..., L]
            rir_mode:
                full: the whole impulse response
                direct: arrivals through 6 ms after the direct sound
                early: arrivals through 50 ms after the direct sound
            sr: sample rate of ``wav``
            rir_id: replay this impulse response (a cached simulated/bank one, or a folder key)
                instead of drawing a new one
            room_scene: the scene a bank or simulator draws its channel in
            source_role: the role the channel is drawn for
            distance_range_override: replaces the role's distance range

        Returns:
            waveform has been convolved with RIR, and the RIR's id and details

        Raises:
            AssertionError: if rir_mode not in (full, direct, early)
        """
        rir_metadata = None
        if self.room_bank is not None and rir_id is None:
            # Pre-generated multi-source room bank. A bank scene reuses one room
            # across the foreground + interferers; without a scene (e.g. the
            # non-source-level reverb path) draw an ad-hoc room/channel.
            if isinstance(room_scene, dict) and room_scene.get("_bank"):
                bank_scene = room_scene
            else:
                bank_scene = self.room_bank.sample_scene()
            impaulse, rir_metadata, rir_file_sr = self.room_bank.select_channel(
                scene=bank_scene,
                source_role=source_role,
                distance_range_override=distance_range_override,
            )
            if rir_file_sr != sr:
                impaulse, rir_metadata = self._resample_rir(
                    impaulse, rir_file_sr, sr, rir_metadata
                )
            impaulse, rir_metadata = self._apply_drr_contrast(
                impaulse, sr, source_role, rir_metadata
            )
            impaulse, rir_metadata = self._apply_direct_smear(
                impaulse, sr, rir_metadata
            )
            rir_metadata = self._with_physical_gain(impaulse, rir_metadata)
            rir_id = f"bank-{next(self.simulated_rir_counter)}"
            self._cache_simulated_rir(rir_id, {
                "impulse": impaulse,
                "sample_rate": sr,
                "metadata": rir_metadata,
            })
        elif self.room_simulator is not None and rir_id is None:
            impaulse, rir_metadata = self.room_simulator.generate(
                sample_rate=sr,
                scene=room_scene,
                source_role=source_role,
                distance_range_override=distance_range_override,
            )
            impaulse, rir_metadata = self._apply_drr_contrast(
                impaulse, sr, source_role, rir_metadata
            )
            impaulse, rir_metadata = self._apply_direct_smear(
                impaulse, sr, rir_metadata
            )
            rir_metadata = self._with_physical_gain(impaulse, rir_metadata)
            rir_id = f"simulated-{next(self.simulated_rir_counter)}"
            self._cache_simulated_rir(rir_id, {
                "impulse": impaulse,
                "sample_rate": sr,
                "metadata": rir_metadata,
            })
        elif rir_id in self.simulated_rir:
            cached_rir = self.simulated_rir[rir_id]
            self.simulated_rir.move_to_end(rir_id)
            impaulse = cached_rir["impulse"]
            rir_metadata = cached_rir["metadata"]
            rir_sr = cached_rir["sample_rate"]
            if rir_sr != sr:
                impaulse, rir_metadata = self._resample_rir(
                    impaulse, rir_sr, sr, rir_metadata
                )
        else:
            if rir_id is None:
                rir_id = random.choice(list(self.rir.keys()))

            impaulse, rir_sr = AudioIO.open(self.rir[rir_id]["wav_path"])
            if rir_sr != sr:
                impaulse, rir_metadata = self._resample_rir(
                    impaulse, rir_sr, sr, rir_metadata
                )

        reverb_wav = wav_apply_rir(
            wav=wav,
            impaulse=impaulse,
            sample_rate=sr,
            rir_mode=rir_mode,
            direct_index=(rir_metadata or {}).get("direct_sample"),
            rir_algorithm=self._rir_algorithm,
        )
        self._last_rir_meta = rir_metadata
        return RirApplied(
            reverb_wav, RirDetail(rir_id, {"mode": rir_mode, "metadata": rir_metadata})
        )

    def apply_2nd_iir_response(
        self,
        wav: torch.Tensor,
        a_coeffs: Optional[torch.Tensor] = None,
        b_coeffs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        wav_aug, a_coeffs, b_coeffs = rand_add_2nd_filter_response(
            wav=wav, a=a_coeffs, b=b_coeffs
        )
        return wav_aug, (a_coeffs, b_coeffs)

    def apply_gain_distortion(self, wav: torch.Tensor, sr: int):
        destroyed_wav, gain_distortion_info = rand_gain_distortion(
            wav=wav, sample_rate=sr, return_info=True
        )
        return destroyed_wav, (gain_distortion_info)

    def apply_clipping_distortion(
        self, wav: torch.Tensor, min_quantile: float, max_quantile: float
    ):
        destored_wav = wav_clipping(
            wav=wav, min_quantile=min_quantile, max_quantile=max_quantile
        )
        return destored_wav, (min_quantile, max_quantile)

    def apply_src_effect(
        self, wav: torch.Tensor, sr: int, src_sr: int, src_backend: str
    ):
        src_wav, *src_info = wav_resampling(
            wav=wav, origin_sr=sr, target_sr=src_sr, backend=src_backend
        )
        if src_backend == "torchaudio":
            src_wav, *src_info = wav_resampling(
                wav=src_wav,
                origin_sr=src_sr,
                target_sr=sr,
                backend=src_backend,
                torch_backend_params=src_info[-1],
            )
        else:
            src_wav, *src_info = wav_resampling(
                wav=src_wav, origin_sr=src_sr, target_sr=sr, backend=src_backend
            )

        return src_wav, src_info

    def apply_hpf(self, wav: torch.Tensor, sr: int, cutoff_freq: int, q_factor: float):
        # A rumble filter is a transfer function, not a limiter: `biquad` is
        # built on `lfilter`, which clamps to [-1, 1] and exposes no way to say
        # otherwise. See `apply_linear` for why that has to be kept off a
        # mixture/target pair.
        hpf_wav = apply_linear(
            lambda w: torchaudio.functional.highpass_biquad(
                waveform=w, sample_rate=sr, cutoff_freq=cutoff_freq, Q=q_factor
            ),
            wav,
        )
        return hpf_wav, (cutoff_freq, q_factor)

    def apply_media_coloring(
        self,
        wav: torch.Tensor,
        sr: int,
        hp_cutoff: float,
        lp_cutoff: float,
        compress_power: Optional[float] = None,
    ):
        """Spectral coloring for media-device speech (TV / loudspeaker playback):
        band-limit to the speaker's passband, then optional light dynamic-range
        compression (broadcast chains are compressed). RMS is restored so the
        downstream SIR scaling is unaffected by the coloring itself.

        Args:
            wav: [C, T] waveform.
            sr: sample rate of wav.
            hp_cutoff / lp_cutoff: passband edges in Hz.
            compress_power: in (0, 1]; |x|^p waveshaping on the peak-normalized
                signal, 1.0 or None = no compression.
        """
        rms_in = wav.pow(2).mean().sqrt().clamp_min(1e-8)
        # Band-limiting is linear; the compressor below is the only nonlinearity
        # this stage is allowed to have. Without `apply_linear` the biquads clip
        # at full scale and the RMS restore at the end scales the damage back up
        # to the input level, hiding it -- a waveshaper wearing a filter's name.
        colored = apply_linear(
            lambda w: torchaudio.functional.highpass_biquad(
                waveform=w, sample_rate=sr, cutoff_freq=hp_cutoff, Q=0.707
            ),
            wav,
        )
        colored = apply_linear(
            lambda w: torchaudio.functional.lowpass_biquad(
                waveform=w, sample_rate=sr, cutoff_freq=lp_cutoff, Q=0.707
            ),
            colored,
        )
        if compress_power is not None and compress_power < 1.0:
            peak = colored.abs().amax().clamp_min(1e-8)
            norm = colored / peak
            colored = torch.sign(norm) * norm.abs().pow(compress_power) * peak
        rms_out = colored.pow(2).mean().sqrt().clamp_min(1e-8)
        colored = colored * (rms_in / rms_out)
        return colored, (hp_cutoff, lp_cutoff, compress_power)

    # File extension per codec.  TorchCodec's encoder exposes no codec knob
    # -- ``Encoder.add_audio`` takes no ``codec`` argument -- so the container
    # is the only way to select one, and each of these has the wanted codec as
    # its FFmpeg default.  The round trip goes through a real file because raw
    # g722 carries no header: the decoder can only identify it by extension,
    # and an in-memory tensor has none.  The file costs no measurable time
    # over encoding in memory.
    _CODEC_FORMAT = {
        "libopus": "opus",
        "g722": "g722",
    }

    # Seconds by which the round trip hands the signal back late.  An Ogg
    # stream records Opus's pre-skip and the decoder drops it; raw g722 has no
    # header to record the 22 samples (at its 16 kHz) its two filter banks cost.
    _CODEC_DELAY = {
        "libopus": 0.0,
        "g722": 22 / 16000,
    }

    def apply_codec(
        self,
        wav: torch.Tensor,
        sr: int,
        codec_name: str,
        bit_rate: Optional[int] = None,
    ):
        """Simulate VoIP/telephony codec by encoding then decoding.

        Args:
            wav: [C, T] waveform (C=1 for mono).
            sr: input sample rate. The codec may internally resample
                (e.g. g722 forces 16 kHz); the output is returned at ``sr``
                with the original length preserved, and in step with the
                input when ``sr`` is the codec's own rate (the resampling
                at any other rate adds a delay that is not removed).
            codec_name: one of ``apply_codec.supported_codecs()``.
            bit_rate: optional override (bits-per-second). Ignored when the
                codec has no bitrate knob (g722).
        """
        from torchcodec.decoders import AudioDecoder
        from torchcodec.encoders import AudioEncoder

        if codec_name not in self._CODEC_FORMAT:
            raise ValueError(
                f"Unsupported codec '{codec_name}'. Choose from "
                f"{sorted(self._CODEC_FORMAT)}."
            )

        original_length = wav.shape[-1]
        samples = wav.float()
        if samples.ndim == 1:
            samples = samples.unsqueeze(0)
        # The codec's delay is cut off the front below, so the signal comes
        # back in step with the one that went in; the zeros appended here are
        # what lets its last samples through.
        delay = int(round(self._CODEC_DELAY[codec_name] * sr))
        samples = torch.nn.functional.pad(samples, (0, delay))
        handle, path = tempfile.mkstemp(suffix=f".{self._CODEC_FORMAT[codec_name]}")
        os.close(handle)
        try:
            AudioEncoder(samples.contiguous(), sample_rate=sr).to_file(
                path, bit_rate=bit_rate
            )
            # ``sample_rate=sr`` undoes the rate the codec forced on the way in
            # (opus always encodes at 48 kHz), so the caller gets its own back.
            out = AudioDecoder(path, sample_rate=sr).get_all_samples().data
        finally:
            os.unlink(path)
        out = out[..., delay:]
        if out.shape[-1] >= original_length:
            out = out[..., :original_length]
        else:
            out = torch.nn.functional.pad(
                out, (0, original_length - out.shape[-1])
            )
        return out, (codec_name, bit_rate)

    @staticmethod
    def supported_codecs():
        return list(AudioEffectAugmentor._CODEC_FORMAT.keys())

    def apply_packet_loss(
        self,
        wav: torch.Tensor,
        sr: int,
        packet_ms: int = 20,
        loss_rate: float = 0.05,
    ):
        """Zero out random packet-sized chunks to mimic VoIP drop-outs.

        Args:
            wav: [C, T] waveform.
            sr: sample rate (Hz).
            packet_ms: packet duration in milliseconds. 20 ms is the WebRTC
                default; 60 ms is typical for low-bandwidth Opus.
            loss_rate: per-packet Bernoulli drop probability.
        """
        packet_samples = max(1, int(round(sr * packet_ms / 1000)))
        T = wav.shape[-1]
        n_packets = T // packet_samples
        if n_packets == 0 or loss_rate <= 0:
            return wav.clone(), (packet_ms, loss_rate, 0)
        drop_mask = torch.rand(n_packets) < loss_rate
        n_dropped = int(drop_mask.sum().item())
        if n_dropped == 0:
            return wav.clone(), (packet_ms, loss_rate, 0)
        out = wav.clone()
        idx = torch.nonzero(drop_mask, as_tuple=False).flatten().tolist()
        for i in idx:
            s = i * packet_samples
            e = s + packet_samples
            out[..., s:e] = 0.0
        return out, (packet_ms, loss_rate, n_dropped)
