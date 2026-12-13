"""Single Input Single Output (SISO) Lightning modules.

"Single input" counts *acoustic* observations: one noisy waveform in, one
enhanced waveform out. MISO (see ``miso.EncDecCondMaskBase``) is reserved for
the case where a second input is itself an *audio stream* that needs its own
front-end (e.g. an enrollment utterance for target-speaker extraction).

Use cases:
    EncDecMaskBase:
        - Mask based speech enhancement
        - Mapping based speech enhancement
    EncPredClassBase:
        - Speaker embedding
"""

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from puresound.audio.dsp import wav_resampling
from puresound.audio.io import AudioIO
from puresound.nnet.lobe.encoder import ConvEncDec
from puresound.nnet.masker import Masker

from .base import BaseLightningModule, invoke_loss
from .onset_guard import OnsetGuard
from .postprocess import Postprocessor, resolve as resolve_postprocess
from .presence_gate import PresenceGate


logger = logging.getLogger(__name__)


class EncDecMaskBase(BaseLightningModule):
    """Mask-based (or mapping-based) enhancement trainer.

    Structure:
        Wav -> Encoder -> Features -> Backbone -> Apply Mask -> Restore Features -> Decoder -> Wav

    Core args:
        encoder: STFT/Conv1D based encode/decode structure
        feats: feature transform between encoder and backbone
        backbone: model backbone that predicts the mask
        mask_type: mask domain (``real`` / ``complex`` / ``polar`` / ``mapping``...)
        preserve_waveform_length: cover the full input with ConvEncDec frames
            and return the original number of samples
        *_lr_factor: per-module learning-rate multipliers for the optimizer's
            parameter groups

    Optional training features (all off by default, each a config knob):
        train_vad_head_only + gate_head_lr_factor:
            freeze encoder/features/backbone (kept in eval so BatchNorm
            statistics and dropout stay fixed) and train only the backbone's
            frame-level VAD gate head.
        channel_consistency:
            with prob ``prob`` per training step, re-run the forward on a
            channel-perturbed copy of the mixture (smooth random EQ + gain =
            the physical form of a device recording chain, applied to the WHOLE
            signal so the near/far level contrast is preserved and the ideal
            complex ratio mask is invariant) and penalize the mask for changing
            -- the recording chain must not change the keep/suppress decision.

    Optional inference knobs (forward() args, no effect on training):
        dry_blend, spec_floor -- over-suppression relief; see forward().
    """

    # forward() reads this, also on a module restored or built without __init__.
    preserve_waveform_length = False

    def __init__(
        self,
        encoder: nn.Module,
        feats: nn.Module,
        backbone: nn.Module,
        mask_type: str = "complex",
        encoder_lr_factor: float = 1.0,
        feats_lr_factor: float = 1.0,
        backbone_lr_factor: float = 1.0,
        train_vad_head_only: bool = False,
        gate_head_lr_factor: float = 1.0,
        channel_consistency: Optional[dict] = None,
        paired_view_consistency: Optional[dict] = None,
        metric_gan: Optional[dict] = None,
        verbose: bool = False,
        preserve_waveform_length: bool = False,
    ):
        super().__init__(verbose=verbose)
        # --- core enhancement pipeline -------------------------------------
        self.encoder = encoder
        self.feats = feats
        self.backbone = backbone
        self.mask_type = mask_type.lower()
        self.encoder_lr_factor = encoder_lr_factor
        self.feats_lr_factor = feats_lr_factor
        self.backbone_lr_factor = backbone_lr_factor
        self.preserve_waveform_length = preserve_waveform_length

        # --- optional: gate-head-only training -----------------------------
        self.train_vad_head_only = bool(train_vad_head_only)
        self.gate_head_lr_factor = float(gate_head_lr_factor)
        if self.train_vad_head_only:
            vad_head = getattr(self.backbone, "vad_head", None)
            if vad_head is None:
                raise ValueError(
                    "train_vad_head_only=True requires an enabled backbone vad_head"
                )
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)
            for parameter in self.feats.parameters():
                parameter.requires_grad_(False)
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)
            for parameter in vad_head.parameters():
                parameter.requires_grad_(True)

        # --- optional: channel-perturbation mask consistency ----------------
        self.channel_consistency = (
            dict(channel_consistency)
            if channel_consistency and channel_consistency.get("enabled", False)
            else None
        )
        from .paired_views import PairedViewConsistencyConfig

        parsed_views = PairedViewConsistencyConfig.model_validate(paired_view_consistency or {})
        self.paired_view_consistency = parsed_views if parsed_views.enabled else None

        # --- optional: MetricGAN (a learned PESQ critic; see metric_gan.py) ---
        # Training-time only. The critic's weights ride in the checkpoint but
        # nothing at inference or in the streaming export reads them.
        from .metric_gan import MetricGanConfig

        parsed_gan = MetricGanConfig.model_validate(metric_gan or {})
        self.metric_gan = parsed_gan if parsed_gan.enabled else None
        self.metric_disc = None
        self._pesq_replay = None
        if self.metric_gan is not None:
            from puresound.nnet.lobe.metric_discriminator import MetricDiscriminator

            self.metric_disc = MetricDiscriminator(
                n_fft=self.metric_gan.n_fft, hop=self.metric_gan.hop, ndf=self.metric_gan.ndf
            )

    def train(self, mode: bool = True):
        """Keep the frozen separator deterministic during gate-only training.

        ``requires_grad=False`` does not stop BatchNorm running statistics or
        dropout from changing. Gate-only adaptation must preserve the exact
        separator, so frozen modules stay in eval while the VAD head follows
        the requested mode.
        """
        super().train(mode)
        if self.train_vad_head_only:
            self.encoder.eval()
            self.feats.eval()
            self.backbone.eval()
            self.backbone.vad_head.train(mode)
        return self

    def forward(
        self,
        wav: torch.Tensor,
        dry_blend: float = 1.0,
        spec_floor: float = 0.0,
        pcs: bool = False,
        postprocess: Optional[Postprocessor] = None,
        presence_gate: Optional[PresenceGate] = None,
        onset_guard: Optional[OnsetGuard] = None,
    ):
        """Run enhancement.

        Args:
            wav: noisy waveform, shape ``[N, T]`` (a leading singleton channel
                is squeezed away).
            dry_blend: inference-only over-suppression relief in ``(0, 1]``.
                ``1.0`` (default) is a no-op. Note it puts a hard ceiling under
                suppression -- see `Postprocessor.suppression_ceiling_db`.
            spec_floor: inference-only spectral floor in ``[0, 1)``. ``0.0``
                (default) is a no-op. Complex-mask models only; the other mask
                types raise.
            pcs: inference-only perceptual contrast stretching of the enhanced
                spectrum (`Postprocessor.stretch_spectrum`). ``False`` (default)
                is a no-op.
            postprocess: a built `Postprocessor`, as an alternative to the
                keywords above. Not both.
            presence_gate: a built `PresenceGate`, applied to the finished
                waveform. Needs a backbone that stashes its bottleneck, which
                this turns on for the duration of the call.
            onset_guard: a built `OnsetGuard`, applied LAST -- after the blend
                and after `presence_gate` -- because its job is to restore the
                dry input whatever the earlier stages did to it. Reads only the
                input waveform, so it needs nothing from the backbone. ``None``
                (default) is bit-identical to not having it.

        Returns:
            Enhanced waveform clamped to ``[-1, 1]``.
        """
        post = resolve_postprocess(postprocess, dry_blend, spec_floor, pcs)
        if presence_gate is not None and not hasattr(self.backbone, "last_bottleneck"):
            raise ValueError(
                f"presence_gate needs a backbone that exposes last_bottleneck; "
                f"{type(self.backbone).__name__} does not"
            )
        if wav.dim() != 2 and wav.shape[0] == 1:
            wav = wav.squeeze(0)

        encoder_input = wav
        if self.preserve_waveform_length and isinstance(self.encoder, ConvEncDec):
            # Strided analysis only consumes complete windows. Cover the dry signal
            # and the entire decay tail with analysis frames, including short clips.
            window, hop = self.encoder.win_length, self.encoder.hop_length
            length = wav.size(-1)
            extra = max(0, length - window)
            padding = window + extra + (-extra % hop) - length
            if padding:
                encoder_input = F.pad(wav, (0, padding))
        features = self.encoder(encoder_input)
        features, features_for_enhanced = self.feats(features)
        if presence_gate is not None:
            self.backbone.stash_bottleneck = True
        try:
            mask = self.backbone(features)
        finally:
            if presence_gate is not None:
                self.backbone.stash_bottleneck = False

        if self.mask_type in ["wiener", "mvdr"]:
            mask, ifc, cov = mask

        # Side output for the channel-consistency regularizer (training only;
        # overwritten by every forward, so read it right after the call).
        self.last_mask = mask

        if self.mask_type == "complex":
            # A backbone with a deep-filter residual head (`DPCRN(df_head=...)`)
            # leaves its taps here; None for every other backbone, which makes
            # this exactly the plain complex mask.
            enh = Masker.apply_complex_mask_with_df(
                tf_rep=features_for_enhanced,
                est_masks=mask,
                df_coefs=getattr(self.backbone, "last_df_coefs", None),
            )
            enh = post.floor_spectrum(enh, features_for_enhanced)
        elif self.mask_type == "deepfilter":
            post.reject_spec_floor("deepfilter")
            n_filter = mask.shape[2]
            n_order = int(mask.shape[1] / 2)
            enh = Masker.apply_df_on_reim(
                tf_rep=features_for_enhanced,
                est_masks=mask,
                num_feats=n_filter,
                order=n_order,
            )
        elif self.mask_type == "wiener":
            post.reject_spec_floor("wiener")
            n_order = int(ifc.shape[-1] / 2)
            enh = Masker.apply_complex_mask_on_reim(
                tf_rep=features_for_enhanced, est_masks=mask
            )
            enh_filter, n_bins = Masker.apply_wiener(
                tf_rep=features_for_enhanced, est_ifc=ifc, est_cov=cov, order=n_order
            )
            enh[:, :, :n_bins, :] = enh_filter[:, :, :n_bins, :]
        elif self.mask_type == "mvdr":
            post.reject_spec_floor("mvdr")
            n_order = int(ifc.shape[-1] / 2)
            enh = Masker.apply_complex_mask_on_reim(
                tf_rep=features_for_enhanced, est_masks=mask
            )
            enh_filter, n_bins = Masker.apply_mvdr(
                tf_rep=features_for_enhanced, est_ifc=ifc, est_cov=cov, order=n_order
            )
            enh[:, :, :n_bins, :] = enh_filter[:, :, :n_bins, :]
        elif self.mask_type == "mapping":
            post.reject_spec_floor("mapping")
            enh = mask
        else:
            raise ValueError(
                f"unknown mask_type {self.mask_type!r}; choose one of "
                "complex, deepfilter, wiener, mvdr, mapping."
            )

        enh = post.stretch_spectrum(enh, self.encoder.sr)
        enh = self._spec_to_wav(enh)
        if self.preserve_waveform_length:
            if enh.shape != encoder_input.shape:
                raise ValueError(
                    "waveform length preservation requires aligned SISO reconstruction"
                )
            enh = enh[..., : wav.size(-1)]
        enh = post.blend_waveform(enh, wav)
        if presence_gate is not None:
            # After the blend, deliberately: the gate has to be able to attenuate
            # past the ceiling the blend puts in, which is the whole reason it is
            # a gain and not a deeper blend.
            enh = presence_gate.apply(
                enh, self.backbone.last_bottleneck, hop=self.encoder.hop_length
            )
        if onset_guard is not None:
            # Last of all, for the mirror-image reason: the guard has to be able
            # to restore the whole dry input, and anything applied after it would
            # put back the very attenuation it just undid.
            enh = onset_guard.apply(enh, wav, hop=self.encoder.hop_length)
        return enh

    def _spec_to_wav(self, enh: torch.Tensor) -> torch.Tensor:
        """iSTFT an enhanced [N,2,F,T] spectrum back to a clamped waveform."""
        enh = self.feats.back_forward(enh)  # [N, CH, C, T]
        if enh.dim() == 4:
            enh = enh.permute(0, 2, 3, 1)
        else:
            enh = enh.squeeze(1)
        enh = self.encoder.inverse(enh)
        return torch.clamp_(enh, min=-1, max=1)

    def _random_channel_perturb(self, wav: torch.Tensor) -> torch.Tensor:
        """A random plausible recording chain applied to the whole mixture.

        Zero-phase smooth EQ (low-order random cosine series over frequency,
        larger swing at lower orders => tilt-like coloration) plus a per-row
        gain. Real positive H(f) scales every source in the mixture equally, so
        the ideal complex ratio mask is unchanged -- any mask change under this
        perturbation is channel sensitivity, which the consistency loss
        penalizes. No gradient flows through the perturbation itself."""
        cc = self.channel_consistency or {}
        eq_db = float(cc.get("eq_db", 6.0))
        gain_db = float(cc.get("gain_db", 4.0))
        n_orders = int(cc.get("eq_orders", 4))
        with torch.no_grad():
            n, t = wav.shape[0], wav.shape[-1]
            grid = torch.linspace(0.0, np.pi, t // 2 + 1, device=wav.device)
            curve = torch.zeros(n, grid.numel(), device=wav.device)
            for k in range(1, n_orders + 1):
                amp = (torch.rand(n, 1, device=wav.device) * 2.0 - 1.0) * (eq_db / k)
                curve = curve + amp * torch.cos(k * grid).unsqueeze(0)
            h = 10.0 ** (curve / 20.0)
            out = self._filter_via_fft(wav.view(n, -1), h, t)
            g = (torch.rand(n, 1, device=wav.device) * 2.0 - 1.0) * gain_db
            out = out * 10.0 ** (g / 20.0)
            return out.clamp(-1.0, 1.0).view_as(wav)

    #: How many times the FFT pair below has fallen back to the CPU. Read by
    #: tests; a run whose log fills with the warning is one whose rows have
    #: outgrown what the device can plan, not one with a flaky card.
    _fft_fallbacks = 0

    def _filter_via_fft(
        self, wav: torch.Tensor, h: torch.Tensor, n_samples: int
    ) -> torch.Tensor:
        """Apply a real gain curve in the frequency domain, surviving a failed plan.

        A device FFT allocates a plan sized by the transform, and a plan can fail
        to allocate on a busy device -- for a batch shape it has not seen before,
        or against a fragmented pool. That failure is transient and local: it says
        nothing about this row, and losing a whole run to it wastes every epoch
        before it. So the device is retried once with the caching allocator's
        blocks released, and then the same arithmetic runs on the CPU, which
        plans in host memory. The result is identical either way; only the
        latency of that one step differs.
        """
        try:
            return torch.fft.irfft(torch.fft.rfft(wav, dim=-1) * h, n=n_samples, dim=-1)
        except RuntimeError:
            pass
        if wav.is_cuda:
            torch.cuda.empty_cache()
            try:
                return torch.fft.irfft(
                    torch.fft.rfft(wav, dim=-1) * h, n=n_samples, dim=-1
                )
            except RuntimeError:
                pass
        # Counted on this class, never on ``type(self)``: the number is about
        # the device, so a subclass must not start its own tally.
        EncDecMaskBase._fft_fallbacks += 1
        logger.warning(
            "channel-consistency FFT fell back to the CPU (%d so far) for a "
            "%s batch: the device could not plan the transform.",
            EncDecMaskBase._fft_fallbacks, tuple(wav.shape),
        )
        spec = torch.fft.rfft(wav.cpu().float(), dim=-1) * h.cpu().float()
        return torch.fft.irfft(spec, n=n_samples, dim=-1).to(
            device=wav.device, dtype=wav.dtype
        )

    def compute_loss(
        self,
        enhanced: torch.Tensor,
        target: torch.Tensor,
        vad_target: torch.Tensor | None = None,
        batch: dict | None = None,
    ):
        # wav aligned length
        if enhanced.shape[-1] < target.shape[-1]:
            target = target[..., : enhanced.shape[-1]]
        else:
            enhanced = enhanced[..., : target.shape[-1]]

        # Per-row "target absent" mask. Rows whose reference is fully silent
        # come from the target-absent training path; routing them through
        # iSDR (in losses that declare `inactive_labels`) avoids the
        # degenerate 10*log10(0/X) explosion of vanilla SDR on zero refs.
        inactive_labels = target.abs().amax(dim=-1) == 0

        providers = self._loss_providers(
            enhanced=enhanced,
            target=target,
            vad_target=vad_target,
            batch=batch,
            inactive_labels=inactive_labels,
        )
        return self.reduce_losses(lambda loss: invoke_loss(loss, providers))

    def _loss_providers(
        self, *, enhanced, target, vad_target, batch, inactive_labels
    ) -> dict:
        """Everything this module can hand a loss, by name.

        A loss declares which of these it wants (`required_inputs`) and
        `invoke_loss` calls it with exactly those, in that order. One table, so
        "what a loss may ask for" has a single definition -- the test that checks
        every shipped loss against it reads this method rather than a second
        list that could drift from it.

        Callables, not values: a side output nothing asked for is never read off
        the backbone, and the background target is only synthesized when the loss
        that needs it is registered.
        """

        def side(name):
            # Produced during the forward() that precedes this call.
            return getattr(self.backbone, name, None)

        def background_vad_target():
            explicit = None if batch is None else batch.get("background_vad_target")
            # When no sample in the batch carries background speech the dataset
            # emits no `background_vad_reference` and the collate produces no
            # `background_vad_target` at all (it only zero-fills missing rows
            # when *some* row has it). An all-silent batch is a valid signal --
            # the background-activity target is simply all-zeros -- so
            # synthesize it rather than crashing the loss on a None target.
            logits = side("last_background_vad_logits")
            if explicit is None and logits is not None:
                return torch.zeros_like(logits)
            return explicit

        return {
            "enhanced": lambda: enhanced,
            "target": lambda: target,
            "batch": lambda: batch or {},
            "inactive_labels": lambda: inactive_labels,
            "vad_target": lambda: vad_target,
            "vad_logits": lambda: side("last_vad_logits"),
            "background_vad_logits": lambda: side("last_background_vad_logits"),
            "background_vad_target": background_vad_target,
            "dist_preds": lambda: side("last_dist_preds"),
            # `bottleneck` is the frequency-pooled [N, C, T] bottleneck
            # WITH its graph, materialized only when the backbone was built with
            # `backbone_args.expose_bottleneck: true`; `last_bottleneck` (the
            # detached inference stash the presence gate reads) is deliberately
            # a different attribute and a different switch. `identity_head`
            # hands over the module rather than a tensor, which is the one entry
            # in this table that does: the identity loss keeps a stop-gradient
            # EMA *copy of the head's weights* inside itself, so it needs the
            # head, and the alternative -- a second teacher head living on the
            # backbone -- would put non-trained weights in the checkpoint.
            "bottleneck": lambda: side("last_bottleneck_graph"),
            "identity_emb": lambda: side("last_identity_emb"),
            "identity_head": lambda: side("identity_head"),
            "proximity": lambda: side("last_proximity"),
        }

    def training_step(self, batch, batch_idx):
        batch = self.ensure_vad_targets(batch)
        noisy_speech = batch["noisy_speech"]
        clean_speech = batch["clean_speech"]
        enhanced_speech = self.forward(noisy_speech)
        total_loss, losses = self.compute_loss(
            enhanced=enhanced_speech,
            target=clean_speech,
            vad_target=batch.get("vad_target"),
            batch=batch,
        )

        # Capture the primary head tensor before either auxiliary forward
        # overwrites last_proximity. Loss terms for primary rows have already
        # been computed; auxiliary targets never enter compute_loss.
        pair_loss = self._paired_view_loss(batch, enhanced_speech)
        if pair_loss is not None:
            total_loss = total_loss + pair_loss

        if self.metric_gan is not None:
            total_loss = total_loss + self._metric_gan_loss(
                clean_speech, enhanced_speech, noisy=noisy_speech
            )

        # Channel-perturbation mask consistency (see __init__): the clean-view
        # mask is the (detached) teacher; the perturbed view learns to produce
        # the same mask despite the different "recording chain".
        #
        # The firing schedule MUST be rank-synchronized: the extra forward runs
        # SyncBatchNorm all-gathers, so a per-rank random draw here desyncs the
        # ranks' collective sequences and deadlocks DDP until the NCCL watchdog
        # kills the job. batch_idx is in lockstep across ranks -> deterministic
        # modulo schedule with the same average rate as `prob`.
        cc = self.channel_consistency
        if cc is not None:
            period = max(1, int(cc.get("period", 10)))
            fire = (batch_idx % period) < int(round(float(cc.get("prob", 0.0)) * period))
        else:
            fire = False
        if fire:
            mask_ref = getattr(self, "last_mask", None)
            if mask_ref is not None and torch.is_tensor(mask_ref):
                # Sub-batch: the perturbed-view forward keeps its activations
                # alive until backward ON TOP of the main forward's, so a
                # full-batch second pass can double peak memory. max_rows caps
                # the extra activation cost; a regularizer does not need the
                # full batch. Same rows on every rank (rank-synced schedule +
                # leading slice), so collectives stay aligned.
                k = int(cc.get("max_rows", 0)) or noisy_speech.shape[0]
                k = min(k, noisy_speech.shape[0])
                mask_ref = mask_ref[:k].detach()
                self.forward(self._random_channel_perturb(noisy_speech[:k]))
                cons_loss = nn.functional.l1_loss(self.last_mask, mask_ref)
                total_loss = total_loss + float(cc.get("weight", 1.0)) * cons_loss
                self.log("train_step_cons_loss", cons_loss, prog_bar=False,
                         sync_dist=False, on_step=True)

        # sync_dist stays False for the progress-bar metric on purpose: a
        # synced (all-reduced) metric read by the progress bar deadlocks DDP,
        # because the bar's refresh -- and thus the metric access that triggers
        # the all-reduce -- is not in lockstep across ranks, so one rank enters
        # the metric collective while the other is already at the next
        # iteration's collective. The displayed value is just this rank's loss.
        self.log("train_step_loss", total_loss, prog_bar=True, sync_dist=False)
        if self.verbose:
            if len(losses) != 1:
                for i in range(len(losses)):
                    self.log(
                        f"train_step_loss_{i}",
                        losses[i],
                        prog_bar=False,
                        sync_dist=False,
                        on_step=True,
                    )
        self.puresound_logging.update({"epoch_train_loss": total_loss.item()})
        return {"loss": total_loss}

    def _metric_gan_loss(
        self, clean: torch.Tensor, enhanced: torch.Tensor, noisy: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Discriminator term every step; generator term after the warm-up.

        Target-absent rows (silent clean) have no PESQ and are left out of both.
        ``noisy`` feeds the replay too when the config asks for noisy pairs.
        """
        from .metric_gan import PesqReplay, discriminator_loss, generator_loss

        cfg = self.metric_gan
        if self._pesq_replay is None:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            self._pesq_replay = PesqReplay(cfg, seed=1234 + rank)
        replay = self._pesq_replay
        n = min(clean.shape[-1], enhanced.shape[-1])
        clean, enhanced = clean[..., :n], enhanced[..., :n]
        active = clean.abs().amax(dim=-1) > 0
        clean_a, enhanced_a = clean[active], enhanced[active]

        replay.harvest()
        replay.submit(clean_a, enhanced_a)
        if cfg.noisy_pairs and noisy is not None:
            replay.submit(clean_a, noisy[..., :n][active])
        # The real term needs at least one row even on an all-absent batch, so
        # every critic parameter still gets a gradient on this rank.
        reference = clean_a if clean_a.shape[0] else clean[:1]
        d_loss, fake_mse = discriminator_loss(self.metric_disc, replay, reference, cfg.d_rows)
        loss = d_loss

        on = cfg.weight > 0 and self.global_step >= cfg.warmup_steps and clean_a.shape[0] > 0
        if on:
            g_loss, g_score = generator_loss(self.metric_disc, clean_a, enhanced_a)
            loss = loss + cfg.weight * g_loss
            self.log("train_metric_gan_g_score", g_score, prog_bar=False, sync_dist=False, on_step=True)
        self.log("train_metric_gan_d_loss", d_loss.detach(), prog_bar=False, sync_dist=False, on_step=True)
        if fake_mse is not None:
            self.log("train_metric_gan_fake_mse", fake_mse.detach(), prog_bar=False, sync_dist=False, on_step=True)
        self.log("train_metric_gan_buffer", float(len(replay.buffer)), prog_bar=False, sync_dist=False, on_step=True)
        return loss

    def on_train_end(self):
        if self._pesq_replay is not None:
            self._pesq_replay.close()

    def _paired_view_loss(self, batch, enhanced):
        if self.paired_view_consistency is None:
            return None
        from .paired_views import paired_view_loss

        return paired_view_loss(self, batch, enhanced, self.paired_view_consistency)

    def validation_step(self, batch, batch_idx):
        batch = self.ensure_vad_targets(batch)
        noisy_speech = batch["noisy_speech"]
        clean_speech = batch["clean_speech"]
        enhanced_speech = self.forward(noisy_speech)
        total_loss, losses = self.compute_loss(
            enhanced=enhanced_speech,
            target=clean_speech,
            vad_target=batch.get("vad_target"),
            batch=batch,
        )
        if len(losses) != 1:
            for i in range(len(losses)):
                self.log(
                    f"valid_step_loss_{i}",
                    losses[i],
                    prog_bar=False,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )
        self.log(
            "valid_step_loss",
            total_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return {"loss": total_loss}

    def test_step(self, batch, batch_idx):
        """Score the batch with every registered metric, each at its own sample rate."""
        batch = self.ensure_vad_targets(batch)
        noisy_speech = batch["noisy_speech"]
        clean_speech = batch["clean_speech"]
        input_sr = batch["sr"]
        enhanced_speech = self.forward(noisy_speech)

        # Move tensor to cpu
        clean_speech = clean_speech.cpu()
        noisy_speech = noisy_speech.cpu()
        enhanced_speech = enhanced_speech.cpu()
        input_sr = input_sr.cpu()

        # Compute each score in registered metrics funcs
        for name in sorted(self._metrics_func.keys()):
            # Avoid double resampling error
            _clean_speech = clean_speech.clone()
            _enhanced_speech = enhanced_speech.clone()
            if (
                self._metrics_func[name]["sr"] is not None
                and self._metrics_func[name]["sr"] != input_sr
            ):
                _clean_speech, _ = wav_resampling(
                    wav=_clean_speech,
                    origin_sr=input_sr,
                    target_sr=self._metrics_func[name]["sr"],
                    backend="sox",
                )
                _enhanced_speech, _ = wav_resampling(
                    wav=_enhanced_speech,
                    origin_sr=input_sr,
                    target_sr=self._metrics_func[name]["sr"],
                    backend="sox",
                )

            score = self._metrics_func[name]["func"](_clean_speech, _enhanced_speech)
            if isinstance(score, dict):
                self.puresound_logging.update(score)
            else:
                self.puresound_logging.update({name: score})

    def predict_step(self, batch, batch_idx):
        batch = self.ensure_vad_targets(batch)
        noisy_speech = batch["noisy_speech"]
        input_sr = batch["sr"]
        enhanced_speech = self.forward(noisy_speech)
        AudioIO.save(
            wav=enhanced_speech.detach().cpu(),
            f_path=f"{self.eval_output_folder_path}/{batch['name'][0]}.wav",
            sr=input_sr,
        )

    def get_total_param_groups(self):
        if self.train_vad_head_only:
            return {
                "gate_head": {
                    "params": self.backbone.vad_head.parameters(),
                    "lr_factor": self.gate_head_lr_factor,
                }
            }

        overall_params = {}
        overall_params["encoder"] = {
            "params": self.encoder.parameters(),
            "lr_factor": self.encoder_lr_factor,
        }
        overall_params["feats"] = {
            "params": self.feats.parameters(),
            "lr_factor": self.feats_lr_factor,
        }
        overall_params["backbone"] = {
            "params": self.backbone.parameters(),
            "lr_factor": self.backbone_lr_factor,
        }
        if self.metric_disc is not None:
            overall_params["metric_disc"] = {
                "params": self.metric_disc.parameters(),
                "lr_factor": self.metric_gan.lr_factor,
            }
        return overall_params


class EncPredClassBase(BaseLightningModule):
    """
    Structure:
        Wav -> Encoder -> Features -> Backbone -> Predict classes

    Args:
        encoder: STFT/Conv1D based encode/decode structure
        backbone: model backbone to predict classes
    """

    def __init__(
        self,
        encoder: nn.Module,
        feats: nn.Module,
        backbone: nn.Module,
        encoder_lr_factor: float = 1.0,
        feats_lr_factor: float = 1.0,
        backbone_lr_factor: float = 1.0,
        verbose: bool = False,
    ):
        super().__init__(verbose=verbose)
        # Model
        self.encoder = encoder
        self.feats = feats
        self.backbone = backbone

        # Parameter
        self.encoder_lr_factor = encoder_lr_factor
        self.feats_lr_factor = feats_lr_factor
        self.backbone_lr_factor = backbone_lr_factor

    def forward(self, wav: torch.Tensor):
        if wav.dim() != 2 and wav.shape[0] == 1:
            wav = wav.squeeze(0)

        features = self.encoder(wav)
        features, _ = self.feats(features)
        features = features.squeeze(1)
        pred = self.backbone(features)
        return pred

    def compute_loss(self, pred: torch.Tensor, target: torch.Tensor):
        return self.reduce_losses(lambda loss_func: loss_func(pred, target))

    def training_step(self, batch, batch_idx):
        noisy_speech = batch["noisy_speech"]
        target = batch["target"]
        pred = self.forward(noisy_speech)
        total_loss, losses = self.compute_loss(pred=pred, target=target)
        # sync_dist stays False for the progress-bar metric on purpose: a
        # synced (all-reduced) metric read by the progress bar deadlocks DDP,
        # because the bar's refresh -- and thus the metric access that triggers
        # the all-reduce -- is not in lockstep across ranks, so one rank enters
        # the metric collective while the other is already at the next
        # iteration's collective. The displayed value is just this rank's loss.
        self.log("train_step_loss", total_loss, prog_bar=True, sync_dist=False)
        if self.verbose:
            if len(losses) != 1:
                for i in range(len(losses)):
                    self.log(
                        f"train_step_loss_{i}",
                        losses[i],
                        prog_bar=False,
                        sync_dist=False,
                        on_step=True,
                    )
        self.puresound_logging.update({"epoch_train_loss": total_loss.item()})
        return {"loss": total_loss}

    def validation_step(self, batch, batch_idx):
        noisy_speech = batch["noisy_speech"]
        target = batch["target"]
        pred = self.forward(noisy_speech)
        total_loss, losses = self.compute_loss(pred=pred, target=target)
        if len(losses) != 1:
            for i in range(len(losses)):
                self.log(
                    f"valid_step_loss_{i}",
                    losses[i],
                    prog_bar=False,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )
        self.log(
            "valid_step_loss",
            total_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return {"loss": total_loss}

    def test_step(self, batch, batch_idx):
        """Score the batch with every registered metric."""
        noisy_speech = batch["noisy_speech"]
        target = batch["target"]
        pred = self.forward(noisy_speech)

        # Move tensor to cpu
        noisy_speech = noisy_speech.cpu()
        pred = pred.cpu()

        # Compute each score in registered metrics funcs
        for name in sorted(self._metrics_func.keys()):
            score = self._metrics_func[name]["func"](pred, target)
            self.puresound_logging.update({name: score})

    def predict_step(self, batch, batch_idx):
        noisy_speech = batch["noisy_speech"]
        pred = self.forward(noisy_speech)
        pred = nn.functional.normalize(pred, p=2, dim=1)
        if pred.shape[0] != 1:
            pred = pred.mean(dim=0, keepdim=True)
        pred = pred.squeeze()
        pred = (pred.cpu().numpy().astype("float32"),)
        np.savetxt(
            fname=f"{self.eval_output_folder_path}/{batch['name'][0]}.txt",
            X=pred,
            fmt="%5.11f",
        )

    def get_total_param_groups(self):
        overall_params = {}
        overall_params["encoder"] = {
            "params": self.encoder.parameters(),
            "lr_factor": self.encoder_lr_factor,
        }
        overall_params["feats"] = {
            "params": self.feats.parameters(),
            "lr_factor": self.feats_lr_factor,
        }
        overall_params["backbone"] = {
            "params": self.backbone.parameters(),
            "lr_factor": self.backbone_lr_factor,
        }
        for i in range(len(self.loss_func_list)):
            overall_params[f"loss{i}"] = {
                "params": self.loss_func_list[i].parameters(),
                "lr_factor": 1.0,
            }
        return overall_params
