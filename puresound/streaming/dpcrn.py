"""Per-frame streaming + ONNX export for the DPCRN backbone.

Mirrors ``puresound/streaming/dparn.py`` (both backbones subclass the same
``Unet`` base, so the encoder/decoder stepping, state layout, feature/mask/iSTFT
front-end, export and manifest are identical). The ONLY structural difference is
the bottleneck block: DPCRN's intra path is a bidirectional LSTM over the
frequency axis (time-independent, carries no cross-frame state), whereas DPARN
uses self-attention. The inter path (unidirectional LSTM over time) is the same
``SingleRNN`` and is the only operator whose ``(h, c)`` must persist across frames.

Look-ahead: a down path with ``delay=[1,1,1]`` and ``transpose_delay=False``
peeks three future frames (30 ms at hop 160). The per-frame graph reproduces the
offline forward up to that fixed output delay (checked by the full-utterance
parity test); the runtime supplies the future frames via its ring buffer, so the
streamed output is the offline result delayed by that many frames.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from puresound.nnet.dpcrn import DPCRN
from puresound.nnet.lobe.multiframe import deep_filter_residual
from puresound.nnet.lobe.ssm import MambaInter, selective_state_step
from puresound.nnet.masker import Masker
from puresound.streaming.native.ssm import fused_ssm_step
from puresound.streaming.recurrent import fuse_lstm_weights, lstm_step

# The ORT runtime is fully manifest-driven (dispatched by processor
# "stft_frame_ort", state read from JSON), so the DPARN runtime handles a DPCRN
# manifest unchanged. Re-exported under a DPCRN name for callers/CLIs.
from puresound.streaming.base import (
    IDENTITY,
    OnsetGuard,
    Postprocessor,
    StreamingFrameModelBase,
    StreamingOrt,
    StreamingVariant,
    as_list,
    export_streaming_onnx,
    load_streaming_model,
    require,
)


@dataclass
class DpcrnStreamingState:
    down_caches: list[torch.Tensor]
    up_caches: list[torch.Tensor]
    h_states: list[torch.Tensor]
    c_states: list[torch.Tensor]
    # Look-ahead streaming extras (empty / None for a causal model, delay=[0,0,0]).
    # skip_caches: per-up-layer FIFO delay lines that re-align each U-Net skip with
    #   the main path's cumulative bottleneck latency.
    # noisy_cache: delay line for the mask-application spectrum (delay = bottleneck).
    # counter: frame index; gates the inter-LSTM state to zero during the startup
    #   warmup so the causal down-path's phantom frames never contaminate it.
    skip_caches: list[torch.Tensor] = field(default_factory=list)
    noisy_cache: torch.Tensor | None = None
    counter: torch.Tensor | None = None
    # Auxiliary presence heads, when the config enables them. Each contributes
    # (ema, conv_cache, count); flattened in head order, near before background.
    head_states: list[tuple] = field(default_factory=list)
    # Deep-filter residual (`DPCRN(df_head=...)`): the K - 1 most recent frames of
    # the ALIGNED noisy low band, oldest first -- the filter's only memory.
    df_cache: torch.Tensor | None = None


def validate_streaming_dpcrn_config(config: dict[str, Any]) -> dict[str, Any]:
    dataset = config.get("dataset", {})
    model = config.get("model", {})
    encoder = model.get("encoder", {})
    features = model.get("features", {})
    backbone = model.get("backbone", {})
    encoder_args = encoder.get("encoder_args", {})
    backbone_args = backbone.get("backbone_args", {})

    require(dataset.get("target_sample_rate") == 16000, "streaming DPCRN requires dataset.target_sample_rate=16000")
    require(encoder.get("type") == "ConvEncDec", "streaming DPCRN requires ConvEncDec encoder")
    require(str(encoder_args.get("win_type", "")).lower() == "hann", "streaming DPCRN requires a Hann window")
    require(encoder_args.get("sr") == 16000, "streaming DPCRN requires encoder sr=16000")
    require(encoder_args.get("fmax") == 8000, "streaming DPCRN requires encoder fmax=8000")
    require(encoder_args.get("trainable") is False, "streaming DPCRN requires a fixed Hann frontend: encoder.trainable=False")

    fft_length = int(encoder_args.get("fft_length", 512))
    win_length = int(encoder_args.get("win_length", fft_length))
    hop_length = int(encoder_args.get("hop_length", win_length // 4))
    require(win_length <= fft_length, "win_length must be <= fft_length")
    require(hop_length > 0, "hop_length must be positive")

    require(features.get("feats_type") == "complex", "streaming DPCRN requires complex features")
    require(features.get("drop_stft_first_bin") is True, "streaming DPCRN requires drop_stft_first_bin=True")
    require(features.get("trainable") is False, "streaming DPCRN requires features.trainable=False")
    require(not features.get("include_specaug", False), "streaming DPCRN does not support specaug")

    require(backbone.get("type") == "DPCRN", "streaming DPCRN requires a DPCRN backbone")
    require(
        backbone_args.get("input_dim") == fft_length // 2,
        f"streaming DPCRN requires input_dim == fft_length // 2 ({fft_length // 2}), "
        f"got {backbone_args.get('input_dim')}",
    )
    # bN2d (BatchNorm2d) is allowed: in eval() it applies fixed running stats
    # per (freq,time) location, so it is frame-independent (no cross-time state).
    require(backbone_args.get("norm_type") in {"cLN", "iLN", "bN2d"}, "streaming DPCRN requires cLN/iLN/bN2d normalization")
    require(not backbone_args.get("skip_conv", False), "streaming DPCRN currently expects skip_conv=False")
    require(all(v == 1 for v in as_list(backbone_args.get("stride_t", []))), "streaming DPCRN requires stride_t=1 for every down layer")
    require(all(v == 1 for v in as_list(backbone_args.get("dilation_t", []))), "streaming DPCRN requires dilation_t=1 for every down layer")

    # Causality note (non-blocking). delay=[0,0,0] streams bit-exact with ZERO
    # latency. A look-ahead down-path (delay>0) is also supported and bit-exact,
    # but the streamed output carries a fixed algorithmic latency of D = sum(delay)
    # frames -- the frame model buffers the future frames via extra state (U-Net
    # skip delay lines + noisy-spectrum delay) and gates the inter-LSTM during the
    # D-frame startup warmup. transpose_delay must stay False; transpose_delay=True
    # makes the decoder anti-causal (uses future frames) and breaks streaming parity.
    import warnings

    delay = as_list(backbone_args.get("delay", []))
    if not all(v == 0 for v in delay):
        warnings.warn(
            f"delay={backbone_args.get('delay')} (look-ahead): streams bit-exactly but with a fixed "
            f"algorithmic latency of {sum(int(v) for v in delay)} frames (~{sum(int(v) for v in delay) * hop_length / 16:.0f} ms at "
            f"hop {hop_length}); the exported graph carries extra look-ahead buffering state.",
            stacklevel=2,
        )
    if backbone_args.get("transpose_delay") is True:
        warnings.warn(
            "transpose_delay=True makes the decoder anti-causal (uses future frames) and breaks "
            "streaming parity. Use transpose_delay=False.",
            stacklevel=2,
        )

    freq_bins = fft_length // 2 + 1
    return {
        "sample_rate": 16000,
        "fft_length": fft_length,
        "win_length": win_length,
        "hop_length": hop_length,
        "freq_bins": freq_bins,
        "feature_bins": freq_bins - 1,
    }


class StreamingDpcrnFrameModel(StreamingFrameModelBase):
    """One-frame DPCRN feature model with explicit streaming state."""

    def __init__(self, system_model: nn.Module):
        super().__init__()
        require(hasattr(system_model, "backbone"), "system model must expose a DPCRN backbone")
        require(hasattr(system_model, "feats"), "system model must expose a feature encoder")
        require(system_model.mask_type == "complex", "streaming DPCRN supports complex masking only")
        require(isinstance(system_model.backbone, DPCRN), "streaming frame model requires a DPCRN backbone")
        self.system_model = system_model
        self.backbone: DPCRN = system_model.backbone
        self.feats = system_model.feats
        # DPCRN keeps its two DPRNN blocks as separate attributes (not a ModuleList).
        self.blocks = [self.backbone.dprnn_block1, self.backbone.dprnn_block2]
        self.frequency_major = False
        self.native_ssm = False
        # inter_type "lstm+mamba" carries FOUR state tensors per block (LSTM h/c
        # plus the SSM's conv cache and h) against the two ports this manifest
        # layout exposes. Refuse it rather than stream the LSTM branch alone,
        # which would silently export a different model than the one trained.
        if any(getattr(b, "inter_ssm", None) is not None for b in self.blocks):
            raise NotImplementedError(
                "streaming export does not support inter_type='lstm+mamba' yet "
                "(the parallel SSM branch needs its own state ports); export the "
                "single-path 'lstm' or 'mamba' variant"
            )
        self.n_down = len(self.backbone.cnn_down)
        self.n_up = len(self.backbone.cnn_up)
        self.n_blocks = len(self.blocks)

        # Look-ahead streaming geometry. Each down layer peeks `delay[i]` future
        # frames (offline right time-pad); the causal per-frame step realises that
        # as a fixed output delay. Cumulative look-ahead at down layer k = cum[k];
        # the bottleneck (and thus the whole main path) is delayed by D = cum[-1].
        # A U-Net skip from down layer k must be delayed by (D - cum[k]) to line up
        # with the main path at the up layer that consumes it. delay=[0,0,0] => all
        # zero => the causal fast path (no extra state, no warmup gate).
        delay_cfg = [int(v) for v in as_list(getattr(self.backbone, "delay", [0] * self.n_down))]
        cum, run = [], 0
        for d in delay_cfg[: self.n_down]:
            run += d
            cum.append(run)
        self.bottleneck_delay = cum[-1] if cum else 0
        # up layer i consumes skip[-i-1] == down layer (n_down-1-i)
        self.skip_delay = [self.bottleneck_delay - cum[self.n_down - 1 - i] for i in range(self.n_up)]
        self.skip_delay_layers = [i for i in range(self.n_up) if self.skip_delay[i] > 0]
        self.is_lookahead = self.bottleneck_delay > 0
        self.warmup_frames = self.bottleneck_delay
        # Algorithmic output latency in frames (0 for a causal model).
        self.streaming_delay = self.bottleneck_delay
        # Auxiliary heads reading the bottleneck. Training-only for the mask, but
        # exportable as side information; dist_head is deliberately excluded --
        # it is utterance-pooled and has no per-frame meaning.
        self.heads = [
            (name, getattr(self.backbone, name))
            for name in ("vad_head", "background_vad_head")
            if getattr(self.backbone, name, None) is not None
        ]
        # Deep-filter residual head: taps the second-to-last up layer, and its
        # filter reads K - 1 past frames of the noisy low band (one extra port).
        self.df_head = getattr(self.backbone, "df_head", None)
        self.eval()

    @property
    def extra_output_names(self) -> list[str]:
        return [f"{name.replace('_head', '')}_logit" for name, _ in self.heads]

    def _head_state_names(self, prefix: str = "") -> list[str]:
        out = []
        for name, _ in self.heads:
            stem = name.replace("_head", "")
            out += [f"{prefix}{stem}_ema", f"{prefix}{stem}_conv_cache",
                    f"{prefix}{stem}_count"]
        return out

    def _extra_state_names(self, prefix: str = "") -> list[str]:
        """The lookahead variant's extra ports: one skip cache per delayed
        layer, the delayed noisy frame, and the warm-up counter; then the
        deep-filter history, then the head triples."""
        names: list[str] = []
        if self.is_lookahead:
            names += [f"{prefix}skip_cache_{i}" for i in self.skip_delay_layers]
            names.append(f"{prefix}noisy_cache")
            names.append(f"{prefix}counter")
        if self.df_head is not None:
            names.append(f"{prefix}df_cache")
        return names + self._head_state_names(prefix)

    def initial_state(self, batch_size: int = 1, device: torch.device | str = "cpu") -> DpcrnStreamingState:
        device = torch.device(device)
        dtype = next(self.parameters()).dtype
        down_freqs, up_freqs = self.backbone.shape_info()
        down_caches = []
        for i, layer in enumerate(self.backbone.cnn_down):
            conv = layer[1]
            cache_t = int(conv.kernel_size[1] - 1)
            down_caches.append(
                torch.zeros(batch_size, conv.in_channels, down_freqs[i], cache_t, dtype=dtype, device=device)
            )

        up_caches = []
        for i, layer in enumerate(self.backbone.cnn_up):
            conv = layer[0]
            up_caches.append(
                torch.zeros(batch_size, conv.out_channels, up_freqs[i + 1], 1, dtype=dtype, device=device)
            )

        # The recurrent state is one per frequency position the temporal model
        # actually sees. Outer banding changes both DPRNN paths; mamba_context
        # changes only the temporal path, and each block owns that projection.
        band = getattr(self.backbone, "band_bottleneck", None)
        h_states = []
        c_states = []
        for block in self.blocks:
            context = getattr(block, "context_bottleneck", None)
            bottleneck_freq = (
                context.n_bands if context is not None
                else band.n_bands if band is not None
                else down_freqs[-1]
            )
            inter = block.inter_rnn
            if hasattr(inter, "rnn"):
                hidden_size = inter.hidden_size
                state_shape = (1, batch_size * bottleneck_freq, hidden_size)
                h_states.append(torch.zeros(state_shape, dtype=dtype, device=device))
                c_states.append(torch.zeros(state_shape, dtype=dtype, device=device))
            else:
                # MambaInter: (conv cache, ssm h) ride the (h, c) ports -- the
                # runtime is port-name-driven and shape-agnostic, so the LSTM
                # and Mamba exports share one manifest layout.
                conv_c, ssm_h = inter.initial_stream_state(
                    batch_size * bottleneck_freq, device=device, dtype=dtype)
                h_states.append(conv_c)
                c_states.append(ssm_h)

        skip_caches: list[torch.Tensor] = []
        noisy_cache = None
        counter = None
        if self.is_lookahead:
            skip_shapes, noisy_shape = self._delay_line_shapes(batch_size, down_freqs)
            for i in self.skip_delay_layers:
                c, f = skip_shapes[i]
                skip_caches.append(
                    torch.zeros(batch_size, c, f, self.skip_delay[i], dtype=dtype, device=device)
                )
            nc, nf = noisy_shape
            noisy_cache = torch.zeros(batch_size, nc, nf, self.bottleneck_delay, dtype=dtype, device=device)
            counter = torch.zeros(1, dtype=dtype, device=device)
        head_states = [
            head.initial_stream_state(batch_size=batch_size, device=device, dtype=dtype)
            for _, head in self.heads
        ]
        df_cache = None
        if self.df_head is not None:
            in_ch = self.backbone.cnn_down[0][1].in_channels
            df_cache = torch.zeros(batch_size, in_ch, self.df_head.bins,
                                   self.df_head.order - 1, dtype=dtype, device=device)
        return DpcrnStreamingState(down_caches, up_caches, h_states, c_states,
                                   skip_caches, noisy_cache, counter, head_states, df_cache)

    def _delay_line_shapes(self, batch_size, down_freqs):
        """(channels, freq) of each up-layer skip tensor and of the mask-application
        spectrum, captured from a dummy down-pass (robust to config geometry)."""
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device
        in_ch = self.backbone.cnn_down[0][1].in_channels
        dummy = torch.zeros(batch_size, in_ch, down_freqs[0], 1, dtype=dtype, device=device)
        with torch.no_grad():
            x = self.backbone.input_norm(dummy)
            skip = [x]
            state = DpcrnStreamingState(
                [torch.zeros(batch_size, l[1].in_channels, down_freqs[i], int(l[1].kernel_size[1] - 1),
                             dtype=dtype, device=device) for i, l in enumerate(self.backbone.cnn_down)],
                [], [], [],
            )
            for i, layer in enumerate(self.backbone.cnn_down):
                x, _ = self._down_step(layer, x, state.down_caches[i])
                skip.append(x)
        skip_shapes = {}
        for i in range(self.n_up):
            t = skip[-i - 1]
            skip_shapes[i] = (t.shape[1], t.shape[2])
        # mask-application spectrum == features_for_enhanced, same [C, F] as features
        noisy_shape = (in_ch, down_freqs[0])
        return skip_shapes, noisy_shape

    def _state_to_tuple(self, state: DpcrnStreamingState) -> tuple[torch.Tensor, ...]:
        tensors = list(state.down_caches + state.up_caches + state.h_states + state.c_states)
        if self.is_lookahead:
            tensors += list(state.skip_caches)
            tensors.append(state.noisy_cache)
            tensors.append(state.counter)
        if self.df_head is not None:
            tensors.append(state.df_cache)
        for triple in state.head_states:
            tensors += list(triple)
        return tuple(tensors)

    def state_from_tensors(self, tensors: Sequence[torch.Tensor]) -> DpcrnStreamingState:
        n_down = self.n_down
        n_up = self.n_up
        n_blocks = self.n_blocks
        tensors = list(tensors)
        base = n_down + n_up + 2 * n_blocks
        skip_caches: list[torch.Tensor] = []
        noisy_cache = None
        counter = None
        cursor = base
        if self.is_lookahead:
            n_skip = len(self.skip_delay_layers)
            skip_caches = tensors[cursor : cursor + n_skip]
            noisy_cache = tensors[cursor + n_skip]
            counter = tensors[cursor + n_skip + 1]
            cursor += n_skip + 2
        df_cache = None
        if self.df_head is not None:
            df_cache = tensors[cursor]
        # Head triples come last, in `_head_state_names` order.
        n_head_ports = 3 * len(self.heads)
        head_flat = tensors[len(tensors) - n_head_ports:] if n_head_ports else []
        head_states = [tuple(head_flat[3 * i : 3 * i + 3]) for i in range(len(self.heads))]
        return DpcrnStreamingState(
            down_caches=tensors[:n_down],
            up_caches=tensors[n_down : n_down + n_up],
            h_states=tensors[n_down + n_up : n_down + n_up + n_blocks],
            c_states=tensors[n_down + n_up + n_blocks : base],
            skip_caches=skip_caches,
            noisy_cache=noisy_cache,
            counter=counter,
            head_states=head_states,
            df_cache=df_cache,
        )

    def check_cpu_optimization(self, *, native_ssm: bool = False) -> None:
        """Raise if `enable_cpu_optimization` cannot reproduce these blocks."""
        for block in self.blocks:
            require(getattr(block, "intra_type", "lstm") == "lstm",
                    "CPU optimization requires an intra LSTM")
            inter = block.inter_rnn
            require(isinstance(inter, MambaInter) or (
                hasattr(inter, "rnn") and isinstance(inter.rnn, nn.LSTM)
                and inter.rnn.num_layers == 1 and not inter.rnn.bidirectional
                and inter.rnn.proj_size == 0 and inter.rnn.bias
            ), "CPU optimization requires Mamba or a single-layer inter LSTM")
            require(not native_ssm or isinstance(inter, MambaInter),
                    "native SSM fusion requires a Mamba inter path; use portable for LSTM")

    def enable_cpu_optimization(self, *, native_ssm: bool = False) -> None:
        """Keep [frequency, channel] through the two recurrent blocks (batch=1).

        This preserves checkpoint parameters and all streaming state ports.
        Call it after the weights are loaded: the inter-LSTM projections are
        fused here, once, instead of on every frame.
        Other backbones retain their existing export path.
        """
        self.check_cpu_optimization(native_ssm=native_ssm)
        self.frequency_major = True
        self.native_ssm = native_ssm
        self.ssm_recurrence = fused_ssm_step if native_ssm else selective_state_step
        for i, block in enumerate(self.blocks):
            if hasattr(block.inter_rnn, "rnn"):
                weight, bias = fuse_lstm_weights(block.inter_rnn.rnn)
                self.register_buffer(f"inter_lstm_weight_{i}", weight, persistent=False)
                self.register_buffer(f"inter_lstm_bias_{i}", bias, persistent=False)
        band = getattr(self.backbone, "band_bottleneck", None)
        self.optimized_freq = band.n_bands if band is not None else self.backbone.shape_info()[0][-1]
        self.optimized_channels = self.backbone.cnn_down[-1][1].out_channels

    def _dprnn_frequency_step(self, i, x, h, c):
        # x [F,C]; the intra RNN scans F, the inter SSM advances one frame.
        # Keep projections and band maps two-dimensional so ORT uses GEMM
        # without batching reshapes. Only the LSTM needs its batch axis.
        block = self.blocks[i]
        xi, _ = block.intra_rnn.rnn(x.unsqueeze(0))
        xi = xi.reshape(self.optimized_freq, -1)
        xi = block.intra_rnn.proj(block.intra_rnn.drop(xi))
        x = x + block.intra_norm(xi)
        residual = x
        context = getattr(block, "context_bottleneck", None)
        if context is not None:
            x = torch.matmul(context.pool, x)
        inter = block.inter_rnn
        if hasattr(inter, "rnn"):
            y, next_h, next_c = lstm_step(getattr(self, f"inter_lstm_weight_{i}"),
                                          getattr(self, f"inter_lstm_bias_{i}"), x, h, c)
            y = inter.proj(inter.drop(y))
        else:
            y, (next_h, next_c) = inter.step(x, (h, c), recurrence=self.ssm_recurrence)
        y = block.inter_norm(y)
        if context is not None:
            y = torch.matmul(context.expand, y)
        return residual + y, next_h, next_c

    def _dprnn_block_step(
        self,
        block: nn.Module,
        x: torch.Tensor,
        h: torch.Tensor,
        c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # intra: bidirectional LSTM over the frequency axis -- time-independent,
        # carries no cross-frame state (verbatim from DPRNNblock2D.forward).
        x_intra_skip = x
        n_batch, channels, freq, n_frames = x.shape
        xi = x.transpose(1, -1).reshape(n_batch * n_frames, freq, channels)
        if getattr(block, "intra_type", "lstm") == "attention":
            # No time state on the intra path either way; attention is just a
            # different per-frame function of the same C positions.
            xi = block.intra_atten1(xi.permute(0, 2, 1), causal=False)
            xi = block.intra_atten2(xi, causal=False)
            xi = block.intra_fc(xi.permute(0, 2, 1))
        else:
            xi = block.intra_rnn(xi.permute(0, 2, 1))
            xi = xi.permute(0, 2, 1)
        xi = block.intra_norm(xi)
        xi = xi.reshape(n_batch, n_frames, freq, -1).transpose(1, -1)
        x = x_intra_skip + xi

        # inter: unidirectional over time -- the only per-block state. For the
        # LSTM that state is (h, c); for MambaInter it is (conv cache, ssm h)
        # riding the same two ports.
        x_inter_skip = x
        context = getattr(block, "context_bottleneck", None)
        if context is not None:
            x = context.to_bands(x)
        context_freq = x.shape[2]
        seq = x.permute(0, 2, 3, 1).reshape(
            n_batch * context_freq, n_frames, channels
        )
        if hasattr(block.inter_rnn, "rnn"):
            rnn_out, (next_h, next_c) = block.inter_rnn.rnn(seq, (h, c))
            rnn_out = block.inter_rnn.drop(rnn_out)
            rnn_out = block.inter_rnn.proj(rnn_out.contiguous().view(-1, rnn_out.shape[2])).view(seq.shape)
        else:
            outs = []
            next_h, next_c = h, c
            for t in range(seq.shape[1]):
                y_t, (next_h, next_c) = block.inter_rnn.step(seq[:, t], (next_h, next_c))
                outs.append(y_t)
            rnn_out = torch.stack(outs, dim=1)
        rnn_out = block.inter_norm(rnn_out)
        x = rnn_out.permute(0, 2, 1).reshape(
            n_batch, context_freq, channels, n_frames
        ).permute(0, 2, 1, 3)
        if context is not None:
            x = context.to_units(x)
        return x_inter_skip + x, next_h, next_c

    @staticmethod
    def _shift(cache: torch.Tensor, new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """FIFO delay line of length cache.shape[-1]: emit the oldest frame, push
        `new`. Emitting oldest == `new` delayed by cache.shape[-1] frames."""
        buf = torch.cat([cache, new], dim=-1)
        return buf[..., :1], buf[..., 1:]

    def _forward_feature_frame(
        self,
        features: torch.Tensor,
        state: DpcrnStreamingState,
    ) -> tuple[torch.Tensor, DpcrnStreamingState]:
        if getattr(self.backbone, "spectral_compress", False):
            raise ValueError("streaming DPCRN does not support spectral_compress=True")

        x = self.backbone.input_norm(features)
        skip = [x]
        next_down = []
        for i, layer in enumerate(self.backbone.cnn_down):
            x, cache = self._down_step(layer, x, state.down_caches[i])
            next_down.append(cache)
            skip.append(x)

        # Perceptual banding, if the backbone has it. This path reimplements the
        # backbone's forward rather than calling it, so anything added there has
        # to be added here too -- otherwise the exported graph is quietly a
        # different model from the trained one. It is a fixed linear map over
        # frequency with no state in time, so a frame carries it unchanged.
        band = getattr(self.backbone, "band_bottleneck", None)
        if band is not None:
            x = band.to_bands(x)

        next_h = []
        next_c = []
        if self.frequency_major:
            if not torch.onnx.is_in_onnx_export():
                require(x.shape[0] == 1, "CPU optimization requires batch_size=1")
            # Explicit reshape avoids the legacy exporter's conditional
            # Squeeze/If, which obscures otherwise fixed LSTM shapes.
            x = x.reshape(self.optimized_channels, self.optimized_freq).transpose(0, 1)
        for i, block in enumerate(self.blocks):
            if self.frequency_major:
                x, h, c = self._dprnn_frequency_step(i, x, state.h_states[i], state.c_states[i])
            else:
                x, h, c = self._dprnn_block_step(block, x, state.h_states[i], state.c_states[i])
            next_h.append(h)
            next_c.append(c)
        if self.frequency_major:
            x = x.transpose(0, 1).unsqueeze(0).unsqueeze(-1)

        if band is not None:
            x = band.to_units(x)

        # Heads read the bottleneck here -- the same tensor, at the same point,
        # the offline backbone hands to them, so the streamed logits match the
        # offline ones at `warmup_frames` of lead.
        #
        # The warm-up frames must NOT enter a head's state. The causal down path
        # emits `warmup_frames` phantom frames before its first real one, and a
        # head carrying a multi-second EMA would integrate those phantoms into an
        # offset that survives hundreds of frames. The inter-LSTM state is gated
        # for the same reason a few lines below.
        # The gate is TENSOR ARITHMETIC, not a Python branch: a Python comparison
        # on `counter` is evaluated once at trace time and baked in as a
        # constant, which would freeze the head state in the exported graph
        # while a single-frame export check still passes. Same reason the
        # inter-LSTM gate below multiplies by `keep`.
        head_logits, next_head_states = [], []
        if state.counter is not None:
            hold = (state.counter.reshape(-1)[:1]
                    < float(self.warmup_frames)).to(x.dtype)
        else:
            hold = None
        for (_, head), hstate in zip(self.heads, state.head_states):
            logit, new_hstate = head.step(x, hstate)
            head_logits.append(logit)
            if hold is None:
                next_head_states.append(new_hstate)
            else:
                blended = tuple(
                    old_t + (1.0 - hold.to(old_t.dtype).reshape(
                        [-1] + [1] * (old_t.dim() - 1))) * (new_t - old_t)
                    for old_t, new_t in zip(hstate, new_hstate)
                )
                next_head_states.append(blended)

        next_skip: list[torch.Tensor] = []
        next_counter = state.counter
        if self.is_lookahead:
            # Warmup gate: hold the inter-LSTM state at zero until the causal down
            # pipeline has flushed its `warmup_frames` phantom startup frames, so the
            # LSTM's first real input is offline's bottleneck[0] from a clean state.
            keep = (state.counter >= float(self.warmup_frames)).to(x.dtype).view(1, 1, 1)
            next_h = [h * keep for h in next_h]
            next_c = [c * keep for c in next_c]
            next_counter = state.counter + 1.0

        next_up = []
        skip_cache_idx = 0
        df_coefs = None
        for i, layer in enumerate(self.backbone.cnn_up):
            sk = skip[-i - 1]
            if self.skip_delay[i] > 0:
                sk, new_cache = self._shift(state.skip_caches[skip_cache_idx], sk)
                next_skip.append(new_cache)
                skip_cache_idx += 1
            x = torch.cat([x, sk], dim=1)
            x, pending = self._up_step(layer, x, state.up_caches[i])
            next_up.append(pending)
            # Same tap as `DPCRN.forward`: the second-to-last up layer's frame.
            if self.df_head is not None and i == self.n_up - 2:
                df_coefs = self.df_head(x)

        return x, head_logits, df_coefs, DpcrnStreamingState(
            next_down, next_up, next_h, next_c, next_skip, state.noisy_cache,
            next_counter, next_head_states, state.df_cache
        )

    def forward_frame(
        self,
        noisy_frame: torch.Tensor,
        state: DpcrnStreamingState,
    ) -> tuple:
        if noisy_frame.dim() != 3 or noisy_frame.shape[-1] != 2:
            raise ValueError("noisy_frame must have shape [B, freq_bins, 2]")
        tf_frame = noisy_frame.unsqueeze(2)
        features, features_for_enhanced = self.feats(tf_frame)
        mask, head_logits, df_coefs, next_state = self._forward_feature_frame(features, state)
        # The mask leaves _forward_feature_frame already delayed by `bottleneck_delay`
        # frames (look-ahead compensation). Apply it to the equally-delayed noisy
        # spectrum so the mask and the spectrum are the same offline frame.
        noisy_cache = state.noisy_cache
        if self.is_lookahead:
            features_for_enhanced, noisy_cache = self._shift(state.noisy_cache, features_for_enhanced)
        enhanced = Masker.apply_complex_mask_on_reim(features_for_enhanced, mask)
        df_cache = state.df_cache
        if self.df_head is not None:
            # The taps belong to the same (delayed) frame as the mask, so the
            # filter reads the aligned spectrum: the K - 1 cached aligned frames
            # then this one. During a look-ahead warm-up the aligned frames are
            # the delay line's zeros -- the same zeros the offline path pads with.
            bins = self.df_head.bins
            history = torch.cat([state.df_cache, features_for_enhanced[:, :, :bins]], dim=-1)
            low = enhanced[:, :, :bins] + deep_filter_residual(history, df_coefs)
            enhanced = torch.cat([low, enhanced[:, :, bins:]], dim=2)
            df_cache = history[..., 1:]
        next_state = DpcrnStreamingState(
            next_state.down_caches, next_state.up_caches, next_state.h_states,
            next_state.c_states, next_state.skip_caches, noisy_cache,
            next_state.counter, next_state.head_states, df_cache,
        )
        enhanced = self.feats.back_forward(enhanced)
        enhanced = enhanced.squeeze(-1).permute(0, 2, 1).contiguous()
        real, imag = torch.chunk(enhanced, chunks=2, dim=-1)
        wav_frame = torch.cat([real, imag], dim=-1).reshape(noisy_frame.shape)
        if not self.heads:
            return wav_frame, next_state
        # NOTE the head logits are NOT delayed with the mask. They describe the
        # bottleneck frame they were computed from, which leads the emitted audio
        # by `streaming_delay_frames`; a consumer aligning them to the output has
        # to account for that, the same way the runtime aligns the dry input.
        return wav_frame, tuple(head_logits), next_state

def create_streaming_dpcrn_model(system_model: nn.Module) -> StreamingDpcrnFrameModel:
    return StreamingDpcrnFrameModel(system_model.eval())


_VARIANT = StreamingVariant(
    "dpcrn", validate_streaming_dpcrn_config, StreamingDpcrnFrameModel
)

#: One runtime serves both backbones -- it drives the session by the port names
#: in the manifest and never looks at what produced them.
StreamingDpcrnOrt = StreamingOrt


def load_streaming_dpcrn_model(
    config_path: str | Path, checkpoint_path: str | Path | None = None
) -> StreamingDpcrnFrameModel:
    return load_streaming_model(_VARIANT, config_path, checkpoint_path)


def export_streaming_dpcrn_onnx(
    config_path: str | Path,
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    manifest_path: str | Path | None = None,
    opset_version: int = 17,
    postprocess: Postprocessor = IDENTITY,
    onset_guard: OnsetGuard | None = None,
    *,
    optimization: str = "none",
    native_library: str | Path | None = None,
    quantization: str = "none",
    frame_block_hops: int | None = None,
) -> dict[str, Any]:
    if frame_block_hops is not None and (
        optimization == "none" or quantization != "none" or frame_block_hops < 2
    ):
        raise ValueError("frame blocks require a fixed-batch FP32 export and at least two hops")
    manifest = export_streaming_onnx(
        _VARIANT,
        config_path,
        checkpoint_path,
        onnx_path,
        manifest_path,
        opset_version,
        postprocess,
        onset_guard,
        optimization=optimization,
        native_library=native_library,
        quantization=quantization,
    )
    if frame_block_hops is not None:
        from puresound.streaming.dpcrn_block import export_dpcrn_frame_block

        manifest["cpu_optimization"]["frame_block"] = export_dpcrn_frame_block(
            config_path, checkpoint_path, onnx_path, manifest, hops=frame_block_hops,
        )
        sidecar = Path(manifest_path) if manifest_path else Path(onnx_path).with_suffix(".json")
        sidecar.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
