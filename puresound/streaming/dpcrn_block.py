"""Export a multi-hop CPU companion for compatible FP32 DPCRNs."""

from copy import copy
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from puresound.inference.frame_block import FrameBlockSpec
from puresound.nnet.lobe.ssm import MambaInter, selective_state_step
from puresound.nnet.masker import Masker
from puresound.streaming.base import _ort_step, _rollout, require
from puresound.streaming.dpcrn import load_streaming_dpcrn_model


class _DpcrnFrameBlock(nn.Module):
    """Advance the frame graph's state by a block after its startup gate."""

    def __init__(self, frame):
        super().__init__()
        require(frame.is_lookahead and not frame.heads and frame.df_head is None,
                "frame blocks require look-ahead with no auxiliary or deep-filter heads")
        require(frame.feats.normalized_mode != "all_feature"
                and not frame.backbone.spectral_compress and frame.backbone.band_bottleneck is None,
                "frame blocks require frame-local features and the full frequency grid")
        require(all(layer[0].kernel_size[1] == 2 and layer[0].bias is not None
                    for layer in frame.backbone.cnn_up),
                "frame blocks require biased two-tap transpose convolutions")
        self.frame = frame
        self.intra = nn.ModuleList()
        self.inter = nn.ModuleList()
        for block in frame.blocks:
            inter = block.inter_rnn
            require(block.intra_type == "lstm" and (isinstance(inter, MambaInter)
                    or isinstance(getattr(inter, "rnn", None), nn.LSTM)),
                    "frame blocks require an intra LSTM and an inter LSTM or Mamba")
            self.intra.append(self._sequence_major(block.intra_rnn.rnn))
            self.inter.append(inter if isinstance(inter, MambaInter) else self._sequence_major(inter.rnn))

    @staticmethod
    def _sequence_major(rnn):
        # ONNX LSTM uses sequence-major tensors.
        result = copy(rnn)
        result.batch_first = False
        return result

    @staticmethod
    def _mamba_block(inter, x, cache, h):
        # Keep the S6 recurrence in time order. Batch the linear projections
        # and depthwise convolution, seeding both from the frame graph's state.
        hops, bands, channels = x.shape
        u, z = inter.in_proj(x.flatten(0, 1)).reshape(hops, bands, -1).split(inter.d_inner, dim=-1)
        window = torch.cat([cache, u.permute(1, 2, 0)], dim=-1)
        u = F.silu(inter.conv1d(window)).permute(2, 0, 1)
        delta, b, c = inter.x_proj(u.flatten(0, 1)).split(
            [inter.dt_rank, inter.d_state, inter.d_state], dim=-1
        )
        dt = F.softplus(inter.dt_proj(delta)).reshape(hops, bands, -1)
        b = b.reshape(hops, bands, -1)
        c = c.reshape(hops, bands, -1)
        a = -torch.exp(inter.A_log)
        output = []
        for t in range(hops):
            h, y = selective_state_step(dt[t], u[t], b[t], c[t], h, a, inter.D, z[t])
            output.append(y)
        y = inter.out_proj(torch.cat(output, dim=0)).reshape(hops, bands, channels)
        return y, window[..., hops:], h

    def forward(self, frames, *state_tensors):
        frame = self.frame
        state = frame.state_from_tensors(state_tensors)
        features, noisy = frame.feats(frames)
        x = frame.backbone.input_norm(features)
        skips = [x]
        down = []
        for layer, cache in zip(frame.backbone.cnn_down, state.down_caches):
            x, cache = frame._down_step(layer, x, cache)
            down.append(cache)
            skips.append(x)

        _, channels, freqs, hops = x.shape
        x = x.reshape(channels, freqs, hops).permute(1, 2, 0)
        hs, cs = [], []
        for i, block in enumerate(frame.blocks):
            # Intra scans frequency with the hops as independent batch items.
            # Inter scans hops with frequency as batch, carrying h/c across blocks.
            y, _ = self.intra[i](x)
            y = block.intra_rnn.proj(y.flatten(0, 1)).reshape(freqs, hops, channels)
            x = (x + block.intra_norm(y)).transpose(0, 1)
            context = block.context_bottleneck
            temporal = torch.matmul(context.pool, x) if context is not None else x
            if isinstance(self.inter[i], MambaInter):
                y, h, c = self._mamba_block(self.inter[i], temporal, state.h_states[i], state.c_states[i])
            else:
                y, (h, c) = self.inter[i](temporal, (state.h_states[i], state.c_states[i]))
                y = block.inter_rnn.proj(y.flatten(0, 1)).reshape(hops, temporal.shape[1], channels)
            y = block.inter_norm(y)
            if context is not None:
                y = torch.matmul(context.expand, y)
            x = (x + y).transpose(0, 1)
            hs.append(h)
            cs.append(c)
        x = x.permute(2, 0, 1).unsqueeze(0)

        up, skip_caches = [], []
        for i, (layer, pending) in enumerate(zip(frame.backbone.cnn_up, state.up_caches)):
            skip = skips[-i - 1]
            delay = frame.skip_delay[i]
            if delay:
                buffered = torch.cat([state.skip_caches[len(skip_caches)], skip], dim=-1)
                skip = buffered[..., :-delay]
                skip_caches.append(buffered[..., -delay:])
            raw = layer[0](torch.cat([x, skip], dim=1))
            # ConvTranspose already adds adjacent taps inside the block. Only
            # the first hop needs the previous block's pending tap.
            first = raw[..., :1] + pending - layer[0].bias.view(1, -1, 1, 1)
            x = torch.cat([first, raw[..., 1:-1]], dim=-1)
            for postprocess in list(layer)[1:]:
                x = postprocess(x)
            up.append(raw[..., -1:])

        noisy = torch.cat([state.noisy_cache, noisy], dim=-1)
        delay = frame.streaming_delay
        enhanced = Masker.apply_complex_mask_on_reim(noisy[..., :-delay], x)
        enhanced = frame.feats.back_forward(enhanced).permute(0, 2, 3, 1)
        return enhanced, *down, *up, *hs, *cs, *skip_caches, noisy[..., -delay:], state.counter + hops


def export_dpcrn_frame_block(config, checkpoint, onnx_path, manifest, *, hops=32, threads=4):
    """Export a block, compare its spectrum and every state port, then publish it."""
    import onnxruntime as ort

    frame = load_streaming_dpcrn_model(config, checkpoint)
    model = _DpcrnFrameBlock(frame).eval()
    require(frame.warmup_frames <= frame.streaming_delay, "frame block requires the startup gate to open by the graph delay")
    require(hops > max(frame.streaming_delay, 1), "block must be longer than the startup gate")
    require(threads > 0, "frame block thread count must be positive")
    require(manifest["streaming_delay_frames"] == frame.streaming_delay
            and manifest["input_names"] == ["noisy_frame", *frame.state_input_names]
            and manifest["output_names"] == ["enhanced_frame", *frame.state_output_names]
            and not manifest.get("quantization"),
            "frame block requires the matching FP32 frame graph and its manifest")

    onnx_path = Path(onnx_path)
    path = onnx_path.with_suffix(".block.onnx")
    state = frame.initial_state_tensors()
    bins = manifest["freq_bins"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    primary = onnx_path.read_bytes()
    reference = ort.InferenceSession(primary, options, providers=["CPUExecutionProvider"])
    with tempfile.TemporaryDirectory(dir=path.parent) as staged:
        proposed = Path(staged) / path.name
        torch.onnx.export(
            model, (torch.zeros(1, bins, hops, 2), *state), str(proposed),
            input_names=manifest["input_names"], output_names=manifest["output_names"],
            opset_version=17, dynamo=False,
        )
        block = ort.InferenceSession(str(proposed), options, providers=["CPUExecutionProvider"])
        single_step = _ort_step(reference, manifest["input_names"])
        block_step = _ort_step(block, manifest["input_names"])
        rng = np.random.default_rng(37)
        spectra = rng.normal(0, 0.1, (frame.streaming_delay + 4 * hops, 1, bins, 2)).astype(np.float32)
        expected = _rollout(single_step, spectra, [value.numpy() for value in state], 1)
        block_state = expected[frame.streaming_delay - 1][1:]
        for start in range(frame.streaming_delay, len(spectra), hops):
            stop = start + hops
            actual, *block_state = block_step(
                np.ascontiguousarray(spectra[start:stop].transpose(1, 2, 0, 3)), block_state
            )
            target = np.stack([output[0] for output in expected[start:stop]], axis=2)
            for name, got, want in zip(manifest["output_names"], [actual, *block_state],
                                       [target, *expected[stop - 1][1:]]):
                np.testing.assert_allclose(got, want, atol=1e-4, rtol=2e-4, err_msg=name)
        record = {
            "path": path.name,
            "sha256": hashlib.sha256(proposed.read_bytes()).hexdigest(),
            "frame_sha256": hashlib.sha256(primary).hexdigest(),
            "hops": hops,
            "intra_op_num_threads": threads,
        }
        spec = FrameBlockSpec(path, record["sha256"], record["frame_sha256"], hops, threads)
        spec.validate_ports(reference, block)
        proposed.replace(path)
    return record
