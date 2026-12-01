"""What a streaming frame model is, minus the backbone it wraps.

`dpcrn` and `dparn` each turn an offline encoder/decoder into a model that
consumes one STFT frame and carries its own state. What differs between them is
the shape of that state and what one block does with it; that stays in the
backbone modules. What does not differ lives here: the naming of the state
ports, the causal down- and up-convolution steps, the ONNX export and its
round-trip check, and the ORT runtime.

The block step, the config validators and the state dataclasses are not shared,
because they are not the same thing in the two backbones and a common
abstraction over them would be invented rather than found.

`_up_step` overlap-adds a transpose conv whose kernel spans two time taps. The
conv adds its bias to both taps, so the overlap sum would count it twice where
PyTorch's offline `conv_transpose` counts it once; the step subtracts the extra
copy so the streamed output matches the offline forward.
"""

from __future__ import annotations

import json
import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from puresound.audio.pcs import pcs_gamma, stretch_magnitude_np
from puresound.system.onset_guard import OnsetGuard
from puresound.system.postprocess import IDENTITY, Postprocessor
from puresound.utils import load_hparam
from puresound.inference.providers import normalize_provider, resolve_providers
from puresound.streaming.native.runtime import SessionSelection, create_session


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def tensor_shape(tensor: torch.Tensor) -> list[int]:
    return [int(dim) for dim in tensor.shape]


class StreamingFrameModelBase(nn.Module):
    """The parts of a frame model that do not depend on its backbone.

    A subclass supplies `n_down`, `n_up`, `n_blocks`, `initial_state`,
    `_state_to_tuple`, `state_from_tensors` and `forward_frame`; it may add
    ports beyond the four standard groups through `_extra_state_names`.

    The port names are a published interface, not an implementation detail:
    they are written into the export manifest and the ORT runtime feeds the
    session by name. Renaming one silently breaks every model already exported.
    """

    def _extra_state_names(self, prefix: str = "") -> list[str]:
        """Ports beyond down/up/h/c. DPCRN's lookahead variant carries skip
        caches, a noisy cache and a frame counter; DPARN carries none."""
        return []

    @property
    def extra_output_names(self) -> list[str]:
        """Graph outputs beyond the enhanced frame.

        A model with auxiliary heads emits their per-frame logits here. They are
        SIDE INFORMATION: the graph never applies them to the audio, so a runtime
        that ignores them produces byte-identical output to one that does not
        emit them at all. Whatever consumes them decides what they mean -- the
        same division of labour as `dry_blend`, which the runtime applies and the
        manifest merely declares.
        """
        return []

    @property
    def state_input_names(self) -> list[str]:
        return (
            [f"down_cache_{i}" for i in range(self.n_down)]
            + [f"up_cache_{i}" for i in range(self.n_up)]
            + [f"h_{i}" for i in range(self.n_blocks)]
            + [f"c_{i}" for i in range(self.n_blocks)]
            + self._extra_state_names("")
        )

    @property
    def state_output_names(self) -> list[str]:
        return (
            [f"next_down_cache_{i}" for i in range(self.n_down)]
            + [f"next_up_cache_{i}" for i in range(self.n_up)]
            + [f"next_h_{i}" for i in range(self.n_blocks)]
            + [f"next_c_{i}" for i in range(self.n_blocks)]
            + self._extra_state_names("next_")
        )

    def _state_to_tuple(self, state) -> tuple[torch.Tensor, ...]:
        """Flatten the state in the order `state_input_names` announces."""
        raise NotImplementedError

    def initial_state_tensors(
        self, batch_size: int = 1, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, ...]:
        return self._state_to_tuple(
            self.initial_state(batch_size=batch_size, device=device)
        )

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Flat tensors in, flat tensors out -- the shape ONNX can express."""
        noisy_frame, *state_tensors = inputs
        state = self.state_from_tensors(state_tensors)
        result = self.forward_frame(noisy_frame, state)
        # A subclass with auxiliary outputs returns them in the middle; one
        # without keeps the two-tuple it always returned.
        if len(result) == 3:
            enhanced, extras, next_state = result
        else:
            enhanced, next_state = result
            extras = ()
        if len(extras) != len(self.extra_output_names):
            raise RuntimeError(
                f"{type(self).__name__} returned {len(extras)} extra outputs but "
                f"announces {len(self.extra_output_names)}: "
                f"{self.extra_output_names}. The manifest names the ports a "
                "runtime feeds by name, so a mismatch mislabels them."
            )
        return tuple([enhanced, *extras] + list(self._state_to_tuple(next_state)))

    def _down_step(self, layer: nn.Sequential, x: torch.Tensor, cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pad = layer[0].padding
        conv = layer[1]
        x_ctx = torch.cat([cache, x], dim=-1) if cache.shape[-1] else x
        x_ctx = F.pad(x_ctx, (0, 0, pad[2], pad[3]))
        y = conv(x_ctx)
        y = layer[2](y)
        y = layer[3](y)
        y = layer[4](y)
        next_cache = x[..., -cache.shape[-1] :] if cache.shape[-1] else cache
        return y, next_cache

    def _up_step(
        self, layer: nn.Sequential, x: torch.Tensor, pending: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        conv = layer[0]
        raw = conv(x)
        # The transpose conv adds its bias to BOTH time taps of each frame's
        # splat, so overlap-adding tap[0] with the previous frame's tap[1] would
        # count the bias twice. PyTorch's offline conv_transpose adds bias once
        # per output position -> subtract one bias copy from the overlap sum.
        completed = raw[..., :1] + pending
        if conv.bias is not None:
            completed = completed - conv.bias.view(1, -1, 1, 1)
        next_pending = raw[..., 1:2]
        if len(layer) > 1:
            completed = layer[1](completed)
            completed = layer[2](completed)
        return completed, next_pending


@dataclass(frozen=True)
class StreamingVariant:
    """What the shared load and export paths need to know about one backbone.

    Three values, because that is all the two copies actually differed by: the
    name that goes into the manifest, the config validator, and the frame model
    to build.
    """

    name: str
    validate: Callable[[dict[str, Any]], dict[str, Any]]
    frame_model: type[StreamingFrameModelBase]


def load_streaming_model(
    variant: StreamingVariant,
    config_path: str | Path,
    checkpoint_path: str | Path | None = None,
) -> StreamingFrameModelBase:
    from puresound.config import load_recipe
    from puresound.recipes import init_siso_model

    config_path = Path(config_path)
    config = load_hparam(str(config_path))
    variant.validate(config)
    model_dict = load_recipe(config_path).model
    system_model = init_siso_model(model_dict)
    if checkpoint_path:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
        system_model.reload_checkpoint(state_dict, load_loss_func=False)
    return variant.frame_model(system_model.eval())


#: Frames past the look-ahead warm-up that export steps every graph through.
#: One frame from the zero initial state never feeds a recurrence nonzero
#: state, so it cannot catch a wrong state update.
_EXPORT_CHECK_FRAMES = 8


def _rollout(step, frames, state, n_outputs):
    """Run ``step(frame, state) -> outputs`` over ``frames``, feeding each
    frame's state outputs (everything after the first ``n_outputs``) back in."""
    rollout = []
    for frame in frames:
        outputs = [np.ascontiguousarray(value) for value in step(frame, state)]
        rollout.append(outputs)
        state = outputs[n_outputs:]
    return rollout


def _ort_step(session, input_names):
    return lambda frame, state: session.run(None, dict(zip(input_names, [frame, *state])))


def _check_rollout(label, actual, expected, names):
    for index, (got_frame, want_frame) in enumerate(zip(actual, expected)):
        for name, got, want in zip(names, got_frame, want_frame):
            if not np.allclose(got, want, rtol=1e-4, atol=1e-4):
                raise AssertionError(
                    f"{label} output {name!r} does not match PyTorch at frame {index}"
                )


def _algorithmic_latency(delay_frames: int, geometry) -> dict[str, Any]:
    sr = int(geometry["sample_rate"])
    hop = int(geometry["hop_length"])
    window = int(geometry["win_length"])
    lookahead = delay_frames * hop
    return {
        "basis": "sample arrival to emitted output hop; derived from streaming geometry",
        "lookahead_samples": lookahead,
        "lookahead_ms": lookahead * 1000 / sr,
        "analysis_window_ms": window * 1000 / sr,
        "hop_ms": hop * 1000 / sr,
        "input_to_output_min_ms": (lookahead + window - hop) * 1000 / sr,
        "input_to_output_max_ms": (lookahead + window) * 1000 / sr,
        "formula": "lookahead + window - hop to lookahead + window",
        "excludes": ["compute time", "additional input chunk buffering",
                     "audio device buffering", "transport"],
    }


def _postprocess_note(postprocess: Postprocessor, delay_frames: int, geometry) -> str:
    """Prose for the manifest, matching what the shipped artefacts already say.

    Latency is part of the contract: the runtime has to take the dry copy from
    `delay_frames` back, because that is the input the graph's output carries.
    """
    if not postprocess.enabled:
        return "no post-graph relief; the runtime applies the graph output as-is."
    hop = int(geometry["hop_length"])
    sample_rate = int(geometry["sample_rate"])
    latency_ms = 1000.0 * delay_frames * hop / sample_rate
    dry = postprocess.dry_blend
    return (
        f"out = {dry:g}*enhanced + {1 - dry:.3g}*input, with the input "
        f"latency-aligned to the enhanced stream (algorithmic latency "
        f"{delay_frames} frames / {latency_ms:g} ms). Bounds attenuation at any "
        f"point to {postprocess.suppression_ceiling_db:.0f} dB, which trades a "
        "little residual interferer for far fewer deletions on capture chains "
        "the model was not trained on."
    )


def _onset_guard_note(guard: OnsetGuard, delay_frames: int, geometry) -> str:
    """Prose for the manifest, in the same register as `_postprocess_note`.

    Says what it does, what it costs, that the graph does not contain it, and
    how the one-hop analysis lag is paid for -- the three things a deployment
    reading the sidecar cannot derive from the knobs.
    """
    hop = int(geometry["hop_length"])
    win = int(geometry["win_length"])
    slack = delay_frames + win // hop - 2
    forget = ("never re-arms" if not math.isfinite(guard.t_forget_s)
              else f"{guard.t_forget_s:g} s of floor protects the next onset again")
    return (
        f"out = input, bit for bit, until a talker has been heard for "
        f"{guard.t_arm_s:g} s of sustained speech ({guard.margin_db:g} dB over the "
        f"tracked noise floor); then the model's output is handed over with a "
        f"{guard.tau_dn_s:g} s release, and {forget}. Reads the input waveform "
        "only -- no model internals, nothing learned, and the exported graph does "
        "NOT contain it, so a runtime that executes the graph alone is running a "
        "different system. It trades suppression depth for fewer deleted onsets: a "
        "keep-side safety belt. Frame energy spans two hops, so the guard's frame t is only "
        f"decided once dry hop t+1 has arrived; at {delay_frames} frames of graph "
        f"latency and a {win}/{hop}-sample analysis window the runtime already "
        f"holds it ({slack} hop(s) of slack), so the gain applied to each output "
        "hop is the exact one the offline guard computes and no latency is added."
    )


def export_streaming_onnx(
    variant: StreamingVariant,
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
) -> dict[str, Any]:
    """Trace the frame model to ONNX and write the manifest a runtime reads.

    ``postprocess`` is recorded, not applied: the graph contains the model and
    nothing after it, so a runtime that executes the graph alone is running a
    different system than one evaluated with a ``dry_blend`` below 1. Putting
    the setting in the manifest lets the runtime reproduce the evaluated
    configuration instead of a shell flag having to be remembered twice.

    ``onset_guard`` travels the same way and for the same reason. An ABSENT
    ``OnsetGuard.MANIFEST_KEY`` means no guard -- the documented convention,
    identical to ``Postprocessor``'s absent section meaning no relief.
    """
    import onnxruntime

    if optimization not in {"none", "portable", "cpu"}:
        raise ValueError("optimization must be none, portable, or cpu")
    if optimization == "cpu" and native_library is None:
        raise ValueError("CPU export needs native_library for native graph validation")
    if quantization not in {"none", "int8", "int8-per-channel"}:
        raise ValueError("quantization must be none, int8 or int8-per-channel")
    if quantization != "none" and optimization == "none":
        raise ValueError("int8 quantization is a CPU deployment option; export with optimization")
    frame_model = load_streaming_model(variant, config_path, checkpoint_path)
    frame_model.eval()
    if optimization != "none":
        require(variant.name == "dpcrn", "CPU optimization currently supports DPCRN only")
        # Refuse unsupported requests before writing any graph.
        frame_model.check_cpu_optimization(native_ssm=optimization == "cpu")
    onnx_path = Path(onnx_path)
    manifest_path = Path(manifest_path) if manifest_path is not None else onnx_path.with_suffix(".json")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    geometry = variant.validate(load_hparam(str(config_path)))

    state = frame_model.initial_state_tensors(batch_size=1)
    generator = torch.Generator().manual_seed(0)
    frames = [
        torch.randn(1, int(geometry["freq_bins"]), 2, generator=generator).numpy()
        for _ in range(frame_model.streaming_delay + _EXPORT_CHECK_FRAMES)
    ]
    noisy_frame = torch.from_numpy(frames[0])
    initial_state = [tensor.numpy() for tensor in state]
    n_outputs = 1 + len(frame_model.extra_output_names)

    def torch_step(frame, frame_state):
        with torch.no_grad():
            outputs = frame_model(torch.from_numpy(frame), *map(torch.from_numpy, frame_state))
        return [tensor.numpy() for tensor in outputs]

    # Every exported graph is held to the model as trained. An optimized export
    # rewrites the block step, so taking this reference after the rewrite would
    # only prove the graph matches its own rewrite.
    reference = _rollout(torch_step, frames, initial_state, n_outputs)
    if optimization != "none":
        frame_model.enable_cpu_optimization()

    input_names = ["noisy_frame"] + frame_model.state_input_names
    output_names = (["enhanced_frame"] + list(frame_model.extra_output_names)
                    + frame_model.state_output_names)
    dynamic_axes = {
        "noisy_frame": {0: "batch_size"},
        "enhanced_frame": {0: "batch_size"},
    }
    for name in frame_model.state_input_names + frame_model.state_output_names:
        if name.startswith(("h_", "c_", "next_h_", "next_c_")):
            dynamic_axes[name] = {1: "batch_freq"}
        else:
            dynamic_axes[name] = {0: "batch_size"}

    # torch >= 2.9 defaults to the dynamo exporter, which needs ``onnxscript``
    # and writes a different graph.  The TorchScript exporter is what every
    # shipped manifest and the ORT runtime were validated against, so stay on
    # it explicitly; switching exporters is a separate change to validate.
    torch.onnx.export(
        frame_model,
        (noisy_frame, *state),
        str(onnx_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes if optimization == "none" else None,
        verbose=False,
        dynamo=False,
    )
    if optimization != "none":
        from puresound.streaming.native.layout import eliminate_singleton_transposes

        eliminate_singleton_transposes(onnx_path)

    # Use the same provider policy as inference, so CUDA remains preferred on
    # NVIDIA hosts and macOS validates on the CPU its `auto` streams run on.
    providers = resolve_providers(
        "auto", onnxruntime.get_available_providers(), frame_graph=True
    )
    options = onnxruntime.SessionOptions()
    if optimization != "none":
        providers = ["CPUExecutionProvider"]
        options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(onnx_path), sess_options=options, providers=providers)
    _check_rollout("exported ONNX", _rollout(_ort_step(session, input_names), frames, initial_state, n_outputs),
                   reference, output_names)
    quantization_record = None
    if quantization != "none":
        from puresound.streaming.quantization import check_int8_rollout, quantize_int8

        per_channel = quantization == "int8-per-channel"
        quantization_record = quantize_int8(onnx_path, per_channel=per_channel)
        session = onnxruntime.InferenceSession(str(onnx_path), sess_options=options, providers=providers)
        quantization_record["relative_error"] = {"primary": check_int8_rollout(
            "int8 ONNX", _rollout(_ort_step(session, input_names), frames, initial_state, n_outputs),
            reference, output_names,
        )}

    manifest = {
        "model_type": f"{variant.name}_streaming_frame",
        "processor": "stft_frame_ort",
        "created_at": int(time.time()),
        "onnx_path": str(onnx_path),
        "sample_rate": int(geometry["sample_rate"]),
        "fft_length": int(geometry["fft_length"]),
        "win_length": int(geometry["win_length"]),
        "hop_length": int(geometry["hop_length"]),
        "freq_bins": int(geometry["freq_bins"]),
        "feature_bins": int(geometry["feature_bins"]),
        "streaming_delay_frames": frame_model.streaming_delay,
        "algorithmic_latency": _algorithmic_latency(frame_model.streaming_delay, geometry),
        "input_names": input_names,
        "output_names": output_names,
        "state_input_names": frame_model.state_input_names,
        "state_output_names": frame_model.state_output_names,
        # Side-information ports. Empty for a model with no auxiliary heads; a
        # runtime that ignores them gets byte-identical audio either way.
        "extra_output_names": list(frame_model.extra_output_names),
        "state_shapes": {
            name: tensor_shape(tensor)
            for name, tensor in zip(frame_model.state_input_names, state)
        },
        "providers": providers,
        # Applied by the runtime after the graph, not baked into it. Carries
        # `suppression_ceiling_db` too, because `dry_blend` bounds how deep the
        # deployed system can attenuate and that is worth reading off the
        # artefact rather than deriving it again.
        Postprocessor.MANIFEST_KEY: {
            **postprocess.as_manifest(),
            "note": _postprocess_note(postprocess, frame_model.streaming_delay, geometry),
        },
    }
    if optimization != "none":
        manifest["cpu_optimization"] = {
            "version": 1,
            "layout": "frequency_major",
            "batch_size": 1,
            "intra_op_num_threads": 1,
            "inter_lstm": "vectorized_gates" if any(hasattr(b.inter_rnn, "rnn") for b in frame_model.blocks) else None,
        }
    if optimization == "cpu":
        from puresound.streaming.native.ssm import DOMAIN, OP_VERSION

        native_path = onnx_path.with_name(onnx_path.stem + ".native.onnx")
        frame_model.enable_cpu_optimization(native_ssm=True)
        torch.onnx.export(
            frame_model, (noisy_frame, *state), str(native_path),
            export_params=True, opset_version=opset_version,
            do_constant_folding=True, input_names=input_names, output_names=output_names,
            custom_opsets={DOMAIN: OP_VERSION}, verbose=False, dynamo=False,
        )
        eliminate_singleton_transposes(native_path)
        native_options = onnxruntime.SessionOptions()
        native_options.intra_op_num_threads = 1
        native_options.register_custom_ops_library(str(Path(native_library).resolve()))
        native_session = onnxruntime.InferenceSession(
            str(native_path), sess_options=native_options, providers=["CPUExecutionProvider"],
        )
        _check_rollout("native ONNX",
                       _rollout(_ort_step(native_session, input_names), frames, initial_state, n_outputs),
                       reference, output_names)
        if quantization_record is not None:
            quantize_int8(native_path, per_channel=per_channel)
            native_session = onnxruntime.InferenceSession(
                str(native_path), sess_options=native_options, providers=["CPUExecutionProvider"],
            )
            quantization_record["relative_error"]["native"] = check_int8_rollout(
                "int8 native ONNX",
                _rollout(_ort_step(native_session, input_names), frames, initial_state, n_outputs),
                reference, output_names,
            )
        manifest["cpu_optimization"].update({
            "native_graph": native_path.name,
            "native_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
            "native_domain": DOMAIN,
            "native_op_version": OP_VERSION,
        })
    if quantization_record is not None:
        manifest["quantization"] = quantization_record
    if onset_guard is not None:
        manifest[OnsetGuard.MANIFEST_KEY] = {
            **onset_guard.as_manifest(),
            "note": _onset_guard_note(
                onset_guard, frame_model.streaming_delay, geometry
            ),
        }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


class StreamingOrt:
    def __init__(
        self,
        onnx_path: str | Path,
        manifest_path: str | Path | None = None,
        provider: str = "auto",
        collect_extras: bool = False,
        postprocess_overrides: Mapping[str, Any] | None = None,
        onset_guard_overrides: Mapping[str, Any] | None = None,
        session: SessionSelection | Any | None = None,
        *,
        native_ssm: str = "auto",
        native_library: str | Path | None = None,
        intra_op_num_threads: int | None = None,
    ):
        self.onnx_path = Path(onnx_path)
        self.manifest_path = Path(manifest_path) if manifest_path else self.onnx_path.with_suffix(".json")
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.provider_requested = normalize_provider(provider)
        if session is None:
            import onnxruntime

            providers = self._resolve_providers(
                self.provider_requested, onnxruntime.get_available_providers()
            )
            session = create_session(
                self.onnx_path, self.manifest, providers, native_ssm=native_ssm,
                native_library=native_library, intra_op_num_threads=intra_op_num_threads,
            )
        elif native_library is not None or native_ssm != "auto" or intra_op_num_threads is not None:
            raise ValueError("native/thread options cannot be applied to an injected session")
        elif not isinstance(session, SessionSelection):
            # A bare session carries no record of which graph it loaded.
            session = SessionSelection(session, self.onnx_path)
        # Share `selection`, not `session`, so another stream reports the same graph.
        self.selection = session
        self.session = session.session
        self.execution_path = session.execution_path
        self.native_ssm_enabled = session.native_ssm_enabled
        self.native_fallback_reason = session.native_fallback_reason
        self.native_vi_frame_enabled = session.native_frame == "vi"
        self.native_mamba_frame_enabled = session.native_frame == "mamba"
        self.frame_block = session.frame_block
        self.providers = self.session.get_providers()
        self.sample_rate = int(self.manifest["sample_rate"])
        self.fft_length = int(self.manifest["fft_length"])
        self.win_length = int(self.manifest["win_length"])
        self.hop_length = int(self.manifest["hop_length"])
        self.freq_bins = int(self.manifest["freq_bins"])
        self._block_span = (
            self.win_length + (self.frame_block.spec.hops - 1) * self.hop_length
            if self.frame_block is not None else 0
        )
        self.window = np.hanning(self.win_length + 1)[:-1].astype(np.float32)
        self._window_squared = self.window * self.window
        # Side-information history. OFF by default: a long-running stream would
        # grow it without bound, and the common deployment does not read it.
        # `drain_extras()` returns and clears, so a caller that drains stays
        # bounded whatever the stream length.
        self.collect_extras = bool(collect_extras)
        self.extra_names = list(self.manifest.get("extra_output_names", []))
        # Post-graph relief, from the manifest. `export_streaming_onnx` records
        # it because the traced graph stops at the model, so a runtime that only
        # executes the graph is not the system that was evaluated. The SDK's
        # portable copy of this loop reads the same key -- see
        # `test_sdk_runtime.py`, which pins the two against each other.
        # An absent section means no relief -- the documented convention, and the
        # same thing `Postprocessor()` defaults to. Every export still in the
        # catalog carries the section; the convention is for third-party ones.
        postprocess = dict(self.manifest.get(Postprocessor.MANIFEST_KEY) or {})
        if postprocess_overrides:
            unknown = set(postprocess_overrides) - {"dry_blend", "spec_floor", "pcs"}
            if unknown:
                raise ValueError(
                    "unsupported postprocess override(s): "
                    + ", ".join(sorted(unknown))
                )
            # Request values replace sidecar defaults.  They are applied here,
            # before the streaming loop starts, so a dry blend is never
            # post-processed a second time by a caller.
            postprocess.update(dict(postprocess_overrides))
            # The sidecar prose describes its original defaults; do not expose
            # stale text after a request replaces them.
            postprocess.pop("note", None)
        self.postprocess = dict(postprocess)
        spec_floor = float(postprocess.get("spec_floor", 0.0))
        if spec_floor > 0.0:
            raise ValueError(
                f"manifest requests spec_floor={spec_floor}, which this runtime "
                "does not implement. Re-export with spec_floor=0.0 or add it here."
            )
        if bool(postprocess.get("mix_phase", False)):
            # mix_phase needs an STFT round trip of the finished output, which
            # no runtime performs.
            raise ValueError(
                "manifest requests mix_phase=true, which this runtime does not "
                "implement. Re-export with mix_phase=false or add it here."
            )
        self.dry_blend = float(postprocess.get("dry_blend", 1.0))
        if not 0.0 < self.dry_blend <= 1.0:
            raise ValueError(
                f"manifest dry_blend must be in (0, 1], got {self.dry_blend}"
            )
        # Perceptual contrast stretching on each enhanced frame's magnitude
        # (`puresound.audio.pcs`): memoryless per frame, so no latency, and the
        # same bins the graph already produced.
        pcs = postprocess.get("pcs", False)
        if not isinstance(pcs, bool):
            raise ValueError(f"manifest pcs must be a boolean, got {pcs!r}")
        self.pcs = pcs
        self.pcs_gamma = (
            pcs_gamma(self.fft_length, self.sample_rate).astype(np.float32) if pcs else None
        )
        # The overlap-add is index-aligned, so this is purely the graph's own
        # look-ahead latency: its output at a given index carries the input from
        # this many samples earlier, and the blend has to match or it mixes in a
        # slice of the mixture 30 ms away from the speech it is relieving.
        self.dry_delay = (
            int(self.manifest.get("streaming_delay_frames", 0)) * self.hop_length
        )
        # Onset protection, from the manifest, for exactly the reason `dry_blend`
        # is: the traced graph stops at the model. An absent key means no guard --
        # the same documented convention as the postprocess section.
        #
        # Overrides mirror `postprocess_overrides`: request values replace the
        # recorded ones. ``{"enabled": False}`` turns a recorded guard off;
        # passing any knob turns it on (a caller who spells an operating point
        # should not have to say "enabled" as well), and an explicit "enabled"
        # always wins.
        guard_spec = dict(self.manifest.get(OnsetGuard.MANIFEST_KEY) or {})
        guard_enabled = bool(guard_spec)
        if onset_guard_overrides:
            overrides = dict(onset_guard_overrides)
            known = {"enabled"} | set(OnsetGuard.__dataclass_fields__)
            unknown = set(overrides) - known
            if unknown:
                raise ValueError(
                    "unsupported onset_guard override(s): "
                    + ", ".join(sorted(unknown))
                )
            enabled = overrides.pop("enabled", None)
            if overrides:
                guard_spec.update(overrides)
                # The sidecar prose describes the recorded operating point; do
                # not carry stale text past a request that replaced it.
                guard_spec.pop("note", None)
                guard_enabled = True
            if enabled is not None:
                guard_enabled = bool(enabled)
        self.onset_guard = (
            OnsetGuard.from_manifest(guard_spec) if guard_enabled else None
        )
        # The guard's frame t is only decided once dry hop t+1 has arrived (its
        # frame energy spans two hops), and output hop m carries input frame
        # ``m - streaming_delay_frames``. When output hop m is emitted the runtime
        # has necessarily received ``m*hop + win_length`` samples, i.e.
        # ``m + win_length//hop`` whole hops, so every frame up to
        # ``m + win_length//hop - 2`` is already decided. The gain applied is
        # therefore the EXACT one -- with no latency added -- as long as this is
        # >= 0, which it is for every shipped geometry (3 + 512//160 - 2 = 4, and
        # 0 + 512//160 - 2 = 1 for a causal export: the analysis window alone
        # already supplies the hop the guard needs). A window shorter than two
        # hops is the only case that cannot be served, and it is refused rather
        # than served an unaligned gain.
        self.onset_guard_lookahead_hops = (
            self.dry_delay // self.hop_length + self.win_length // self.hop_length - 2
        )
        if self.onset_guard is not None and self.onset_guard_lookahead_hops < 0:
            raise ValueError(
                f"onset guard needs one hop of input look-ahead: at "
                f"streaming_delay_frames="
                f"{self.dry_delay // self.hop_length}, win_length="
                f"{self.win_length} and hop_length={self.hop_length} the runtime "
                f"is {-self.onset_guard_lookahead_hops} hop(s) short when an "
                "output hop is emitted, so the gain would be unaligned. Export "
                "with win_length >= 2*hop_length or a non-zero look-ahead delay."
            )
        self._pcm = None
        self._realtime_pcm = False
        self.reset()

    @staticmethod
    def _resolve_providers(provider: str, available: Sequence[str]) -> list[str]:
        return resolve_providers(provider, available, frame_graph=True)

    def reset(self, batch_size: int = 1) -> None:
        if batch_size != 1:
            raise ValueError("StreamingOrt currently supports batch_size=1 for waveform streaming")
        self._state = {
            name: np.zeros(shape, dtype=np.float32)
            for name, shape in self.manifest["state_shapes"].items()
        }
        self.extras = {}
        self.extra_history = {name: [] for name in self.extra_names}
        self.input_buffer = np.zeros(0, dtype=np.float32)
        self.ola = np.zeros(self.win_length, dtype=np.float32)
        self.ola_norm = np.zeros(self.win_length, dtype=np.float32)
        self.dry_history = np.zeros(0, dtype=np.float32)
        self.dry_history_start = 0
        # Samples taken in and samples handed out. Output index i carries input
        # index ``i - dry_delay``, so `flush` owes up to ``received + dry_delay``.
        self.received = 0
        self.emitted = 0
        self.frame_block_hops = 0
        # Onset guard: one fresh detector state per stream, so a second stream
        # starts protected again rather than inheriting the last one's anchor.
        self.guard_state = (
            self.onset_guard.streaming_state(
                hop=self.hop_length, sr=self.sample_rate
            )
            if self.onset_guard is not None
            else None
        )
        self.guard_buffer = np.zeros(0, dtype=np.float32)
        self.guard_gains: list[float] = []
        self.guard_gain_start = 0
        self.guard_hops_fed = 0
        self.guard_flushed = False
        if self._pcm is not None:
            self._pcm.reset()
        elif self._realtime_pcm:
            self.enable_realtime_pcm()

    @property
    def native_vi_pcm_enabled(self) -> bool:
        return self.native_vi_frame_enabled and self.native_pcm_enabled

    @property
    def native_pcm_enabled(self) -> bool:
        return self._pcm is not None

    def enable_realtime_pcm(self) -> None:
        """Use the PCM kernel at stream creation or following a reset."""
        model = self.selection.pcm_model
        if (model is not None and self._pcm is None and not self.received
                and not self._state["counter"][0] and not self.pcs
                and self.onset_guard is None and not self.collect_extras
                and (self.sample_rate, self.fft_length, self.win_length, self.hop_length,
                     self.freq_bins, self.dry_delay) == (16000, 512, 512, 160, 257, 480)):
            self._realtime_pcm = True
            self._pcm = model.open(self.window, self.hop_length, self.dry_delay, self.dry_blend)

    def _leave_pcm(self) -> None:
        # Transfer the exact stream position before switching to spectral frames,
        # a bulk input chunk, or a request with per-frame callbacks.
        if self._pcm is None:
            return
        self.dry_history_start = max(0, self.emitted - self.dry_delay) if self.dry_blend < 1.0 else 0
        dry_samples = self.received - self.dry_history_start if self.dry_blend < 1.0 else 0
        self.input_buffer, self.dry_history = self._pcm.snapshot(
            [self._state[name] for name in self.manifest["state_input_names"]],
            self.ola, self.ola_norm, dry_samples,
        )
        self._pcm.close()
        self._pcm = None

    @property
    def state(self) -> dict[str, np.ndarray]:
        self._leave_pcm()
        return self._state

    @state.setter
    def state(self, state: dict[str, np.ndarray]) -> None:
        self._leave_pcm()
        self._state = state

    def _remember_dry(self, samples: np.ndarray) -> None:
        """Keep the input the post-graph stages read back, and feed the guard.

        Kept whenever EITHER stage needs it: the onset guard consumes the dry
        stream even at ``dry_blend >= 1.0``, where the blend itself is a no-op.
        """
        if self.dry_blend >= 1.0 and self.onset_guard is None:
            return
        self.dry_history = np.concatenate([self.dry_history, samples])
        if self.onset_guard is not None:
            self._advance_guard(samples)

    def _advance_guard(self, samples: np.ndarray) -> None:
        """Feed whole hops of the DRY stream to the guard, in input order.

        `OnsetGuard.step` returns frame ``t`` on the call that feeds hop
        ``t + 1`` -- frame energy spans two hops -- so the first call's value
        belongs to no frame and is dropped. What is left is one gain per input
        frame, in frame order, which `_apply_guard` indexes by input sample.
        """
        hop = self.hop_length
        self.guard_buffer = np.concatenate([self.guard_buffer, samples])
        while self.guard_buffer.size >= hop:
            chunk = self.guard_buffer[:hop]
            self.guard_buffer = self.guard_buffer[hop:]
            gain, self.guard_state = self.onset_guard.step(self.guard_state, chunk)
            if self.guard_hops_fed:
                self.guard_gains.append(float(gain))
            self.guard_hops_fed += 1

    def _flush_guard(self) -> None:
        """Zero-pad the tail so the last frames get the gain offline computes.

        `OnsetGuard.frame_gain` frames ``ceil(T/hop)`` frames over a signal
        zero-padded to cover the last frame's 20 ms window. The streaming form
        reproduces that exactly by feeding the final partial hop zero-padded plus
        one whole hop of zeros -- the same padding the offline framing applies.
        Idempotent; the stream is over once it has run, so start another with
        `reset()` rather than by feeding more samples.
        """
        if self.onset_guard is None or self.guard_flushed:
            return
        self.guard_flushed = True
        hop = self.hop_length
        pad = (-self.guard_buffer.size) % hop
        tail = np.concatenate(
            [self.guard_buffer, np.zeros(pad + hop, dtype=np.float32)]
        )
        self.guard_buffer = np.zeros(0, dtype=np.float32)
        self._advance_guard(tail)

    def _apply_guard(
        self,
        out: np.ndarray,
        reference: np.ndarray,
        lo: int,
        hi: int,
        start: int,
    ) -> None:
        """``out = g*input + (1 - g)*out``, with the gain of the frame each INPUT
        sample sits in.

        ``lo``/``hi`` are absolute input sample indices and ``start`` the input
        index that ``out[0]`` carries, so this is the same alignment the blend
        above uses. Applying a hop's gain to the wrong hop of audio is the exact
        mistake `_blend_dry`'s docstring warns about for the dry reference, and
        the frame indices here are integers by construction: ``dry_delay`` is a
        whole number of hops and the OLA emits exactly one hop per frame.
        """
        hop = self.hop_length
        for frame in range(lo // hop, (hi - 1) // hop + 1):
            i = frame - self.guard_gain_start
            if not 0 <= i < len(self.guard_gains):
                held = (
                    f"{self.guard_gain_start}.."
                    f"{self.guard_gain_start + len(self.guard_gains) - 1}"
                )
                raise RuntimeError(
                    f"onset guard has no gain for input frame {frame} (holds "
                    f"{held}). A frame is decided one hop after it starts, which "
                    "the runtime's own look-ahead covers, so reaching here is a "
                    "bug rather than a configuration."
                )
            g = np.float32(self.guard_gains[i])
            a = max(lo, frame * hop)
            b = min(hi, (frame + 1) * hop)
            span = slice(a - start, b - start)
            out[span] = g * reference[a - lo : b - lo] + (1.0 - g) * out[span]

    def _forget_guard_gains(self) -> None:
        """Drop the gains no future emit can ask for, so a long stream stays flat."""
        if self.onset_guard is None:
            return
        oldest = (self.emitted - self.dry_delay) // self.hop_length
        drop = max(0, min(oldest - self.guard_gain_start, len(self.guard_gains)))
        if drop:
            self.guard_gains = self.guard_gains[drop:]
            self.guard_gain_start += drop

    def _blend_dry(self, enhanced: np.ndarray) -> np.ndarray:
        """Mix the untouched input back in, aligned to what the graph enhanced.

        Two post-graph stages share one aligned span, in the order
        `SISO.forward` applies them: ``dry_blend`` first, then the onset guard's
        ``g*input + (1 - g)*out``. That order is the mechanism -- the guard has
        to be able to restore the whole input, not ``dry_blend`` of it.

        Output samples with no corresponding input yet -- the first
        ``streaming_delay_frames`` worth, which is warm-up -- pass through
        unblended, because there is nothing to blend them with.
        """
        start = self.emitted - self.dry_delay
        self.emitted += enhanced.size
        if enhanced.size == 0 or (self.dry_blend >= 1.0 and self.onset_guard is None):
            return enhanced
        out = enhanced.astype(np.float32, copy=True)
        history_end = self.dry_history_start + self.dry_history.size
        lo = max(start, self.dry_history_start)
        hi = min(start + enhanced.size, history_end)
        if hi > lo:
            span = slice(lo - start, hi - start)
            reference = self.dry_history[
                lo - self.dry_history_start : hi - self.dry_history_start
            ]
            if self.dry_blend < 1.0:
                # Clamped HERE and again below, because
                # `Postprocessor.blend_waveform` clamps its own result and
                # `OnsetGuard.apply` then clamps the guard's: two clamps, and the
                # guard reads the first one's output. Idempotent when no guard
                # follows -- the final clip covers the same samples.
                out[span] = np.clip(
                    self.dry_blend * enhanced[span]
                    + (1.0 - self.dry_blend) * reference,
                    -1.0,
                    1.0,
                )
            if self.onset_guard is not None:
                self._apply_guard(out, reference, lo, hi, start)
        np.clip(out, -1.0, 1.0, out=out)
        keep_from = max(0, self.emitted - self.dry_delay - self.dry_history_start)
        if keep_from > 0:
            self.dry_history = self.dry_history[keep_from:]
            self.dry_history_start += keep_from
        self._forget_guard_gains()
        return out

    def run_frame(self, noisy_frame: np.ndarray) -> np.ndarray:
        """One frame. Also stashes any side-information outputs on `self.extras`.

        The state outputs do NOT start at index 1: a graph with auxiliary heads
        puts their logits between the enhanced frame and the state, so the offset
        has to come from the manifest. A wrong offset either fails loudly (a conv
        cache fed to the wrong port) or, worse, yields a state layout that happens
        to typecheck.
        """
        noisy_frame = np.asarray(noisy_frame, dtype=np.float32)
        if noisy_frame.shape != (1, self.freq_bins, 2):
            raise ValueError(f"noisy_frame must have shape (1, {self.freq_bins}, 2)")
        ort_inputs = {"noisy_frame": noisy_frame}
        ort_inputs.update(self.state)
        outputs = self.session.run(self.manifest["output_names"], ort_inputs)
        enhanced = outputs[0]
        extra_names = list(self.manifest.get("extra_output_names", []))
        first_state = 1 + len(extra_names)
        self.extras = dict(zip(extra_names, outputs[1:first_state]))
        if self.collect_extras:
            for name, value in self.extras.items():
                self.extra_history.setdefault(name, []).append(
                    float(np.asarray(value).reshape(-1)[0])
                )
        state_names = self.manifest["state_input_names"]
        state_values = outputs[first_state:]
        if len(state_values) != len(state_names):
            raise RuntimeError(
                f"graph returned {len(state_values)} state tensors for "
                f"{len(state_names)} ports; the manifest's output layout and the "
                "graph disagree"
            )
        for name, value in zip(state_names, state_values):
            self.state[name] = value
        return enhanced

    def drain_extras(self) -> dict[str, np.ndarray]:
        """The side-information collected so far, per port, then cleared.

        One value per processed frame, in order. These LEAD the emitted audio by
        `streaming_delay_frames`: they describe the bottleneck frame they were
        computed from, which the output has not reached yet. A caller aligning
        them to samples has to drop that many frames from the front.
        """
        if not self.collect_extras:
            raise RuntimeError(
                "construct StreamingOrt(collect_extras=True) to collect side "
                "information; it is off by default so a long stream cannot grow "
                "an unbounded history"
            )
        out = {name: np.asarray(vals, dtype=np.float32)
               for name, vals in self.extra_history.items()}
        self.extra_history = {name: [] for name in self.extra_names}
        return out

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        spec = np.fft.rfft(frame * self.window, n=self.fft_length).astype(np.complex64, copy=False)
        noisy_frame = spec.view(np.float32).reshape(1, self.freq_bins, 2)
        return self._synthesize(self.run_frame(noisy_frame)[0])

    def _synthesize(self, enhanced: np.ndarray) -> np.ndarray:
        enhanced_complex = enhanced[..., 0] + 1j * enhanced[..., 1]
        if self.pcs_gamma is not None:
            magnitude = np.abs(enhanced_complex)
            enhanced_complex = enhanced_complex * (
                stretch_magnitude_np(magnitude, self.pcs_gamma) / np.maximum(magnitude, 1e-8)
            )
        wav = np.fft.irfft(enhanced_complex, n=self.fft_length).astype(np.float32, copy=False)
        wav = wav[..., :self.win_length]
        return wav * self.window

    def _process_block(self, session, samples: np.ndarray, hops: int) -> np.ndarray:
        frames = np.lib.stride_tricks.sliding_window_view(samples, self.win_length)[::self.hop_length]
        spec = np.fft.rfft(frames * self.window, n=self.fft_length).astype(np.complex64)
        noisy = spec.view(np.float32).reshape(hops, self.freq_bins, 2).transpose(1, 0, 2)[None]
        enhanced, *state = session.run(
            self.manifest["output_names"], {"noisy_frame": np.ascontiguousarray(noisy), **self.state}
        )
        waveforms = self._synthesize(enhanced[0].transpose(1, 0, 2))
        self.state.update(zip(self.manifest["state_input_names"], state))
        self.frame_block_hops += hops
        return waveforms

    def prepare_frame_block(self, sample_count: int) -> None:
        """Warm the companion before timing a file with enough input to use it."""
        if self.frame_block is not None and sample_count >= self._block_span + self.dry_delay:
            self.frame_block.get()

    def _add_ola_frame(self, frame: np.ndarray) -> np.ndarray:
        self.ola += frame
        self.ola_norm += self._window_squared
        hop = self.hop_length
        emit = self.ola[:hop] / np.maximum(self.ola_norm[:hop], 1e-8)
        for buffer in (self.ola, self.ola_norm):
            buffer[:-hop] = buffer[hop:]
            buffer[-hop:] = 0.0
        return emit

    @staticmethod
    def _check_cancelled(cancel_check: Callable[[], bool] | None) -> None:
        if cancel_check is not None and cancel_check():
            raise InterruptedError("streaming inference cancelled")

    def process_samples(
        self,
        samples: np.ndarray,
        *,
        frame_callback: Callable[[], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        # The state is recurrent, so one NaN would turn every later sample into
        # NaN until `reset`; a non-finite input sample is treated as silence.
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if self._pcm is not None:
            if samples.size <= self.hop_length and frame_callback is None and cancel_check is None:
                output = self._pcm.push(samples)
                self.received += samples.size
                self.emitted += output.size
                return output
            self._leave_pcm()
        if not np.isfinite(samples).all():
            samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
        self.received += samples.size
        self._remember_dry(samples)
        self.input_buffer = np.concatenate([self.input_buffer, samples])
        chunks = []
        block = self.frame_block
        if block is not None:
            block_hops = block.spec.hops
            warmup = self.manifest["streaming_delay_frames"]
        while self.input_buffer.shape[0] >= self.win_length:
            self._check_cancelled(cancel_check)
            if (block is not None and self.input_buffer.size >= self._block_span
                    and self.state["counter"][0] >= warmup):
                session = block.get()
                if session is not None:
                    frames = self._process_block(session, self.input_buffer[:self._block_span], block_hops)
                    self.input_buffer = self.input_buffer[block_hops * self.hop_length:]
                    chunks.extend(self._blend_dry(self._add_ola_frame(frame)) for frame in frames)
                    # Commit one block as a unit. Progress still reports each
                    # emitted hop, and a cancelled request skips the next ORT run.
                    if frame_callback is not None:
                        for _ in range(block_hops):
                            self._check_cancelled(cancel_check)
                            frame_callback()
                    continue
                block = None
            frame = self.input_buffer[: self.win_length]
            self.input_buffer = self.input_buffer[self.hop_length :]
            chunks.append(self._blend_dry(self._add_ola_frame(self._process_frame(frame))))
            if frame_callback is not None:
                frame_callback()
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    def flush(
        self,
        *,
        frame_callback: Callable[[], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        """End the stream: emit every output sample that carries real input.

        The stream owes ``received + dry_delay`` samples in all. The graph only
        returns input frame t at frame ``t + streaming_delay_frames``, so this
        feeds zero frames until the overlap-add has completed the last owed
        sample -- a hop is complete once the frame starting in it has run, since
        no later frame reaches back into it. What is left in the overlap-add
        then maps to padding and holds only part of its window sum; dividing by
        that near-zero sum would blow it up, so it is dropped, not emitted.
        Idempotent; start another stream with `reset()`.
        """
        if self._pcm is not None:
            if frame_callback is None and cancel_check is None:
                output = self._pcm.flush()
                self.emitted += output.size
                return output
            self._leave_pcm()
        # No more input is coming, so the guard's last frames can be decided now
        # (they need one hop past the end, which the offline framing zero-pads).
        self._flush_guard()
        end = self.received + self.dry_delay if self.received else 0
        chunks = []
        while self.emitted < end:
            self._check_cancelled(cancel_check)
            frame = np.zeros(self.win_length, dtype=np.float32)
            n = min(self.input_buffer.size, self.win_length)
            frame[:n] = self.input_buffer[:n]
            self.input_buffer = self.input_buffer[min(self.hop_length, self.input_buffer.size) :]
            emit = self._add_ola_frame(self._process_frame(frame))
            chunks.append(self._blend_dry(emit[: end - self.emitted]))
            if frame_callback is not None:
                frame_callback()
        self._check_cancelled(cancel_check)
        self.input_buffer = np.zeros(0, dtype=np.float32)
        self.ola.fill(0.0)
        self.ola_norm.fill(0.0)
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
