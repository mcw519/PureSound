"""Pack released DPCRN frame graphs for the Apple Silicon CPU kernel."""

from __future__ import annotations

import hashlib
import platform
import sys
from pathlib import Path

import numpy as np


def frame_available() -> bool:
    return (
        sys.platform == "darwin"
        and platform.machine() == "arm64"
        and int(platform.release().partition(".")[0]) >= 23
    )


def pack_frame(source: bytes, manifest: dict, *, mamba: bool) -> bytes:
    """Keep the original spectrum and state ports, with weights packed at load."""
    import onnx
    from onnx import helper, numpy_helper

    key = "mamba_frame_sha256" if mamba else "vi_frame_sha256"
    expected = (manifest.get("cpu_optimization") or {}).get(key)
    if not expected or hashlib.sha256(source).hexdigest() != expected:
        raise ValueError("native frame is not paired with this ONNX graph")
    state = [
        "down_cache_0", "down_cache_1", "down_cache_2",
        "up_cache_0", "up_cache_1", "up_cache_2",
        "h_0", "h_1", "c_0", "c_1", "skip_cache_1", "skip_cache_2", "noisy_cache", "counter",
    ]
    model = onnx.load_from_string(source)
    graph = model.graph
    input_names = ["noisy_frame", *state]
    output_names = ["enhanced_frame", *["next_" + name for name in state]]
    if (manifest.get("quantization") or manifest.get("extra_output_names")
            or manifest.get("streaming_delay_frames") != 3
            or state != manifest.get("state_input_names")
            or input_names != manifest.get("input_names") or output_names != manifest.get("output_names")
            or input_names != [port.name for port in graph.input]
            or output_names != [port.name for port in graph.output]):
        raise ValueError("native frame requires the released FP32 spectrum and state ports")

    nodes = {node.name: node for node in graph.node}
    values = {weight.name: numpy_helper.to_array(weight) for weight in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and node.attribute[0].type == onnx.AttributeProto.TENSOR:
            values[node.output[0]] = numpy_helper.to_array(helper.get_attribute_value(node.attribute[0]))
        elif node.op_type == "Identity" and node.input[0] in values:
            values[node.output[0]] = values[node.input[0]]

    def params(name, op):
        node = nodes[name]
        if node.op_type != op or node.domain:
            raise ValueError(f"native frame expected {op} at {name}")
        return [values[key] for key in node.input[1:]]

    prefix = "system_model.backbone.input_norm."
    packed = [values[prefix + name] for name in ("gamma", "beta")]
    channels = []
    for index in range(3):
        weight, bias = params(f"/cnn_down.{index}.1/Conv", "Conv")
        channels.append(weight.shape[0])
        # The frequency patch contains [frequency tap, time tap, channel].
        packed.extend((weight.transpose(0, 2, 3, 1), bias))
        packed.extend(params(f"/cnn_down.{index}.3/PRelu", "PRelu"))

    def projection(index):
        suffix = f"_{index}" if index else ""
        return params(f"/proj{suffix}/Gemm", "Gemm")

    def mamba_parameters(index, suffix):
        prefix = f"system_model.backbone.dprnn_block{index + 1}."
        context = prefix + "context_bottleneck."
        recurrent = prefix + "inter_rnn."
        conv = params("/Mul_10" if index else "/Mul", "Mul")[0]
        delta = params("/MatMul_4" if index else "/MatMul_1", "MatMul")[0]
        bias = params("/Add_8" if index else "/Add_2", "Add")[0]
        decay = nodes["/Exp_2" if index else "/Exp"]
        if decay.op_type != "Exp" or decay.domain:
            raise ValueError("native Mamba frame expected a constant decay exponent")
        skip = nodes["/Mul_17" if index else "/Mul_7"]
        skip_weight, = [values[name] for name in skip.input if name in values]
        return [
            values[context + "pool"], values[context + "expand"],
            *params(f"/in_proj{suffix}/MatMul", "MatMul"), conv, values[recurrent + "conv1d.bias"],
            *params(f"/x_proj{suffix}/MatMul", "MatMul"), delta, bias,
            -np.exp(values[decay.input[0]]), skip_weight,
            *params(f"/out_proj{suffix}/MatMul", "MatMul"),
            *params(f"/inter_norm{suffix}/LayerNormalization", "LayerNormalization"),
        ]

    hidden_widths = []
    for index, suffix in enumerate(("", "_1")):
        lstm = nodes[f"/rnn{suffix}/LSTM"]
        if lstm.op_type != "LSTM" or lstm.domain:
            raise ValueError("native frame expected a bidirectional ONNX LSTM")
        wx, wh, bias = (values[name] for name in lstm.input[1:4])
        hidden = wh.shape[-1]
        hidden_widths.append(hidden)
        gates = 4 * hidden
        packed.extend((wx, wh.transpose(0, 2, 1), bias[:, :gates] + bias[:, gates:]))
        packed.extend(projection(index if mamba else 2 * index))
        packed.extend(params(f"/intra_norm{suffix}/LayerNormalization", "LayerNormalization"))
        if mamba:
            packed.extend(mamba_parameters(index, suffix))
        else:
            packed.extend(params(f"/Gemm{suffix}", "Gemm"))
            packed.extend(projection(2 * index + 1))
            packed.extend(params(f"/inter_norm{suffix}/LayerNormalization", "LayerNormalization"))

    for index in range(3):
        weight, bias = params(f"/cnn_up.{index}.0/ConvTranspose", "ConvTranspose")
        # One GEMM produces both time taps for every frequency tap.
        packed.extend((weight.transpose(2, 3, 1, 0), bias))
        if index < 2:
            norm = f"/cnn_up.{index}.1/BatchNormalization"
            gain, shift, mean, variance = params(norm, "BatchNormalization")
            eps = next(helper.get_attribute_value(attr) for attr in nodes[norm].attribute
                       if attr.name == "epsilon")
            scale = gain / np.sqrt(variance + eps)
            packed.extend((scale, shift - mean * scale))
            packed.extend(params(f"/cnn_up.{index}.2/PRelu", "PRelu"))

    expected_channels = hidden_widths[0] if mamba else 128
    if (len(packed) != (63 if mamba else 49) or channels[2] != expected_channels
            or hidden_widths[0] != hidden_widths[1]
            or not all(weight.dtype == np.float32 for weight in packed)):
        raise ValueError("native frame has an unsupported weight layout")
    weights = [numpy_helper.from_array(weight.flatten(), f"frame_weight_{i}")
               for i, weight in enumerate(packed)]
    domain = "com.puresound.dpcrn" if mamba else "com.puresound.vi"
    node = helper.make_node(
        "MambaFrame" if mamba else "ViFrame",
        [*input_names, *[weight.name for weight in weights]], output_names,
        domain=domain, low_channels=channels[0], middle_channels=channels[1], hidden=hidden_widths[0],
    )
    # The custom op returns the corresponding input shape for every port.
    # Publish those shapes because ORT no longer sees the original Slice nodes.
    outputs = [onnx.ValueInfoProto(name=name, type=port.type)
               for name, port in zip(output_names, graph.input)]
    single_hop = helper.make_graph([node], "puresound_dpcrn_frame", graph.input, outputs, weights)
    imports = [*model.opset_import, helper.make_opsetid(domain, 1)]
    return helper.make_model(single_hop, opset_imports=imports, ir_version=model.ir_version).SerializeToString()


def frame_session(graph: bytes, library: str, threads: int | None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads or 1
    options.register_custom_ops_library(str(Path(library).resolve()))
    return ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])


def open_frame_session(source: bytes, manifest: dict, library: str, threads: int | None, *, mamba: bool):
    graph = pack_frame(source, manifest, mamba=mamba)
    session = frame_session(graph, library, threads)
    state_shapes = manifest["state_shapes"]
    pcm_model = None
    if mamba or state_shapes.get("h_0") == [1, 64, 128]:
        from .pcm import PcmModel

        pcm_model = PcmModel.from_graph(graph, library, state_shapes, mamba=mamba)
    return session, pcm_model
