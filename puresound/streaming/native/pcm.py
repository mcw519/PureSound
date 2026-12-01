"""Bindings for the optional single-hop DPCRN PCM runtime."""

import ctypes as ct
from pathlib import Path
from weakref import finalize

import numpy as np


def _address(array: np.ndarray) -> int:
    return array.__array_interface__["data"][0]


class PcmModel:
    def __init__(self, library, handle):
        self._library = library
        self._handle = handle
        self._close = finalize(self, library.puresound_vi_pcm_model_destroy, handle)

    @classmethod
    def from_graph(cls, graph: bytes, library_path: str, state_shapes: dict, *, mamba: bool = False):
        import onnx
        from onnx import numpy_helper

        try:
            library = ct.CDLL(str(Path(library_path).resolve()))
        except OSError:
            return None
        pointer, size, gain = ct.c_void_p, ct.c_size_t, ct.c_float
        # The shared stream ABI keeps the symbols shipped by the original VI library.
        functions = {
            "model_destroy": (None, (pointer,)),
            "open": (pointer, (pointer, pointer, gain, gain)),
            "close": (None, (pointer,)),
            "reset": (None, (pointer,)),
            "push": (size, (pointer, pointer, size, pointer)),
            "flush": (size, (pointer, pointer)),
            "snapshot": (size, (pointer, pointer, pointer, pointer, pointer, pointer)),
        }
        try:
            for name, (result, arguments) in functions.items():
                function = getattr(library, f"puresound_vi_pcm_{name}")
                function.restype = result
                function.argtypes = arguments
            create = library.puresound_mamba_pcm_model if mamba else library.puresound_vi_pcm_model
            create.restype = pointer
            create.argtypes = (pointer, pointer, size, ct.c_int) if mamba else (pointer, pointer, size)
        except AttributeError:
            # Older libraries still supply the ORT frame operator.
            return None

        packed = onnx.load_from_string(graph).graph
        for port in packed.input[1:]:
            shape = [dim.dim_value for dim in port.type.tensor_type.shape.dim]
            if state_shapes.get(port.name) != shape:
                return None
        weights = [numpy_helper.to_array(weight) for weight in packed.initializer]
        addresses = (pointer * len(weights))(*map(_address, weights))
        sizes = (size * len(weights))(*(weight.size for weight in weights))
        args = (addresses, sizes, len(weights))
        handle = create(*args, state_shapes["h_0"][1]) if mamba else create(*args)
        return cls(library, handle) if handle else None

    def open(self, window: np.ndarray, hop: int, delay: int, wet: float):
        handle = self._library.puresound_vi_pcm_open(self._handle, _address(window), wet, 1.0 - wet)
        if handle:
            return PcmStream(self, handle, hop, len(window), delay)
        return None

    def close_stream(self, handle):
        self._library.puresound_vi_pcm_close(handle)


class PcmStream:
    def __init__(self, model: PcmModel, handle, hop: int, window: int, delay: int):
        library = model._library
        self._handle = handle
        # The bound method retains the model until after the stream closes.
        self.close = finalize(self, model.close_stream, handle)
        self._push = library.puresound_vi_pcm_push
        self._reset = library.puresound_vi_pcm_reset
        self._flush = library.puresound_vi_pcm_flush
        self._snapshot = library.puresound_vi_pcm_snapshot
        self._hop = hop
        self._window = window
        self._capacity = window - 1 + hop + delay

    def push(self, samples: np.ndarray) -> np.ndarray:
        samples = np.ascontiguousarray(samples)
        out = np.empty(self._hop, dtype=np.float32)
        size = self._push(self._handle, _address(samples), samples.size, _address(out))
        return out if size == self._hop else out[:size]

    def reset(self) -> None:
        self._reset(self._handle)

    def flush(self) -> np.ndarray:
        out = np.empty(self._capacity, dtype=np.float32)
        size = self._flush(self._handle, _address(out))
        return out[:size]

    def snapshot(self, state, ola, norm, dry_samples):
        addresses = (ct.c_void_p * len(state))(*map(_address, state))
        buffered = np.empty(self._window, dtype=np.float32)
        dry = np.empty(dry_samples, dtype=np.float32)
        size = self._snapshot(self._handle, addresses, _address(buffered), _address(ola),
                              _address(norm), _address(dry))
        return buffered[:size], dry
