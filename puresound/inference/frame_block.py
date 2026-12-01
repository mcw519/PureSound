"""Manifest contract and lazy session for a multi-hop CPU companion."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import threading
import warnings


@dataclass(frozen=True)
class FrameBlockSpec:
    path: Path
    sha256: str
    frame_sha256: str
    hops: int
    threads: int

    @classmethod
    def from_manifest(cls, frame_path, manifest):
        record = (manifest.get("cpu_optimization") or {}).get("frame_block")
        if record is None:
            return None
        if not isinstance(record, dict):
            raise ValueError("frame block record must be an object")
        path = record.get("path")
        if not isinstance(path, str) or Path(path).name != path or path == frame_path.name:
            raise ValueError("frame block path must name a sibling of the frame graph")
        hops, threads = record.get("hops"), record.get("intra_op_num_threads")
        delay = manifest.get("streaming_delay_frames", 0)
        if (type(hops) is not int or hops <= max(1, delay) or type(threads) is not int
                or threads < 1 or delay <= 0 or "counter" not in manifest.get("state_shapes", {})
                or manifest.get("extra_output_names") or manifest.get("quantization")):
            raise ValueError("frame block requires FP32 look-ahead, a counter, and valid hop/thread counts")
        sha256, frame_sha256 = record.get("sha256"), record.get("frame_sha256")
        for digest in (sha256, frame_sha256):
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError("frame block requires SHA256 digests for both graphs")
        return cls(frame_path.with_name(path), sha256, frame_sha256, hops, threads)

    def validate_ports(self, frame_session, block_session) -> None:
        for frame_ports, block_ports in (
            (frame_session.get_inputs(), block_session.get_inputs()),
            (frame_session.get_outputs(), block_session.get_outputs()),
        ):
            expected = [(port.name, port.shape, port.type) for port in frame_ports]
            name, shape, dtype = expected[0]
            expected[0] = name, [shape[0], shape[1], self.hops, shape[2]], dtype
            if expected != [(port.name, port.shape, port.type) for port in block_ports]:
                raise ValueError("frame block graph ports disagree with the frame graph")


class FrameBlockSession:
    """Load once on the first eligible block, including across shared streams."""

    def __init__(self, spec, frame_session, threads=None):
        self.spec = spec
        self.threads = threads or min(spec.threads, os.cpu_count() or 1)
        self._frame_session = frame_session
        self._loaded = False
        self._session = None
        self._lock = threading.Lock()

    def get(self):
        import onnxruntime as ort

        with self._lock:
            if not self._loaded:
                self._loaded = True
                try:
                    graph = self.spec.path.read_bytes()
                    if hashlib.sha256(graph).hexdigest() != self.spec.sha256:
                        raise ValueError("frame block SHA256 mismatch")
                    options = ort.SessionOptions()
                    options.intra_op_num_threads = self.threads
                    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                    session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
                    self.spec.validate_ports(self._frame_session, session)
                    self._session = session
                except Exception as exc:
                    warnings.warn(f"Could not load {self.spec.path.name}: {exc}; using the frame graph",
                                  RuntimeWarning, stacklevel=2)
            return self._session
