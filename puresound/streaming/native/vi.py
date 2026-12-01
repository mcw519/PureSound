"""Select the VI graph and its optional PCM implementation."""

from .dpcrn_frame import frame_available as vi_frame_available, open_frame_session, pack_frame

__all__ = ["pack_vi_frame", "vi_frame_available", "vi_frame_session"]


def pack_vi_frame(source: bytes, manifest: dict) -> bytes:
    return pack_frame(source, manifest, mamba=False)


def vi_frame_session(source: bytes, manifest: dict, library: str, threads: int | None):
    return open_frame_session(source, manifest, library, threads, mamba=False)
