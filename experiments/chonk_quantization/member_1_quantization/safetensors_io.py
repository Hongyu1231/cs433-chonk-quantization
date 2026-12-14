"""Streaming safetensors reader/writer used by the CPU-only exporter.

The exporter must run on a CPU node over a ~240 GB BF16 checkpoint without
loading a whole shard, and without torch. safetensors is a fixed, documented
layout (8-byte little-endian header length, JSON header, raw tensor bytes), so
this module memory-maps tensors and streams new shards with running SHA256.
BF16 is exposed as its raw ``uint16`` bit pattern; use the converters below.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

NUMPY_DTYPES: dict[str, np.dtype] = {
    "BF16": np.dtype("<u2"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    # Raw IEEE-like FP8 bits. Conversion/scaling is owned by float_formats.py.
    "F8_E4M3": np.dtype("u1"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "I64": np.dtype("<i8"),
    "BOOL": np.dtype("?"),
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int  # absolute byte offset in the file
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.start


def read_header(path: Path) -> tuple[dict[str, TensorInfo], dict[str, str]]:
    """Return tensor descriptors (absolute offsets) and the free-form metadata."""
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
    base = 8 + length
    metadata = header.pop("__metadata__", None) or {}
    tensors = {}
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        info = TensorInfo(name, entry["dtype"], tuple(entry["shape"]), base + start, base + end)
        if entry["dtype"] not in NUMPY_DTYPES:
            raise ValueError(f"{path}: unsupported dtype {entry['dtype']} for {name}")
        expected = int(np.prod(info.shape, dtype=np.int64)) * NUMPY_DTYPES[info.dtype].itemsize
        if expected != info.nbytes:
            raise ValueError(f"{path}: {name} has {info.nbytes} bytes, expected {expected}")
        tensors[name] = info
    return tensors, metadata


def read_array(path: Path, info: TensorInfo) -> np.ndarray:
    """Memory-map one tensor in its storage dtype (BF16 as raw uint16)."""
    return np.memmap(path, dtype=NUMPY_DTYPES[info.dtype], mode="r", offset=info.start, shape=info.shape)


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return np.left_shift(np.asarray(bits, dtype=np.uint32), 16).view(np.dtype(np.float32))


def f32_to_bf16(values: np.ndarray) -> np.ndarray:
    """Round finite float32 values to BF16 (nearest, ties to even); return raw bits."""
    raw = np.ascontiguousarray(values, dtype=np.float32).view(np.dtype(np.uint32))
    rounding = np.uint32(0x7FFF) + (np.right_shift(raw, 16) & np.uint32(1))
    return np.right_shift(raw + rounding, 16).astype(np.uint16)


def file_sha256(path: Path, chunk: int = 64 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


class SafetensorsWriter:
    """Write a shard whose tensor list is fixed up front; data streams in order.

    Each tensor may be supplied in several chunks (e.g. one expert at a time);
    the writer checks that every tensor receives exactly its declared size.
    """

    def __init__(
        self,
        path: Path,
        layout: list[tuple[str, str, tuple[int, ...]]],
        metadata: dict[str, str] | None = None,
    ) -> None:
        header: dict[str, object] = {"__metadata__": metadata or {"format": "pt"}}
        self._sizes: list[tuple[str, int]] = []
        offset = 0
        for name, dtype, shape in layout:
            size = int(np.prod(shape, dtype=np.int64)) * NUMPY_DTYPES[dtype].itemsize
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
            self._sizes.append((name, size))
            offset += size
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        self.path = path
        self._handle: BinaryIO = path.open("xb")
        self._digest = hashlib.sha256()
        self._index = 0
        self._written = 0
        self._emit(struct.pack("<Q", len(encoded)) + encoded)

    def _emit(self, data: bytes | memoryview) -> None:
        self._handle.write(data)
        self._digest.update(data)

    def write(self, name: str, array: np.ndarray) -> None:
        """Append bytes for ``name`` (the whole tensor or its next chunk)."""
        while self._index < len(self._sizes) and self._written == self._sizes[self._index][1]:
            self._index += 1
            self._written = 0
        if self._index >= len(self._sizes) or self._sizes[self._index][0] != name:
            raise ValueError(f"{self.path}: unexpected write for {name}")
        data = memoryview(np.ascontiguousarray(array)).cast("B")
        if self._written + data.nbytes > self._sizes[self._index][1]:
            raise ValueError(f"{self.path}: too many bytes for {name}")
        self._emit(data)
        self._written += data.nbytes

    def close(self) -> str:
        """Finish the file and return its SHA256; fails if any tensor is short."""
        remaining = [n for n, s in self._sizes[self._index + 1 :] if s] if self._sizes else []
        current_short = self._sizes and self._written != self._sizes[self._index][1]
        self._handle.close()
        if current_short or remaining:
            raise ValueError(f"{self.path}: incomplete tensor data")
        return self._digest.hexdigest()
