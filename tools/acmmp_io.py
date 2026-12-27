"""Shared input checks for the prior and Gaussian splatting tools."""
from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np


def read_dmb(path: Path, channels: int | None = None) -> np.ndarray:
    """Read an interleaved, little-endian ACMMP float32 map with an exact payload."""
    with path.open("rb") as f:
        header = f.read(16)
        if len(header) != 16:
            raise ValueError(f"Truncated DMB header: {path}")
        ver, h, w, c = struct.unpack("<4I", header)
        if (ver != 1 or not h or not w or c not in (1, 3)
                or (channels is not None and c != channels)
                or os.fstat(f.fileno()).st_size != 16 + h * w * c * 4):
            raise ValueError(f"Invalid DMB header or payload length: {path}")
        data = np.fromfile(f, dtype="<f4")
    return data.reshape((h, w)) if c == 1 else data.reshape((h, w, c))


def read_pair_ids(pair_txt: Path) -> list[int]:
    tokens = iter(pair_txt.read_text().split())
    ids = []
    try:
        for _ in range(int(next(tokens))):
            vid, count = int(next(tokens)), int(next(tokens))
            if not 0 <= vid <= 0xffffffff or count < 0:
                raise ValueError
            ids.append(vid)
            for _ in range(count):
                if not 0 <= int(next(tokens)) <= 0xffffffff or not np.isfinite(float(next(tokens))):
                    raise ValueError
    except (ValueError, StopIteration) as exc:
        raise ValueError(f"Invalid pair list: {pair_txt}") from exc
    if not ids or len(set(ids)) != len(ids) or next(tokens, None) is not None:
        raise ValueError(f"Empty, duplicate or inconsistent view list: {pair_txt}")
    return ids


def colmap_image_records(path: Path):
    with path.open() as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            header = line.strip().split(maxsplit=9)
            observations = next(f, None)  # An empty line is a valid zero-observation image.
            if len(header) != 10 or observations is None:
                raise ValueError(f"Invalid COLMAP image record in {path}")
            yield header, observations
