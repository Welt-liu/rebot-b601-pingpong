"""Independent lossless stereo frames in one seekable file, indexed by live.jsonl."""
import struct
from pathlib import Path

import numpy as np


_SHAPE = struct.Struct("<HH")
STREAM = "stereo.zst"


class PairEncoder:
    """Predict from the preceding row of the same eye, modulo 256."""

    def __init__(self, shape):
        import zstandard

        h, w = shape
        self.raw = bytearray(_SHAPE.size + 2 * h * w)
        _SHAPE.pack_into(self.raw, 0, h, w)
        self.delta = np.ndarray((2, h, w), np.uint8, buffer=self.raw, offset=_SHAPE.size)
        self.codec = zstandard.ZstdCompressor(level=1, write_checksum=True)

    def encode(self, left, right):
        for src, dst in zip((left, right), self.delta):
            if src.dtype != np.uint8 or src.shape != dst.shape:
                raise ValueError("双目原图应为与采集配置尺寸一致的 8 位灰度图")
            dst[0] = src[0]
            np.subtract(src[1:], src[:-1], out=dst[1:])
        return self.codec.compress(self.raw)


def read_pair(folder, image):
    """Read one original pair by its recorded image reference, including legacy .npy."""
    folder = Path(folder)
    if image.endswith(".npy"):
        return np.load(folder / image, allow_pickle=False)
    import zstandard

    name, _, span = image.partition("#")
    if name != STREAM:
        raise ValueError(f"未知双目图像格式 {image}")
    offset, size = map(int, span.split(":"))
    with (folder / STREAM).open("rb") as fp:
        fp.seek(offset)
        block = fp.read(size)
    if len(block) != size:
        raise EOFError(f"双目原图未写完整 {image}")
    raw = zstandard.ZstdDecompressor().decompress(block, allow_extra_data=False)
    h, w = _SHAPE.unpack_from(raw)
    delta = np.frombuffer(raw, np.uint8, offset=_SHAPE.size).reshape(2, h, w)
    return np.cumsum(delta, axis=1, dtype=np.uint8)
