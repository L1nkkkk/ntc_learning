"""Reversible byte-plane experiment. One tag byte and the raw FP16 head are in the compressed package."""

import numpy as np
import zstandard as zs
from plan3 import L, d, SHA, require
from time import perf_counter


def mode_ids(q):
    lo = q[:, 0]
    assert np.all(lo != 0)
    return (lo & (~lo + np.uint8(1))).copy()


def make(x, k):
    q = np.frombuffer(x, "u1").reshape(-1, 16)
    if k == "original":
        return x
    if k == "transpose":
        return q.T.tobytes()
    ids = mode_ids(q)
    parts = [q[ids == i] for i in np.unique(ids)]
    if k == "group8":
        return ids.tobytes() + b"".join(z.T.tobytes() for z in parts)
    # Pack each bit plane. Per-group padding to whole bytes depends solely on mode counts.
    return ids.tobytes() + b"".join(
        np.packbits(np.unpackbits(z, axis=1).T, axis=1).tobytes() for z in parts
    )


def unmake(x, k, n):
    if k == "original":
        return x
    if k == "transpose":
        return np.frombuffer(x, "u1").reshape(16, -1).T.tobytes()
    offset = n // 16
    ids = np.frombuffer(x[:offset], "u1")
    dst = np.empty((len(ids), 16), "u1")
    for i in np.unique(ids):
        m = int(np.sum(ids == i))
        length = m * 16 if k == "group8" else ((m + 7) // 8) * 128
        a = np.frombuffer(x[offset : offset + length], "u1")
        offset += length
        dst[ids == i] = (
            a.reshape(16, m).T
            if k == "group8"
            else np.packbits(np.unpackbits(a.reshape(128, -1), axis=1)[:, :m].T, axis=1)
        )
    assert offset == len(x) and np.array_equal(mode_ids(dst), ids)
    return dst.tobytes()


def assess(blob):
    raw, head = blob[: L.chain], blob[L.chain :]
    require(len(blob) == d.BYTES, "bad payload length")
    data = {}
    for j, k in enumerate(("original", "group8")):
        tick = perf_counter()
        packed = bytes([j]) + zs.ZstdCompressor(level=9, threads=0).compress(make(raw, k) + head)
        mid = perf_counter()
        back = zs.ZstdDecompressor().decompress(packed[1:])
        restored = unmake(back[:-162], k, len(raw)) + back[-162:]
        t = perf_counter()
        require(restored == blob, "lossless package failed")
        data[k] = dict(bytes=len(packed), sha=SHA(packed), encode_s=mid - tick, decode_s=t - mid)
    return data
