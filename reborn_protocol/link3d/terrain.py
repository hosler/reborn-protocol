"""Terrain chunk decoder (and canonical encoder) for streamed terrain.

A TerrainBlock is 256 x 256 squares in 16 x 16 chunks of 16 x 16 squares.
The server streams one ``TerrainChunkEvent`` per chunk: ``int4 x, int4 y,
u32 stamp, int10 n, n bytes of zlib``. The inflated chunk is a bit stream::

    int8  mode              2 = hole flags follow, 1 = clear holes, 0 = leave
    int16 h0                signed
    256 x int8              signed deltas, row by row
    int6  N, N x int5       material ids
    if N > 1: per square, row by row:
        flag blend, intW primary, if blend: intW secondary, int4 alpha
    if mode == 2: 256 hole flags

with W = ``(N - 1).bit_length()``. Heights use 16-bit arithmetic with the
"/ 2" truncating toward zero; 8 wire units are 1 world unit. The stamp a
client reports for a cached chunk is ``crc32(canonical re-encoding) ^
0xFFFFFFFF``, where the canonical form always writes mode 2, lists only the
used materials in ascending order and stores a blend with the larger alpha
as primary.

Modified port of ``render/terrain.cpp`` (chunk decoder and encoder only) of
the third-party 3D engine reproduction (Apache-2.0, see NOTICE at the repository root; upstream file: third-party/graal-client-repro/common/cpp/graal3dengine/render/terrain.cpp).
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .bitstream import BitReader, BitWriter, DecodeError
from .limits import MAX_TERRAIN_EVENT_BYTES, MAX_TERRAIN_INFLATED, TERRAIN_CHUNKS, TERRAIN_CHUNK_SIZE

N = TERRAIN_CHUNK_SIZE
SQUARES = N * N

#: Wire height units per world unit.
HEIGHT_UNITS_PER_METRE = 8

HOLES_LEAVE = 0
HOLES_CLEAR = 1
HOLES_SET = 2


def _s8(v: int) -> int:
    return ((v + 128) & 0xFF) - 128


def _s16(v: int) -> int:
    return ((v + 0x8000) & 0xFFFF) - 0x8000


def _div2(v: int) -> int:
    """C integer ``v / 2``: truncates toward zero."""
    return -((-v) >> 1) if v < 0 else v >> 1


@dataclass
class TerrainChunk:
    """One decoded chunk; the lists are row-major, ``y * 16 + x``."""

    heights: List[int] = field(default_factory=lambda: [0] * SQUARES)       # signed wire units
    materials: List[int] = field(default_factory=lambda: [0] * SQUARES)     # primary material id
    secondary: List[int] = field(default_factory=lambda: [0] * SQUARES)     # blend partner id
    blend: List[int] = field(default_factory=lambda: [0] * SQUARES)         # primary share 0..15 (0 = no blend)
    holes: List[int] = field(default_factory=lambda: [0] * SQUARES)
    hole_mode: int = HOLES_LEAVE

    def height_metres(self, x: int, y: int) -> float:
        return self.heights[y * N + x] / HEIGHT_UNITS_PER_METRE


def decode_chunk(data: bytes) -> TerrainChunk:
    """Decode one inflated chunk. Raises :class:`DecodeError` when it is truncated."""
    r = BitReader(data)
    mode = r.bits(8)
    h0 = _s16(r.bits(16))
    d = [[_s8(r.bits(8)) for _ in range(N)] for _ in range(N)]
    h = [[0] * N for _ in range(N)]
    h[0][0] = h0
    for x in range(1, N):
        h[0][x] = _s16(h[0][x - 1] + d[0][x])
    for y in range(1, N):
        h[y][0] = _s16(h[y - 1][0] + d[y][0])
    for y in range(1, N):
        for x in range(1, N):
            d[y][x] = _s8(d[y][x] + _div2(d[y - 1][x] + d[y][x - 1]))
            h[y][x] = _s16(_div2(h[y - 1][x] + h[y][x - 1]) + d[y][x])
    count = r.bits(6)
    ids = [r.bits(5) for _ in range(count)]
    chunk = TerrainChunk(heights=[h[y][x] for y in range(N) for x in range(N)])
    if count > 1:
        w = (count - 1).bit_length()
        for i in range(SQUARES):
            blend = r.flag()
            primary = r.bits(w)
            mat = ids[primary] if primary < count else 0
            if blend:
                second = r.bits(w)
                a = r.bits(4)
                other = ids[second] if second < count else 0
                if a * 16 < 255 - a * 16:  # the larger alpha is primary
                    mat, other = other, mat
                    a = (255 - a * 16) // 16
                chunk.secondary[i] = other
                chunk.blend[i] = a
            chunk.materials[i] = mat
    elif count == 1:
        chunk.materials = [ids[0]] * SQUARES
    chunk.hole_mode = HOLES_SET if mode == 2 else (HOLES_CLEAR if mode == 1 else HOLES_LEAVE)
    if mode == 2:
        chunk.holes = [1 if r.flag() else 0 for _ in range(SQUARES)]
    return chunk


def inflate_chunk(compressed: bytes) -> Optional[bytes]:
    """zlib-inflate a chunk, output bounded; ``None`` when it is corrupt or too large."""
    d = zlib.decompressobj()
    try:
        out = d.decompress(compressed, MAX_TERRAIN_INFLATED)
    except zlib.error:
        return None
    if d.unconsumed_tail:  # more output than the cap
        return None
    return out


def corrupt_chunk() -> TerrainChunk:
    """What a chunk with corrupt zlib is applied as: height 0, material 0, holes left."""
    return decode_chunk(bytes(1 + 2 + 256 + 1))


def decode_compressed_chunk(compressed: bytes):
    """Returns ``(chunk, corrupt)``; a corrupt stream gives the all-zero chunk."""
    plain = inflate_chunk(compressed)
    if plain is not None:
        try:
            return decode_chunk(plain), False
        except DecodeError:
            pass
    return corrupt_chunk(), True


def encode_chunk(chunk: TerrainChunk) -> bytes:
    """The canonical re-encoding of a chunk (mode 2, used materials ascending)."""
    hh = chunk.heights
    d = [[0] * N for _ in range(N)]

    def clamp(v: int) -> int:
        return -127 if v < -127 else (127 if v > 127 else v)

    for x in range(1, N):
        d[0][x] = clamp(hh[x] - hh[x - 1])
    for y in range(1, N):
        d[y][0] = clamp(hh[y * N] - hh[(y - 1) * N])
        for x in range(1, N):
            d[y][x] = clamp(hh[y * N + x] - _div2(hh[(y - 1) * N + x] + hh[y * N + x - 1]))
    for y in range(N - 1, 0, -1):
        for x in range(N - 1, 0, -1):
            d[y][x] = clamp(d[y][x] - _div2(d[y - 1][x] + d[y][x - 1]))
    w = BitWriter()
    w.bits(2, 8)
    w.bits(hh[0] & 0xFFFF, 16)
    for row in d:
        for v in row:
            w.bits(v & 0xFF, 8)
    used = [False] * 32
    for i in range(SQUARES):
        used[chunk.materials[i] & 31] = True
        if chunk.blend[i]:
            used[chunk.secondary[i] & 31] = True
    index = [0] * 32
    count = 0
    for i in range(32):
        if used[i]:
            index[i] = count
            count += 1
    w.bits(count, 6)
    for i in range(32):
        if used[i]:
            w.bits(i, 5)
    if count > 1:
        bits = (count - 1).bit_length()
        for i in range(SQUARES):
            blend = chunk.blend[i] != 0
            w.flag(blend)
            w.bits(index[chunk.materials[i] & 31], bits)
            if blend:
                w.bits(index[chunk.secondary[i] & 31], bits)
                w.bits(chunk.blend[i] & 15, 4)
    for i in range(SQUARES):
        w.flag(chunk.holes[i] != 0)
    return w.to_bytes()


def chunk_stamp(plain: bytes) -> int:
    """The stamp of a chunk's canonical encoding."""
    return (zlib.crc32(plain) & 0xFFFFFFFF) ^ 0xFFFFFFFF


def pack_chunk(chunk: TerrainChunk) -> bytes:
    """Canonical encoding, zlib-compressed (what the cache and a server send)."""
    return zlib.compress(encode_chunk(chunk), 9)


# -- server side: settling, stamps, heights.info, the 256-chunk builder -------------------

SETTLE_LIMIT = 16
#: Squares along one side of the whole terrain (16 x 16 chunks of 16 x 16 squares).
GRID = TERRAIN_CHUNKS * TERRAIN_CHUNK_SIZE
MAX_MATERIALS = 31
MAX_MATERIAL_NAME_BYTES = 64
_MATERIAL_NAME = re.compile(r"^[A-Za-z0-9_.\-]+$")


class TerrainBuildError(ValueError):
    """The terrain a host supplied cannot be streamed (bad size, bad name, a chunk over the event limit)."""


def settle_chunk(chunk: TerrainChunk) -> bytes:
    """Encode, decode and re-encode until the bytes stop changing; returns the settled inflated bytes.

    Steps over 127 per square are lossy, and a client stamps its own re-encoding of what it
    decoded, so a server that sends the settled form gets matching stamps back (terrain-512.md).
    Raises :class:`TerrainBuildError` if no fixed point is reached.
    """
    data = encode_chunk(chunk)
    for _ in range(SETTLE_LIMIT):
        again = encode_chunk(decode_chunk(data))
        if again == data:
            return data
        data = again
    raise TerrainBuildError("chunk does not settle")


def settled_stamp(settled: bytes) -> int:
    """The stamp the server sends and the client reports back: crc32 of the settled inflated
    bytes, inverted (``chunk_stamp``)."""
    return chunk_stamp(settled)


def chunk_fits_event(compressed: bytes) -> bool:
    """A TerrainChunkEvent carries at most 1023 compressed bytes (int10), and at least one."""
    return 0 < len(compressed) <= MAX_TERRAIN_EVENT_BYTES


def write_heights_info(names: Sequence[str]) -> bytes:
    """``heights.info``: one material texture name per line (the ``setmaterials`` text uses commas).

    Names are bare file names: letters, digits, ``_ . -`` only, at most 64 bytes, at most 31 of them
    (a chunk's material ids are 5 bits).
    """
    if not names or len(names) > MAX_MATERIALS:
        raise TerrainBuildError("1 to %d material names required" % MAX_MATERIALS)
    for n in names:
        if not _MATERIAL_NAME.match(n) or len(n) > MAX_MATERIAL_NAME_BYTES or n.startswith("."):
            raise TerrainBuildError("bad material name %r" % (n,))
    return ("\n".join(names) + "\n").encode("ascii")


@dataclass
class StreamChunk:
    """One chunk ready to send: compressed settled bytes and the stamp of the settled inflated bytes."""

    x: int
    y: int
    data: bytes
    stamp: int


def heightmap_to_chunks(heights: Sequence[Sequence[float]],
                        materials: Optional[Sequence[Sequence[int]]] = None) -> Dict[Tuple[int, int], StreamChunk]:
    """Cut a 256 x 256 heightmap (metres, ``heights[y][x]``) into the 256 stream chunks.

    ``materials[y][x]`` are ids 0..30 into ``heights.info`` (default all 0). Heights become wire
    units (8 per metre, clamped to 16 bits); each chunk is settled, compressed and checked against
    the event size limit (:class:`TerrainBuildError` if one does not fit).
    """
    if len(heights) != GRID or any(len(row) != GRID for row in heights):
        raise TerrainBuildError("heightmap must be %d x %d" % (GRID, GRID))
    if materials is not None and (len(materials) != GRID or any(len(row) != GRID for row in materials)):
        raise TerrainBuildError("material map must be %d x %d" % (GRID, GRID))
    out: Dict[Tuple[int, int], StreamChunk] = {}
    n = TERRAIN_CHUNK_SIZE
    for cy in range(TERRAIN_CHUNKS):
        for cx in range(TERRAIN_CHUNKS):
            c = TerrainChunk()
            for y in range(n):
                for x in range(n):
                    h = heights[cy * n + y][cx * n + x]
                    if h != h:  # NaN
                        raise TerrainBuildError("NaN height")
                    c.heights[y * n + x] = max(-32768, min(32767, int(round(h * HEIGHT_UNITS_PER_METRE))))
                    if materials is not None:
                        m = int(materials[cy * n + y][cx * n + x])
                        if not 0 <= m < MAX_MATERIALS:
                            raise TerrainBuildError("material id out of range")
                        c.materials[y * n + x] = m
            settled = settle_chunk(c)
            z = zlib.compress(settled, 9)
            if not chunk_fits_event(z):
                raise TerrainBuildError("chunk (%d, %d) compresses to %d bytes, over the event limit" % (cx, cy, len(z)))
            out[(cx, cy)] = StreamChunk(cx, cy, z, settled_stamp(settled))
    return out
