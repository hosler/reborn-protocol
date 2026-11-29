"""Torque-style bit stream used by the 3D client's UDP link.

Bits are packed least significant bit first inside each byte; an N-bit field
is written low bit first; ``f32`` is the raw IEEE-754 single as 32 bits.
Two string forms exist:

* ``string``: flag H, u8 length, then either ``length`` Huffman codes (H=1) or
  ``length`` raw bytes (H=0). A writer picks Huffman when that is shorter.
* ``pstring`` (inside data packets): flag P; when P is set an int8 ``keep``
  and a ``string`` follow and the value is ``previous[:keep] + rest``, where
  ``previous`` is the last string read in the same packet; otherwise a plain
  ``string`` follows.

Modified port of the bit stream in the third-party 3D engine reproduction
(Apache-2.0, see NOTICE at the repository root; upstream file: third-party/graal-client-repro/common/cpp/graal3dengine/src/bits.cpp): the reader raises :class:`DecodeError`
where the original returns zeros and sets an overrun flag.
"""
from __future__ import annotations

import struct
from typing import Optional

from . import huffman

__all__ = ["DecodeError", "BitReader", "BitWriter", "f32_from_bits", "f32_to_bits"]


class DecodeError(ValueError):
    """A datagram or payload is truncated, out of range or otherwise malformed.

    The single error type the link raises for hostile or damaged input;
    :meth:`Link3D.datagram_received` catches it, drops the datagram and counts it.
    """


def f32_from_bits(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def f32_to_bits(x: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:  # finite double too large for a single
        return 0x7F800000 if x > 0 else 0xFF800000


class BitReader:
    """Bounds-checked LSB-first reader over ``bytes``."""

    def __init__(self, data: bytes, bit_limit: Optional[int] = None) -> None:
        self._data = bytes(data)
        total = len(self._data) * 8
        self.size = total if bit_limit is None else min(total, bit_limit)
        self.pos = 0
        self._prev = ""

    # -- positioning --------------------------------------------------------

    def left(self) -> int:
        return self.size - self.pos

    def seek(self, pos: int) -> None:
        if pos < 0 or pos > self.size:
            raise DecodeError("seek outside the stream")
        self.pos = pos

    def skip(self, n: int) -> None:
        self.seek(self.pos + n)

    def window(self, n: int) -> "BitReader":
        """A reader over the next ``n`` bits (same data, same previous-string buffer)."""
        if n < 0 or n > self.left():
            raise DecodeError("window runs past the end")
        sub = BitReader.__new__(BitReader)
        sub._data = self._data
        sub.size = self.pos + n
        sub.pos = self.pos
        sub._prev = self._prev
        return sub

    def adopt(self, sub: "BitReader") -> None:
        """Move to the end of ``sub`` and take over its previous-string buffer."""
        self.pos = sub.size
        self._prev = sub._prev

    def reset_strings(self) -> None:
        """Forget the previous-string buffer (done at each packet start)."""
        self._prev = ""

    # -- integers -----------------------------------------------------------

    def flag(self) -> bool:
        p = self.pos
        if p >= self.size:
            raise DecodeError("read past the end")
        self.pos = p + 1
        return bool((self._data[p >> 3] >> (p & 7)) & 1)

    def bits(self, n: int) -> int:
        if n < 0:
            raise ValueError("negative width")
        if n == 0:
            return 0
        p = self.pos
        if p + n > self.size:
            raise DecodeError("read past the end")
        first = p >> 3
        shift = p & 7
        chunk = int.from_bytes(self._data[first:first + ((shift + n + 7) >> 3)], "little")
        self.pos = p + n
        return (chunk >> shift) & ((1 << n) - 1)

    def u8(self) -> int:
        return self.bits(8)

    def u32(self) -> int:
        return self.bits(32)

    def f32(self) -> float:
        return f32_from_bits(self.bits(32))

    def raw_bits(self, n: int) -> bytes:
        """``n`` bits as little-endian bytes, zero padded at the top."""
        return self.bits(n).to_bytes((n + 7) >> 3, "little")

    # -- strings ------------------------------------------------------------

    def string(self) -> str:
        if self.flag():
            n = self.u8()
            nodes = huffman.NODES
            out = bytearray()
            for _ in range(n):
                i = 0
                while i >= 0:
                    i = nodes[i][2 if self.flag() else 1]
                out.append(-(i + 1))
            return out.decode("latin-1")
        n = self.u8()
        if self.pos + 8 * n > self.size:
            raise DecodeError("string runs past the end")
        return bytes(self.u8() for _ in range(n)).decode("latin-1")

    def pstring(self) -> str:
        if self.flag():
            keep = self.u8()
            out = self._prev[:keep] + self.string()
        else:
            out = self.string()
        self._prev = out
        return out


class BitWriter:
    """LSB-first writer; the whole stream is one Python integer."""

    def __init__(self) -> None:
        self._v = 0
        self.pos = 0  # bits written

    def flag(self, b: bool) -> bool:
        if b:
            self._v |= 1 << self.pos
        self.pos += 1
        return bool(b)

    def bits(self, value: int, n: int) -> None:
        if n:
            self._v |= (value & ((1 << n) - 1)) << self.pos
            self.pos += n

    def u8(self, v: int) -> None:
        self.bits(v, 8)

    def u32(self, v: int) -> None:
        self.bits(v, 32)

    def f32(self, x: float) -> None:
        self.bits(f32_to_bits(x), 32)

    def string(self, s: "str | bytes") -> None:
        raw = s if isinstance(s, bytes) else s.encode("latin-1", "replace")
        raw = raw[:255]
        codes = [huffman.CODES[c] for c in raw]
        if sum(n for _, n in codes) < 8 * len(raw):
            self.flag(True)
            self.u8(len(raw))
            for value, n in codes:
                self.bits(value, n)
        else:
            self.flag(False)
            self.u8(len(raw))
            for c in raw:
                self.u8(c)

    def pstring(self, s: "str | bytes") -> None:
        """Always the plain form (prefix flag 0), which a writer may use."""
        self.flag(False)
        self.string(s)

    def append(self, other: "BitWriter") -> None:
        self._v |= other._v << self.pos
        self.pos += other.pos

    def to_bytes(self) -> bytes:
        return self._v.to_bytes((self.pos + 7) >> 3, "little")
