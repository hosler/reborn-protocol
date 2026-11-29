"""Text channel over BigData events.

The server sends flags, weapons and scripts as text messages: a
``BigDataStartEvent`` (s1 weapon, s2 type, s3 option, total length,
compression) then ``BigDataChunkEvent``s of up to 191 bytes with the same
transfer id until the total is reached. Compression 1 is zlib, 2 bzip2.
The client sends one ``events`` message (s1 and s3 empty) whose lines are
joined by newlines: ``w <weapon>``, ``s <name>=<value>``,
``t weapon,<name>,<params>``.

Reassembly is bounded: at most :data:`MAX_BIGDATA_TRANSFERS` transfers of at
most :data:`MAX_BIGDATA_BYTES`, and inflating is capped at
:data:`MAX_BIGDATA_INFLATED`.
"""
from __future__ import annotations

import bz2
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .bitstream import BitWriter
from .events import (BigDataChunkEvent, BigDataStartEvent, MAX_CHUNK_BYTES, encode_bigdata_chunk,
                     encode_bigdata_start)
from .limits import MAX_BIGDATA_BYTES, MAX_BIGDATA_INFLATED, MAX_BIGDATA_TRANSFERS


@dataclass
class TextMessage:
    s1: str
    s2: str
    s3: str
    data: bytes

    @property
    def text(self) -> str:
        return self.data.decode("latin-1")


def inflate_bounded(kind: int, data: bytes) -> Optional[bytes]:
    """Decompress ``data`` (1 zlib, 2 bzip2) to at most the cap; ``None`` on error or overflow."""
    try:
        if kind == 1:
            d = zlib.decompressobj()
            out = d.decompress(data, MAX_BIGDATA_INFLATED)
            return None if d.unconsumed_tail else out
        if kind == 2:
            b = bz2.BZ2Decompressor()
            out = b.decompress(data, MAX_BIGDATA_INFLATED)
            return None if (not b.eof and b.needs_input is False) else out
    except (zlib.error, OSError, ValueError, EOFError):
        return None
    return None


class BigDataReassembler:
    def __init__(self) -> None:
        self._transfers: "OrderedDict[int, Tuple[BigDataStartEvent, bytearray]]" = OrderedDict()
        self.dropped = 0

    def start(self, ev: BigDataStartEvent) -> Optional[TextMessage]:
        if ev.total > MAX_BIGDATA_BYTES or ev.compression > 2:
            self.dropped += 1
            self._transfers.pop(ev.transfer, None)
            return None
        self._transfers[ev.transfer] = (ev, bytearray())
        self._transfers.move_to_end(ev.transfer)
        while len(self._transfers) > MAX_BIGDATA_TRANSFERS:
            self._transfers.popitem(last=False)
            self.dropped += 1
        return self._finish(ev.transfer) if ev.total == 0 else None

    def chunk(self, ev: BigDataChunkEvent) -> Optional[TextMessage]:
        entry = self._transfers.get(ev.transfer)
        if entry is None:
            return None
        start, buf = entry
        buf += ev.data[: max(0, start.total - len(buf))]
        return self._finish(ev.transfer) if len(buf) >= start.total else None

    def _finish(self, transfer: int) -> Optional[TextMessage]:
        start, buf = self._transfers.pop(transfer)
        data = bytes(buf)
        if start.compression:
            inflated = inflate_bounded(start.compression, data)
            if inflated is None:
                self.dropped += 1
                return None
            data = inflated
        return TextMessage(start.s1, start.s2, start.s3, data)


def encode_text_message(transfer: int, s1: str, s2: str, s3: str, data: bytes) -> List[Tuple[str, BitWriter]]:
    """A message as ``(event class name, payload)`` pairs: a start, then chunks of <= 191 bytes."""
    out = [("BigDataStartEvent", encode_bigdata_start(transfer & 0xFFFF, s1, s2, s3, len(data), 0))]
    for at in range(0, len(data), MAX_CHUNK_BYTES):
        out.append(("BigDataChunkEvent", encode_bigdata_chunk(transfer & 0xFFFF, data[at:at + MAX_CHUNK_BYTES])))
    return out


def join_event_lines(lines: Sequence[str]) -> bytes:
    return "\n".join(lines).encode("latin-1", "replace")
