"""Text channel over BigData events.

The server sends flags, weapons and scripts as text messages: a
``BigDataStartEvent`` (s1 weapon, s2 type, s3 option, total length,
compression) then ``BigDataChunkEvent``s of up to 191 bytes with the same
transfer id until the total is reached. Compression 1 is zlib, 2 bzip2.
The client sends one ``events`` message (s1 and s3 empty) whose lines are
joined by newlines: ``w <weapon>``, ``s <name>=<value>``,
``t weapon,<name>,<params>``.

Reassembly is bounded: at most :data:`MAX_BIGDATA_TRANSFERS` transfers of at
most :data:`MAX_BIGDATA_BYTES`, and inflating is streaming and capped at
:data:`MAX_BIGDATA_INFLATED` (on the server role at the client-text cap, with
an :class:`InflateBudget`).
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


def inflate_bounded(kind: int, data: bytes, cap: int = MAX_BIGDATA_INFLATED) -> Optional[bytes]:
    """Decompress ``data`` (1 zlib, 2 bzip2) to at most ``cap`` bytes.

    ``None`` on error, overflow or a truncated stream.

    Streaming: the decompressor is asked for ``cap + 1`` bytes and stops there, so a bomb costs
    ``cap`` bytes of work, not its full size.
    """
    try:
        if kind == 1:
            d = zlib.decompressobj()
            out = d.decompress(data, cap + 1)
            return None if len(out) > cap or not d.eof else out
        if kind == 2:
            b = bz2.BZ2Decompressor()
            out = b.decompress(data, cap + 1)
            return None if len(out) > cap or not b.eof else out
    except (zlib.error, OSError, ValueError, EOFError):
        return None
    return None


class InflateBudget:
    """Per-link allowance of inflated bytes: a refilling bucket, and one inflate per datagram.

    ``begin_datagram(now)`` refills and re-arms; ``grant()`` returns the cap for the one inflate
    this datagram may run (0 refuses it); ``spend(n)`` charges what it produced.
    """

    def __init__(self, rate: float, burst: int) -> None:
        self.rate = float(rate)
        self.burst = int(burst)
        self.tokens = float(burst)
        self._at: Optional[float] = None
        self._used = False
        self.refused = 0

    def begin_datagram(self, now: float) -> None:
        if self._at is not None and now > self._at:
            self.tokens = min(float(self.burst), self.tokens + (now - self._at) * self.rate)
        self._at = now if self._at is None else max(self._at, now)
        self._used = False

    def grant(self) -> int:
        if self._used or self.tokens < 1:
            self.refused += 1
            return 0
        self._used = True
        return int(self.tokens)

    def spend(self, n: int) -> None:
        self.tokens = max(0.0, self.tokens - n)


class BigDataReassembler:
    """Reassembles BigData transfers.

    ``accept_compression`` is the set of modes a Start event may name (anything else is refused at
    the Start); ``max_inflated`` caps one message's inflated size; ``budget`` (server role) limits
    the inflating a peer can make us do.
    """

    def __init__(self, accept_compression: Sequence[int] = (0, 1, 2), max_inflated: int = MAX_BIGDATA_INFLATED,
                 budget: Optional[InflateBudget] = None) -> None:
        self._transfers: "OrderedDict[int, Tuple[BigDataStartEvent, bytearray]]" = OrderedDict()
        self._accept = tuple(accept_compression)
        self._max_inflated = max_inflated
        self.budget = budget
        self.dropped = 0
        self.refused_mode = 0
        self.overflow = 0
        self.budget_dropped = 0

    def start(self, ev: BigDataStartEvent) -> Optional[TextMessage]:
        if ev.total > MAX_BIGDATA_BYTES or ev.compression not in self._accept:
            self.dropped += 1
            if ev.compression not in self._accept:
                self.refused_mode += 1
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
            cap = self._max_inflated
            if self.budget is not None:
                allowed = self.budget.grant()
                if allowed <= 0:
                    self.dropped += 1
                    self.budget_dropped += 1
                    return None
                cap = min(cap, allowed)
            inflated = inflate_bounded(start.compression, data, cap)
            if self.budget is not None:
                self.budget.spend(cap if inflated is None else len(inflated))
            if inflated is None:
                self.dropped += 1
                if cap < self._max_inflated:   # stopped by what the budget had left, not by the size cap
                    self.budget_dropped += 1
                else:
                    self.overflow += 1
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
