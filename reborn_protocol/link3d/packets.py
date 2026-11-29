"""Data-packet header and the notify protocol (sequence numbers and acks).

Header of every in-band packet::

    flag 1 | int1 connect bit | int9 seq | int9 highest ack | int2 type |
    int3 ack byte count (0..4) | int(8 * count) ack mask

Type 0 is data, 1 a ping (asks for an immediate ack), 2 an ack; type 3 is
invalid. Each side numbers its data packets 1, 2, 3 ...; pings and acks
reuse the last data number. ``bit 0`` of the ack mask is the "highest ack"
packet itself, bit ``i`` is ``highest - i``.

Modified port of the packet numbering in ``link.cpp`` of the third-party 3D
engine reproduction (Apache-2.0, see NOTICE at the repository root; upstream
file: third-party/graal-client-repro/common/cpp/graal3dengine/src/link.cpp).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

from .bitstream import BitReader, BitWriter, DecodeError

PT_DATA = 0
PT_PING = 1
PT_ACK = 2


@dataclass
class Header:
    connect_bit: int
    seq: int          # 9 bits as on the wire
    ack: int          # 9 bits as on the wire
    ptype: int
    ack_bytes: int
    mask: int


def read_header(r: BitReader) -> Header:
    if not r.flag():
        raise DecodeError("not a data-link packet")
    connect_bit = r.bits(1)
    seq = r.bits(9)
    ack = r.bits(9)
    ptype = r.bits(2)
    nbytes = r.bits(3)
    if ptype > PT_ACK or nbytes > 4:
        raise DecodeError("invalid packet header")
    return Header(connect_bit, seq, ack, ptype, nbytes, r.bits(8 * nbytes))


def write_header(w: BitWriter, connect_bit: int, seq: int, ack: int, ptype: int, mask: int, ack_bytes: int) -> None:
    w.flag(True)
    w.bits(connect_bit, 1)
    w.bits(seq & 0x1FF, 9)
    w.bits(ack & 0x1FF, 9)
    w.bits(ptype, 2)
    w.bits(ack_bytes, 3)
    for i in range(ack_bytes):
        w.bits((mask >> (8 * i)) & 0xFF, 8)


@dataclass
class SentPacket:
    seq: int
    recv_seq_at_send: int
    events: List[Any] = field(default_factory=list)
    #: Own-object sections this packet carried (section bit -> generation of the value written).
    own: Dict[int, int] = field(default_factory=dict)


class PacketState:
    """Sequence numbers, ack mask and the in-flight list of one link."""

    def __init__(self) -> None:
        self.send_seq = 0          # last data sequence sent
        self.highest_acked = 0     # highest of ours the peer acked
        self.last_recv = 0         # last sequence received
        self.recv_mask = 0         # bit i = last_recv - i received
        self.last_ack_acked = 0    # our acks the peer has seen up to
        self.in_flight: Deque[SentPacket] = deque()

    def widen(self, h: Header) -> Optional[Tuple[int, int]]:
        """Widen the 9-bit numbers; ``None`` when the packet must be dropped."""
        seq = h.seq | (self.last_recv & ~0x1FF)
        if seq < self.last_recv:
            seq += 0x200
        if seq > self.last_recv + 31:
            return None
        ack = h.ack | (self.highest_acked & ~0x1FF)
        if ack < self.highest_acked:
            ack += 0x200
        if ack > self.send_seq:  # acks a packet we never sent
            return None
        return seq, ack

    def notify(self, highest_ack: int, mask: int, mask_bits: int) -> Tuple[List[SentPacket], List[SentPacket]]:
        """Process the ack fields; returns ``(delivered, lost)`` packets."""
        delivered: List[SentPacket] = []
        lost: List[SentPacket] = []
        for s in range(self.highest_acked + 1, highest_ack + 1):
            back = highest_ack - s
            ok = back < mask_bits and bool((mask >> back) & 1)
            while self.in_flight and self.in_flight[0].seq < s:
                self.in_flight.popleft()
            if not self.in_flight or self.in_flight[0].seq != s:
                continue
            p = self.in_flight.popleft()
            if ok:
                self.last_ack_acked = max(self.last_ack_acked, p.recv_seq_at_send)
                delivered.append(p)
            else:
                lost.append(p)
        if highest_ack > self.highest_acked:
            self.highest_acked = highest_ack
        return delivered, lost

    def note_received(self, seq: int) -> int:
        """Advance the receive state to ``seq``; returns the advance (0 = duplicate)."""
        advance = seq - self.last_recv
        if advance > 0:
            self.recv_mask = 0 if advance >= 32 else (self.recv_mask << advance) & 0xFFFFFFFF
            self.last_recv = seq
        return advance

    def ack_fields(self) -> Tuple[int, int, int]:
        """``(highest ack, mask, ack byte count)`` for an outgoing header."""
        n = min(4, (self.last_recv - self.last_ack_acked + 7) // 8)
        return self.last_recv, self.recv_mask, n
