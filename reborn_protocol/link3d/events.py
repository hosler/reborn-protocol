"""Event payload codecs and the guaranteed-event queues.

Events follow the game section in a data packet::

    unguaranteed: { flag 1, int12 class id, int14 bit length, payload } ... flag 0
    guaranteed:   { flag 1, flag in_order (else int7 seq), int12 class id,
                    int14 bit length, payload } ... flag 0

The bit length lets a reader skip any event, so a class the connect accept
named but this package does not know costs nothing.

Guaranteed events are numbered 0, 1, 2 ... per direction. ``in_order`` means
"previous in this packet + 1" and the first guaranteed event of a packet
always carries its int7. The receiver widens the 7 bits against the next
number it expects and delivers strictly in order, holding early ones.

Payloads (strings are ``pstring``):

=========================  ==================================================
NetStringEvent             int5 tag id, pstring text
RemoteCommandEvent         int5 argc; per arg int2 code: 0 empty, 1 pstring,
                           2 tag (int5 id), 3 integer (flag negative, then
                           flag -> int7, else flag -> int15, else int31)
BigDataStartEvent          int16 transfer, pstring s1, s2, s3, int24 total,
                           int3 compression (0 none, 1 zlib, 2 bzip2)
BigDataChunkEvent          int16 transfer, int8 length (<= 191), bytes
TerrainChunkEvent          int4 x, int4 y, u32 stamp, int10 n, n bytes zlib
TerrainRequestUpdatesEvent 256 x u32 stamp (index y * 16 + x, 0 = none)
GhostAlwaysObjectEvent     int12 ghost index, flag, int12 class id,
                           int14 bit length, update
ConnectionMessageEvent     u32 sequence, int3 message, int11 ghost count (46 bits;
                           message values: the ``MSG_*`` constants below)
=========================  ==================================================

Modified port of the event handling in ``link.cpp`` of the third-party 3D
engine reproduction (Apache-2.0, see NOTICE at the repository root; upstream file: third-party/graal-client-repro/common/cpp/graal3dengine/src/link.cpp).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

from .bitstream import BitReader, BitWriter, DecodeError
from .limits import (EVENT_WINDOW, MAX_COMMAND_ARGS, MAX_EVENT_BITS, MAX_HELD_EVENTS, MAX_OUT_EVENTS)
from .objects import DECODERS

# Event class names the connect accept lists.
NET_STRING = "NetStringEvent"
REMOTE_COMMAND = "RemoteCommandEvent"
BIGDATA_START = "BigDataStartEvent"
BIGDATA_CHUNK = "BigDataChunkEvent"
TERRAIN_CHUNK = "TerrainChunkEvent"
TERRAIN_REQUEST = "TerrainRequestUpdatesEvent"
GHOST_ALWAYS = "GhostAlwaysObjectEvent"
CONNECTION_MESSAGE = "ConnectionMessageEvent"

MAX_CHUNK_BYTES = 191

ArgValue = Union[str, int, None]

# -- decoded (wire) events ---------------------------------------------------------


@dataclass
class NetStringEvent:
    tag_id: int
    text: str


@dataclass
class RemoteCommandEvent:
    #: (code, value): 0 empty (None), 1 string, 2 tag id (int), 3 integer.
    args: List[Tuple[int, ArgValue]]


@dataclass
class BigDataStartEvent:
    transfer: int
    s1: str
    s2: str
    s3: str
    total: int
    compression: int


@dataclass
class BigDataChunkEvent:
    transfer: int
    data: bytes


@dataclass
class TerrainChunkEvent:
    x: int
    y: int
    stamp: int
    data: bytes


@dataclass
class TerrainRequestEvent:
    stamps: Tuple[int, ...]


@dataclass
class GhostAlwaysEvent:
    index: int
    has_object: bool
    class_id: int = 0
    bit_length: int = 0
    #: Raw payload bits, kept only for a class this package does not decode.
    payload: bytes = b""
    #: Class name from the connect accept's table ("" when unnamed or not given to the reader).
    class_name: str = ""
    #: Decoded state for a class this package decodes (decoded in the packet's own reader, so the
    #: in-packet previous-string buffer flows through it as in the reference).
    state: Any = None
    #: The payload failed to decode (the event itself was framed correctly).
    malformed: bool = False


class EventFramingError(DecodeError):
    """The event sections of a data packet could not be framed (the peer should resend the packet)."""


#: ``ConnectionMessageEvent`` message values, the stock ghosting handshake as the 4.04r2 client
#: numbers it (third-party/seihai crates/seihai-ato/src/torque/net/tge.rs, ``message``; the stock
#: reference numbering of the notes agrees for 0 to 4). The server sends STARTING (with the
#: always-ghost count) before its always-ghosts and DONE after them; the client answers DONE with
#: READY_FOR_NORMAL_GHOSTS carrying the same sequence.
MSG_GHOST_ALWAYS_DONE = 0
MSG_READY_FOR_NORMAL_GHOSTS = 1
MSG_END_GHOSTING = 2
MSG_GHOST_ALWAYS_STARTING = 3
MSG_SEND_NEXT_DOWNLOAD_REQUEST = 4
#: Datablock pair (4.04r2 numbering; a later engine renumbers it): not used by the 5.12 client.
MSG_DATA_BLOCKS_DONE = 5
MSG_DATA_BLOCKS_DOWNLOAD_DONE = 6


@dataclass
class ConnectionMessageEvent:
    """``u32 sequence, int3 message, int11 ghost count``; the wire fields keep their old names ``raw``,
    ``kind`` and ``value``, and ``sequence``, ``message`` and ``ghost_count`` read the same fields."""

    raw: int
    kind: int
    value: int

    @property
    def sequence(self) -> int:
        return self.raw

    @property
    def message(self) -> int:
        return self.kind

    @property
    def ghost_count(self) -> int:
        return self.value


@dataclass
class UnknownEvent:
    """A class this package does not decode (or one whose payload was malformed)."""

    class_id: int
    class_name: str
    bit_length: int
    malformed: bool = False
    #: The payload bits (``bit_length`` of them, little-endian bytes), for the owner to inspect.
    payload: bytes = b""


WireEvent = Union[NetStringEvent, RemoteCommandEvent, BigDataStartEvent, BigDataChunkEvent,
                  TerrainChunkEvent, TerrainRequestEvent, GhostAlwaysEvent, ConnectionMessageEvent, UnknownEvent]


def read_event_payload(r: BitReader, class_id: int, class_name: str, length: int,
                       object_classes: Optional[Dict[int, str]] = None) -> WireEvent:
    """Decode the payload of an event whose bit length is ``length``.

    ``r`` is confined to the payload; leaving unread bits is fine. Raises
    :class:`DecodeError` on a truncated or malformed payload. ``object_classes``
    (the connect accept's table) lets a GhostAlways payload of a known class be
    decoded here, on ``r`` itself, as the reference does; without it the raw
    bits are kept.
    """
    if class_name == NET_STRING:
        return NetStringEvent(r.bits(5), r.pstring())
    if class_name == REMOTE_COMMAND:
        argc = r.bits(5)
        args: List[Tuple[int, ArgValue]] = []
        for _ in range(argc):
            code = r.bits(2)
            if code == 0:
                args.append((0, None))
            elif code == 1:
                args.append((1, r.pstring()))
            elif code == 2:
                args.append((2, r.bits(5)))
            else:
                negative = r.flag()
                if r.flag():
                    n = r.bits(7)
                elif r.flag():
                    n = r.bits(15)
                else:
                    n = r.bits(31)
                args.append((3, -n if negative else n))
        return RemoteCommandEvent(args)
    if class_name == BIGDATA_START:
        return BigDataStartEvent(r.bits(16), r.pstring(), r.pstring(), r.pstring(), r.bits(24), r.bits(3))
    if class_name == BIGDATA_CHUNK:
        transfer = r.bits(16)
        n = r.bits(8)
        if n > MAX_CHUNK_BYTES:
            raise DecodeError("big-data chunk too long")
        return BigDataChunkEvent(transfer, bytes(r.u8() for _ in range(n)))
    if class_name == TERRAIN_CHUNK:
        x = r.bits(4)
        y = r.bits(4)
        stamp = r.u32()  # the sender's stamp: the receiver ignores it
        n = r.bits(10)
        return TerrainChunkEvent(x, y, stamp, bytes(r.u8() for _ in range(n)))
    if class_name == TERRAIN_REQUEST:
        return TerrainRequestEvent(tuple(r.u32() for _ in range(256)))
    if class_name == GHOST_ALWAYS:
        index = r.bits(12)
        if not r.flag():
            return GhostAlwaysEvent(index, False)
        cid = r.bits(12)
        n = r.bits(14)
        if n > r.left():
            raise DecodeError("ghost payload runs past the event")
        name = (object_classes or {}).get(cid, "")
        decoder = DECODERS.get(name)
        if decoder is None:
            return GhostAlwaysEvent(index, True, cid, n, r.raw_bits(n), name)
        factory, reader = decoder
        inner = r.window(n)
        state = factory()
        try:
            reader(inner, state)
        except DecodeError:
            r.adopt(inner)
            return GhostAlwaysEvent(index, True, cid, n, b"", name, None, True)
        r.adopt(inner)
        return GhostAlwaysEvent(index, True, cid, n, b"", name, state)
    if class_name == CONNECTION_MESSAGE:
        return ConnectionMessageEvent(r.u32(), r.bits(3), r.bits(11))
    return UnknownEvent(class_id, class_name, length, payload=r.raw_bits(min(length, r.left())))


# -- encoders (payload bits; the packet writer adds class id and length) -----------


def encode_net_string(tag_id: int, text: str) -> BitWriter:
    w = BitWriter()
    w.bits(tag_id, 5)
    w.pstring(text)
    return w


def encode_remote_command(args: Sequence[ArgValue]) -> BitWriter:
    """A RemoteCommandEvent with plain-string names (code 1), as the real client sends.

    ``args[0]`` is the command name. Integers use code 3; ``None`` is code 0.
    """
    if not 1 <= len(args) <= MAX_COMMAND_ARGS:
        raise ValueError("a command has 1 to %d arguments" % MAX_COMMAND_ARGS)
    w = BitWriter()
    w.bits(len(args), 5)
    for a in args:
        if a is None:
            w.bits(0, 2)
        elif isinstance(a, int) and not isinstance(a, bool):
            if abs(a) >= 1 << 31:
                raise ValueError("integer argument out of range")
            w.bits(3, 2)
            w.flag(a < 0)
            m = abs(a)
            if w.flag(m < 128):
                w.bits(m, 7)
            elif w.flag(m < 32768):
                w.bits(m, 15)
            else:
                w.bits(m, 31)
        else:
            w.bits(1, 2)
            w.pstring(str(a))
    return w


def encode_bigdata_start(transfer: int, s1: str, s2: str, s3: str, total: int, compression: int = 0) -> BitWriter:
    if not 0 <= total < 1 << 24:
        raise ValueError("transfer too large")
    w = BitWriter()
    w.bits(transfer, 16)
    w.pstring(s1)
    w.pstring(s2)
    w.pstring(s3)
    w.bits(total, 24)
    w.bits(compression, 3)
    return w


def encode_bigdata_chunk(transfer: int, data: bytes) -> BitWriter:
    if len(data) > MAX_CHUNK_BYTES:
        raise ValueError("chunk too long")
    w = BitWriter()
    w.bits(transfer, 16)
    w.bits(len(data), 8)
    for b in data:
        w.u8(b)
    return w


def encode_terrain_chunk_event(x: int, y: int, stamp: int, data: bytes) -> BitWriter:
    if len(data) > 1023:
        raise ValueError("terrain chunk too large")
    w = BitWriter()
    w.bits(x, 4)
    w.bits(y, 4)
    w.u32(stamp)
    w.bits(len(data), 10)
    for b in data:
        w.u8(b)
    return w


def encode_terrain_request(stamps: Optional[Sequence[int]] = None) -> BitWriter:
    """256 stamps (index ``y * 16 + x``); all zero asks for every chunk."""
    stamps = [0] * 256 if stamps is None else list(stamps)
    if len(stamps) != 256:
        raise ValueError("256 stamps required")
    w = BitWriter()
    for s in stamps:
        w.u32(s)
    return w


def encode_connection_message(sequence: int, message: int, ghost_count: int = 0) -> BitWriter:
    """A ``ConnectionMessageEvent`` payload: u32 sequence, int3 message (``MSG_*``), int11 ghost count."""
    if not 0 <= message < 8 or not 0 <= ghost_count < 2048:
        raise ValueError("message is 3 bits and ghost count 11 bits")
    w = BitWriter()
    w.u32(sequence & 0xFFFFFFFF)
    w.bits(message, 3)
    w.bits(ghost_count, 11)
    return w


def encode_ghost_always(index: int, class_id: int, payload: BitWriter) -> BitWriter:
    w = BitWriter()
    w.bits(index, 12)
    w.flag(True)
    w.bits(class_id, 12)
    w.bits(payload.pos, 14)
    w.append(payload)
    return w


# -- guaranteed events, receive side ------------------------------------------------


class GuaranteedReceiver:
    """Widens 7-bit event numbers, holds early events, releases them in order."""

    def __init__(self) -> None:
        self.next_seq = 0
        self._held: Dict[int, Any] = {}

    def widen(self, s7: int) -> int:
        full = (self.next_seq & ~0x7F) | s7
        if full < self.next_seq:
            full += 0x80
        # Delivered events are never resent (loss notifications are truthful), so a number is
        # always at or ahead of the next expected one; beyond the sender's window it is an error.
        if full - self.next_seq >= EVENT_WINDOW:
            raise DecodeError("guaranteed event outside the window")
        return full

    def hold(self, seq: int, item: Any) -> None:
        # seq is within [next_seq, next_seq + 127] by construction; a stale
        # or duplicate event (seq < next_seq cannot happen) is ignored.
        if seq >= self.next_seq and len(self._held) < MAX_HELD_EVENTS:
            self._held.setdefault(seq, item)

    def pop_ready(self) -> List[Any]:
        out: List[Any] = []
        while self.next_seq in self._held:
            out.append(self._held.pop(self.next_seq))
            self.next_seq += 1
        return out


def read_event_list_header(r: BitReader, guaranteed: bool, prev: int, receiver: GuaranteedReceiver) -> Tuple[int, int, int]:
    """Read the header of one listed event; returns ``(seq, class_id, bit_length)``.

    ``seq`` is -1 for unguaranteed events. ``prev`` is the previous guaranteed
    seq in this packet (-2 for none). The payload follows at ``r.pos``.
    """
    seq = -1
    if guaranteed:
        if r.flag():
            if prev < -1:
                raise DecodeError("in-order event with no predecessor")
            seq = prev + 1
        else:
            seq = receiver.widen(r.bits(7))
    class_id = r.bits(12)
    length = r.bits(14)
    if length > r.left():
        raise DecodeError("event runs past the datagram")
    return seq, class_id, length


# -- guaranteed events, send side ---------------------------------------------------


@dataclass
class OutEvent:
    seq: int
    class_name: str
    payload: BitWriter


class EventSender:
    """Numbers outgoing guaranteed events, packs them and resends lost ones."""

    def __init__(self) -> None:
        self.next_seq = 0
        self.pending: Deque[OutEvent] = deque()

    def queue(self, class_name: str, payload: BitWriter) -> Optional[OutEvent]:
        if payload.pos > MAX_EVENT_BITS:
            raise ValueError("event payload over the 14-bit length")
        if len(self.pending) >= MAX_OUT_EVENTS:
            return None
        ev = OutEvent(self.next_seq, class_name, payload)
        self.next_seq += 1
        self.pending.append(ev)
        return ev

    def requeue_lost(self, events: Sequence[OutEvent]) -> None:
        """Put the events of a lost packet back in front, in order."""
        for ev in reversed(events):
            self.pending.appendleft(ev)

    def pack(self, w: BitWriter, class_ids: Dict[str, int], oldest_in_flight: Optional[int],
             budget_bits: int) -> List[OutEvent]:
        """Write as many pending events as fit into ``w``; returns those sent.

        An event is held back while it lies 126 or more past the oldest
        unacknowledged one (the window), or when ``budget_bits`` would be
        exceeded (the first event of a packet always goes).
        """
        sent: List[OutEvent] = []
        prev = -2
        while self.pending:
            ev = self.pending[0]
            oldest = ev.seq if oldest_in_flight is None else min(oldest_in_flight, ev.seq)
            if ev.seq - oldest >= EVENT_WINDOW:
                break
            if sent and w.pos + 40 + ev.payload.pos > budget_bits:
                break
            class_id = class_ids.get(ev.class_name)
            if class_id is None:  # cannot happen: queue checks, but stay safe
                self.pending.popleft()
                continue
            w.flag(True)
            if not w.flag(ev.seq == prev + 1):
                w.bits(ev.seq & 0x7F, 7)
            w.bits(class_id, 12)
            w.bits(ev.payload.pos, 14)
            w.append(ev.payload)
            prev = ev.seq
            sent.append(ev)
            self.pending.popleft()
        return sent
