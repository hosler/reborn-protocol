"""Out-of-band packets: the handshake (types 0x1A to 0x26).

The first bit of an out-of-band packet is 0; the type byte is even and
byte aligned; every packet then carries the connect sequence as a u32.

====  ==================  ====  =========================================
0x1A  challenge request   C->S  u32 sequence
0x1C  challenge reject    S->C  u32 sequence
0x1E  challenge response  S->C  u32 sequence, 4 x u32 digest (echoed back)
0x20  connect request     C->S  see :func:`encode_connect_request`
0x22  connect reject      S->C  u32 sequence, string reason
0x24  connect accept      S->C  u32 sequence, class table, u32 protocol
0x26  disconnect          both  u32 sequence, string reason
====  ==================  ====  =========================================

Modified port of the handshake in the third-party 3D engine reproduction
(Apache-2.0, see NOTICE at the repository root; upstream file: third-party/graal-client-repro/common/cpp/graal3dengine/src/link.cpp).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple, Union

from .bitstream import BitReader, BitWriter, DecodeError
from .limits import MAX_CLASS_TABLE

CHALLENGE_REQUEST = 0x1A
CHALLENGE_REJECT = 0x1C
CHALLENGE_RESPONSE = 0x1E
CONNECT_REQUEST = 0x20
CONNECT_REJECT = 0x22
CONNECT_ACCEPT = 0x24
DISCONNECT = 0x26

#: Class table type numbers (protocols 21 and 24).
CLASS_TYPE_OBJECT = 0
CLASS_TYPE_EVENT = 1

#: Net class group and class CRC the connect request carries (static table).
NET_CLASS_GROUP = 0
CLASS_CRC = 0xFFFFFFFF
CONNECTION_CLASS = "GameConnection"

#: The 3D game string the connect request carries (a wire literal).
GAME_STRING = "Graal3D"

SUPPORTED_PROTOCOLS = (21, 24)


@dataclass
class ChallengeRequest:
    sequence: int


@dataclass
class ChallengeReject:
    sequence: int


@dataclass
class ChallengeResponse:
    sequence: int
    digest: Tuple[int, int, int, int]


@dataclass
class ConnectRequest:
    sequence: int
    digest: Tuple[int, int, int, int]
    game: str
    protocol: int
    min_protocol: int
    password: str
    args: Tuple[str, ...]
    net_class_group: int = NET_CLASS_GROUP
    class_crc: int = CLASS_CRC
    connection_class: str = CONNECTION_CLASS


@dataclass
class ConnectReject:
    sequence: int
    reason: str


@dataclass
class ConnectAccept:
    sequence: int
    object_classes: Dict[int, str]
    event_classes: Dict[int, str]
    protocol: int


@dataclass
class Disconnect:
    sequence: int
    reason: str


@dataclass
class UnknownOob:
    type: int
    sequence: int


OobPacket = Union[ChallengeRequest, ChallengeReject, ChallengeResponse, ConnectRequest,
                  ConnectReject, ConnectAccept, Disconnect, UnknownOob]


def is_oob(data: bytes) -> bool:
    """True when the first bit of ``data`` is 0 (out-of-band)."""
    return bool(data) and not (data[0] & 1)


# -- encoders -------------------------------------------------------------------


def _head(kind: int, sequence: int) -> BitWriter:
    w = BitWriter()
    w.u8(kind)
    w.u32(sequence)
    return w


def encode_challenge_request(sequence: int) -> bytes:
    return _head(CHALLENGE_REQUEST, sequence).to_bytes()


def encode_challenge_response(sequence: int, digest: Sequence[int]) -> bytes:
    w = _head(CHALLENGE_RESPONSE, sequence)
    for d in digest:
        w.u32(d)
    return w.to_bytes()


def encode_connect_request(sequence: int, digest: Sequence[int], game: str, protocol: int,
                           password: str, args: Sequence[str]) -> bytes:
    """The connect request of a 5.00r7/5.12 client (and, by the same shape, protocol 21)."""
    w = _head(CONNECT_REQUEST, sequence)
    for d in digest:
        w.u32(d)
    w.string(CONNECTION_CLASS)
    w.u32(NET_CLASS_GROUP)
    w.u32(CLASS_CRC)
    w.string(game)
    w.u32(protocol)  # current
    w.u32(protocol)  # minimum
    w.string(password)  # the account password, in clear, as the real clients send it
    w.u32(len(args))
    for a in args:
        w.string(a)
    return w.to_bytes()


def encode_connect_accept(sequence: int, object_classes: Dict[int, str],
                          event_classes: Dict[int, str], protocol: int) -> bytes:
    w = _head(CONNECT_ACCEPT, sequence)
    for type_no, table in ((CLASS_TYPE_OBJECT, object_classes), (CLASS_TYPE_EVENT, event_classes)):
        for class_id in sorted(table):
            w.flag(True)
            w.bits(type_no, 12)
            w.bits(class_id, 12)
            w.string(table[class_id])
    w.flag(False)
    w.u32(protocol)
    return w.to_bytes()


def encode_connect_reject(sequence: int, reason: str) -> bytes:
    w = _head(CONNECT_REJECT, sequence)
    w.string(reason)
    return w.to_bytes()


def encode_disconnect(sequence: int, reason: str) -> bytes:
    w = _head(DISCONNECT, sequence)
    w.string(reason)
    return w.to_bytes()


# -- decoder --------------------------------------------------------------------


def decode_oob(data: bytes) -> OobPacket:
    """Decode one out-of-band packet. Raises :class:`DecodeError` when truncated."""
    if not is_oob(data):
        raise DecodeError("not an out-of-band packet")
    r = BitReader(data)
    kind = r.u8()
    sequence = r.u32()
    if kind == CHALLENGE_REQUEST:
        return ChallengeRequest(sequence)
    if kind == CHALLENGE_REJECT:
        return ChallengeReject(sequence)
    if kind == CHALLENGE_RESPONSE:
        return ChallengeResponse(sequence, (r.u32(), r.u32(), r.u32(), r.u32()))
    if kind == CONNECT_REQUEST:
        digest = (r.u32(), r.u32(), r.u32(), r.u32())
        connection_class = r.string()
        group = r.u32()
        crc = r.u32()
        game = r.string()
        protocol = r.u32()
        min_protocol = r.u32()
        password = r.string()
        argc = r.u32()
        if argc > 16:
            raise DecodeError("too many connect arguments")
        args = tuple(r.string() for _ in range(argc))
        return ConnectRequest(sequence, digest, game, protocol, min_protocol, password, args,
                              group, crc, connection_class)
    if kind == CONNECT_REJECT:
        return ConnectReject(sequence, r.string())
    if kind == CONNECT_ACCEPT:
        objects: Dict[int, str] = {}
        events: Dict[int, str] = {}
        entries = 0
        while r.flag():
            entries += 1
            if entries > MAX_CLASS_TABLE:
                raise DecodeError("class table too large")
            type_no = r.bits(12)
            class_id = r.bits(12)
            name = r.string()
            if type_no == CLASS_TYPE_OBJECT:
                objects[class_id] = name
            elif type_no == CLASS_TYPE_EVENT:
                events[class_id] = name
        return ConnectAccept(sequence, objects, events, r.u32())
    if kind == DISCONNECT:
        return Disconnect(sequence, r.string())
    return UnknownOob(kind, sequence)
