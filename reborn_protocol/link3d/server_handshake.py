"""The server side of the handshake (out-of-band packets), stateless.

* challenge: the digest in the 0x1E response is an HMAC over a secret, the peer address and a
  time bucket, so the server stores nothing for an address that has only asked for a challenge;
* connect request: parsed and checked (class, game string, protocol 24, arguments); the digest
  must echo ours (the current time bucket or the one before it);
* accept: the 276-byte packet with our class table; reject: a short reason.

Rate limiting is the endpoint's duty, not this module's: a 5-byte challenge request gets a
21-byte reply (about 4x amplification), and a connect request costs one HMAC. The endpoint
applies a per-address budget to both, after :func:`classify_oob` and before anything else.

Everything the caller knows (secret, address, time bucket) is passed in: no clock, no state.
:func:`prevalidate_oob` is the cheap length/type check an endpoint runs before allocating anything.

The design follows ``g3dmini.py`` of the third-party 3D protocol notes (Apache-2.0, see NOTICE at
the repository root; upstream file: third-party/Graal_analysis/graal3d/examples/g3dmini/g3dmini.py).
"""
from __future__ import annotations

import hashlib
import hmac
import struct
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

from . import oob
from .bitstream import DecodeError
from .limits import MAX_DATAGRAM_BYTES

PROTOCOL = 24
#: Seconds one time bucket lasts; a digest stays valid for its bucket and the next.
BUCKET_SECONDS = 60.0
MAX_ACCOUNT_BYTES = 64

#: Our class tables (server ids; names as the real client's table: LS 2.2). A client keys on names.
OBJECT_CLASSES: Dict[int, str] = {
    0: "Camera", 1: "DynamicGrass", 2: "DynamicGrassReplicator", 3: "DynamicShapeReplicator", 4: "GameObject",
    5: "Sky", 6: "Sun", 7: "TerrainBlock", 8: "WaterBlock", 9: "fxSunLight"}
EVENT_CLASSES: Dict[int, str] = {
    0: "BigDataChunkEvent", 1: "BigDataStartEvent", 2: "ConnectionMessageEvent", 3: "GhostAlwaysObjectEvent",
    4: "NetStringEvent", 5: "RemoteCommandEvent", 6: "RequestReloadEvent", 7: "TerrainChunkEvent",
    8: "TerrainRequestUpdatesEvent"}
OBJECT_IDS = {n: i for i, n in OBJECT_CLASSES.items()}
EVENT_IDS = {n: i for i, n in EVENT_CLASSES.items()}

# Reject reasons (the real client's reader names; LS 2.2).
REJECT_CLASS = "CHR_INVALID"
REJECT_GAME = "CHR_GAME"
REJECT_PROTOCOL_LESS = "CHR_PROTOCOL_LESS"
REJECT_PROTOCOL_GREATER = "CHR_PROTOCOL_GREATER"
REJECT_ARGS = "CR_INVALID_ARGS"

Address = Tuple[str, int]
Digest = Tuple[int, int, int, int]

# Lengths (bytes) an out-of-band packet may have, by type: a challenge request is exactly 5.
_OOB_LENGTHS = {
    oob.CHALLENGE_REQUEST: (5, 5),
    oob.CONNECT_REQUEST: (30, MAX_DATAGRAM_BYTES),
    oob.DISCONNECT: (5 + 2, 5 + 2 + 256),
}


def prevalidate_oob(data: bytes) -> Optional[int]:
    """The type byte of an out-of-band datagram a server may act on, else ``None``.

    Checks only the first bit, the type and the length, allocating nothing: an endpoint calls it
    (and applies its per-address budget) before any parsing. Data-link packets (first bit 1) and
    types a server never receives give ``None``.
    """
    if not data or data[0] & 1:
        return None
    bounds = _OOB_LENGTHS.get(data[0])
    if bounds is None or not bounds[0] <= len(data) <= bounds[1]:
        return None
    return data[0]


#: The name an endpoint uses for the cheap first look at a datagram (same as :func:`prevalidate_oob`).
classify_oob = prevalidate_oob


def time_bucket(now: float) -> int:
    return int(now // BUCKET_SECONDS)


def _address_bytes(address: Address) -> bytes:
    return ("%s:%d" % (address[0], address[1])).encode("ascii", "replace")


def challenge_digest(secret: bytes, address: Address, bucket: int) -> Digest:
    """HMAC-SHA256 over the address and the time bucket, the first 16 bytes as four little-endian u32."""
    mac = hmac.new(secret, _address_bytes(address) + b"|" + str(bucket).encode(), hashlib.sha256).digest()
    return struct.unpack("<4I", mac[:16])  # type: ignore[return-value]


def digest_is_valid(digest: Sequence[int], secret: bytes, address: Address, bucket: int) -> bool:
    """True for the digest of ``bucket`` or of the bucket before it (constant-time compare)."""
    given = tuple(digest)
    ok = False
    for b in (bucket, bucket - 1):
        ok |= hmac.compare_digest(struct.pack("<4I", *given), struct.pack("<4I", *challenge_digest(secret, address, b)))
    return ok


def challenge_response(data: bytes, secret: bytes, address: Address, bucket: int) -> Optional[bytes]:
    """The 21-byte response to a well-formed challenge request, else ``None``."""
    if prevalidate_oob(data) != oob.CHALLENGE_REQUEST:
        return None
    sequence = struct.unpack_from("<I", data, 1)[0]
    return oob.encode_challenge_response(sequence, challenge_digest(secret, address, bucket))


def reject_reason(req: oob.ConnectRequest) -> Optional[str]:
    """The reason to refuse a parsed connect request, or ``None`` to accept it."""
    if req.connection_class != oob.CONNECTION_CLASS:
        return REJECT_CLASS
    if req.game != oob.GAME_STRING:
        return REJECT_GAME
    if req.protocol < PROTOCOL:
        return REJECT_PROTOCOL_LESS
    if req.protocol > PROTOCOL or req.min_protocol > PROTOCOL:
        return REJECT_PROTOCOL_GREATER
    if not req.args or not req.args[0] or len(req.args[0].encode("latin-1", "replace")) > MAX_ACCOUNT_BYTES \
            or any(ord(c) < 32 for c in req.args[0]):
        return REJECT_ARGS
    return None


def accept_packet(sequence: int) -> bytes:
    """The connect accept with our class tables and protocol 24 (276 bytes)."""
    return oob.encode_connect_accept(sequence, OBJECT_CLASSES, EVENT_CLASSES, PROTOCOL)


def reject_packet(sequence: int, reason: str) -> bytes:
    return oob.encode_connect_reject(sequence, reason[:32])


@dataclass
class ConnectDecision:
    """What to do with a connect request: ``reply`` goes back to the sender when not ``None``;
    ``request`` is set when the request was valid and may be accepted (the caller decides pairing)."""

    reply: Optional[bytes] = None
    request: Optional[oob.ConnectRequest] = None


def parse_connect_request(data: bytes, secret: bytes, address: Address, bucket: int) -> Union[ConnectDecision, None]:
    """Parse and check one connect request.

    Returns ``None`` (stay silent) for a packet that is malformed or whose digest is not ours: an
    address that did not take a challenge gets no reply. A rejectable request gets the reject
    packet as ``reply``; an acceptable one comes back as ``request`` for the caller to pair and to
    answer with :func:`accept_packet` (the accept is also what a repeated request gets).
    """
    if prevalidate_oob(data) != oob.CONNECT_REQUEST:
        return None
    # The digest is four little-endian u32 at the fixed bytes 5..21 (after type and sequence):
    # check it before decoding any string, so a forged request costs one HMAC and no parsing.
    if not digest_is_valid(struct.unpack_from("<4I", data, 5), secret, address, bucket):
        return None
    try:
        req = oob.decode_oob(data)
    except DecodeError:
        return None
    if not isinstance(req, oob.ConnectRequest):
        return None
    reason = reject_reason(req)
    if reason is not None:
        return ConnectDecision(reply=reject_packet(req.sequence, reason))
    return ConnectDecision(request=req)
