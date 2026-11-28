"""GEN_5 cipher partial-iteration flag (CEncryption::allowPartialIteration).

Reference: gs2lib 9bc1a0fc (the commit GServer-v2 server/CMakeLists.txt:270
pins).
- Group count: src/CEncryption.cpp:76-78 (decrypt) and :138-140 (encrypt):
  ``allowPartialIteration ? (3 + L) / 4 : L / 4``, capped by iterationLimit.
- State advance sits inside the group loop (:81-95), so a skipped partial
  tail does not advance the state.
- reset() (:36-41) does not touch the flag.
- Uncompressed frames always round up, forced in the callers:
  GServer-v2 server/include/network/IPacketHandler.h:292 (receive) and
  gs2lib src/CFileQueue.cpp:292-294 (send).
- Only the receive cipher is switched, for GEN_5 clients 4.0211..5.12:
  GServer-v2 server/src/player/PlayerClient.cpp:348-350.

Vectors use key 7. Keystream words, derived by hand from the C++ LCG
(state' = state * 0x8088405 + key, u32, from 0x4A80B38):
  g1 0xD6D1181F, g2 0xBB7D74A2, g3 0x0EA6CF31, g4 0x4D9F4FFC.
"""
from __future__ import annotations

import struct
import zlib

import pytest
from hypothesis import given, settings, strategies as st

from reborn_protocol.codec import Gen5Codec, ServerCodec
from reborn_protocol.encryption import CompressionType, RebornEncryption

KEY = 7
START = 0x04A80B38
G1, G2, G3, G4 = 0xD6D1181F, 0xBB7D74A2, 0x0EA6CF31, 0x4D9F4FFC
TYPES = (CompressionType.UNCOMPRESSED, CompressionType.ZLIB, CompressionType.BZ2)


def _cipher(flag: bool, ctype: int = CompressionType.ZLIB) -> RebornEncryption:
    c = RebornEncryption(KEY)
    c.allow_partial_iteration = flag
    c.limit_from_type(ctype)
    return c


def _legacy_encrypt(state: list, data: bytes) -> bytes:
    """Frozen copy of the pre-flag RebornEncryption.encrypt byte loop.

    ``state`` is [key, iterator, limit]; it is mutated like the old method.
    """
    key, iterator, limit = state
    result = bytearray(data)
    if limit < 0:
        n = len(data)
    elif limit == 0:
        return bytes(result)
    else:
        n = min(len(data), limit * 4)
    ib = b""
    for i in range(n):
        if i % 4 == 0:
            iterator = (iterator * 0x8088405 + key) & 0xFFFFFFFF
            if limit > 0:
                limit -= 1
            ib = struct.pack('<I', iterator)
        result[i] ^= ib[i % 4]
    state[1], state[2] = iterator, limit
    return bytes(result)


# --- fixed vectors ---------------------------------------------------------

@pytest.mark.parametrize("plain, flag, cipher_hex, end_state", [
    (b"ABC", True, "5e5a92", G1),                                      # V1
    (b"ABC", False, "414243", START),                                  # V2
    (b"ABCDE", True, "5e5a9292e7", G2),                                # V3
    (b"ABCDE", False, "5e5a929245", G1),                               # V4
    (bytes(range(0x30, 0x3F)), True,
     "2f29e3e596414b8c09f69c35c072a1", G4),                            # V5
    (bytes(range(0x30, 0x3F)), False,
     "2f29e3e596414b8c09f69c353c3d3e", G3),                            # V6
    (b"A" * 17, True, "5e599097e3353cfa708ee74fbd0ede0c41", G4),       # V7
    (b"A" * 17, False, "5e599097e3353cfa708ee74fbd0ede0c41", G4),      # V7
])
def test_fixed_vectors_compressed_frame(plain, flag, cipher_hex, end_state):
    """CEncryption.cpp:76-95 with iterationLimit 4 (ZLIB, :171-175)."""
    c = _cipher(flag)
    assert c.encrypt(plain).hex() == cipher_hex
    assert c.iterator == end_state
    d = _cipher(flag)
    assert d.decrypt(bytes.fromhex(cipher_hex)) == plain


def test_skipped_tail_does_not_advance_state_v8():
    """The advance is inside the group loop (CEncryption.cpp:81-86): after a
    skipped tail the next frame uses g2, after a processed tail g3."""
    c = _cipher(False)
    c.encrypt(b"ABCDE")
    c.allow_partial_iteration = True
    c.limit_from_type(CompressionType.ZLIB)
    assert c.encrypt(b"WXYZ").hex() == "f52c24e1"

    c = _cipher(True)
    c.encrypt(b"ABCDE")
    c.limit_from_type(CompressionType.ZLIB)
    assert c.encrypt(b"WXYZ").hex() == "6697ff54"


@pytest.mark.parametrize("length", [1, 2, 3])
def test_short_body_flag_false_is_untouched(length):
    c = _cipher(False)
    body = bytes(range(1, length + 1))
    assert c.encrypt(body) == body
    assert c.iterator == START


@settings(max_examples=80, deadline=None)
@given(prefix=st.integers(0, 3), tail=st.integers(1, 3), ctype=st.sampled_from(
    (CompressionType.ZLIB, CompressionType.BZ2)), key=st.integers(0, 127))
def test_state_after_skipped_group_equals_state_before(prefix, tail, ctype, key):
    """A full-group prefix advances the state; the 1-3 byte tail adds nothing."""
    c = RebornEncryption(key)
    c.allow_partial_iteration = False
    c.limit_from_type(ctype)
    c.encrypt(b"\x00" * (prefix * 4))
    before = c.iterator

    d = RebornEncryption(key)
    d.allow_partial_iteration = False
    d.limit_from_type(ctype)
    out = d.encrypt(b"\x00" * (prefix * 4 + tail))
    assert d.iterator == before
    assert out[prefix * 4:] == b"\x00" * tail


def test_reset_keeps_flag():
    """CEncryption::reset (CEncryption.cpp:36-41) leaves the flag alone."""
    c = RebornEncryption(KEY)
    c.allow_partial_iteration = False
    c.reset(9)
    assert c.allow_partial_iteration is False


# --- default stays byte-identical -------------------------------------------

@settings(max_examples=200, deadline=None)
@given(frames=st.lists(st.tuples(st.sampled_from(TYPES + (None,)),
                                 st.binary(min_size=0, max_size=80)),
                       min_size=1, max_size=6),
       key=st.integers(0, 255))
def test_flag_true_matches_legacy_cipher(frames, key):
    """Default (True) output and state equal the pre-flag implementation for
    every length and compression type (None = no limit set, limit -1)."""
    c = RebornEncryption(key)
    state = [key, RebornEncryption.INITIAL_ITERATOR, -1]
    for ctype, body in frames:
        if ctype is not None:
            c.limit_from_type(ctype)
            state[2] = c.limit
        assert c.encrypt(body) == _legacy_encrypt(state, body)
        assert (c.iterator, c.limit) == (state[1], state[2])


# --- round trips ------------------------------------------------------------

@pytest.mark.parametrize("ctype", (CompressionType.ZLIB, CompressionType.BZ2))
def test_round_trip_flag_false_compressed_lengths_1_to_40(ctype):
    """Sender and receiver both False; persistent state over 40 frames."""
    tx, rx = RebornEncryption(KEY), RebornEncryption(KEY)
    tx.allow_partial_iteration = rx.allow_partial_iteration = False
    for length in range(1, 41):
        body = bytes((length * 7 + i) & 0xFF for i in range(length))
        tx.limit_from_type(ctype)
        wire = tx.encrypt(body)
        if length % 4 and length < 16:
            assert wire[-(length % 4):] == body[-(length % 4):]
        rx.limit_from_type(ctype)
        assert rx.decrypt(wire) == body
        assert tx.iterator == rx.iterator


def _client_to_server(client_flag: bool, server_flag: bool, payloads):
    client = Gen5Codec(KEY)
    client.out_codec.allow_partial_iteration = client_flag
    server = ServerCodec(KEY)
    server.in_codec.allow_partial_iteration = server_flag
    assert server.decode_packet(zlib.compress(b"login")) == b"login"
    out = []
    for p in payloads:
        framed = client.send_packet(p)
        out.append((framed[2], server.decode_packet(framed[2:])))
    return out


PAYLOADS = [b"A" * 60, b"short\n", b"AB" * 30, b"x" * 20, b"A" * 61]


def test_codec_round_trip_one_direction_flag():
    """Client out_codec False -> server in_codec False: zlib bodies of 12-13
    bytes (partial tails) and uncompressed frames interleave cleanly."""
    results = _client_to_server(False, False, PAYLOADS)
    assert [t for t, _ in results] == [CompressionType.ZLIB,
                                       CompressionType.UNCOMPRESSED,
                                       CompressionType.ZLIB,
                                       CompressionType.UNCOMPRESSED,
                                       CompressionType.ZLIB]
    assert [r for _, r in results] == PAYLOADS


def test_codec_flag_mismatch_desyncs():
    """The flag is load-bearing: a True receiver cannot read a False sender."""
    results = _client_to_server(False, True, PAYLOADS)
    assert [r for _, r in results] != PAYLOADS


def test_codec_uncompressed_always_rounds_up():
    """IPacketHandler.h:292 / CFileQueue.cpp:292-294: a False cipher still
    ciphers the tail of an UNCOMPRESSED frame, then gets its flag back."""
    a, b = Gen5Codec(KEY), Gen5Codec(KEY)
    b.out_codec.allow_partial_iteration = False
    assert a.send_packet(b"hello\n") == b.send_packet(b"hello\n")
    assert b.out_codec.allow_partial_iteration is False
    assert a.out_codec.iterator == b.out_codec.iterator == G2
