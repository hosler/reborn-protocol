"""One real 2.22 ENCRYPT_GEN_5 session (key 58) replayed through our cipher.

Fixture: tests/fixtures/real_client_222_session.json (provenance, licence and
the dropped-frame note are in its `_provenance` field). Client frames decode
from a fresh key-58 stream; server frames 2-8 of the capture decode from the
recorded server-direction iterator (frame 1 is not kept).
"""
import json
import pathlib

from reborn_protocol.encryption import RebornEncryption, decompress_data

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "real_client_222_session.json"


def _bzip2_crc(data: bytes) -> int:
    """bzip2's block CRC (MSB-first, poly 0x04C11DB7), as the capture records."""
    table = []
    for i in range(256):
        c = i << 24
        for _ in range(8):
            c = ((c << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if c & 0x80000000 else (c << 1) & 0xFFFFFFFF
        table.append(c)
    crc = 0xFFFFFFFF
    for b in data:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ table[(crc >> 24) ^ b]
    return crc ^ 0xFFFFFFFF


def _decode(cipher, wire_hex):
    raw = bytes.fromhex(wire_hex)
    cipher.limit_from_type(raw[0])
    return decompress_data(cipher.decrypt(raw[1:]), raw[0]), raw


def test_client_frames_decode_to_recorded_plaintext():
    fx = json.loads(FIXTURE.read_text())
    cipher = RebornEncryption(fx["key"])
    odd_uncompressed = set()
    for frame in fx["client_frames"]:
        plain, raw = _decode(cipher, frame["wire"])
        assert plain.hex() == frame["plain"]
        if raw[0] == 0x02 and len(raw[1:]) % 4:
            odd_uncompressed.add(len(raw[1:]))
    # The 21-, 23- and 3-byte uncompressed bodies end in a partial 4-byte
    # cipher group; they only decode to the recorded plaintext because that
    # partial group IS ciphered on uncompressed bodies. (No short compressed
    # frame exists in this capture, so it says nothing about those.)
    assert {21, 23, 3} <= odd_uncompressed


def test_server_frames_decode_from_recorded_seed():
    fx = json.loads(FIXTURE.read_text())
    cipher = RebornEncryption(fx["key"])
    cipher.iterator = fx["server_seed_iterator"]
    assert len(fx["server_frames"]) == 7
    for frame in fx["server_frames"]:
        plain, _ = _decode(cipher, frame["wire"])
        assert len(plain) == frame["plain_len"]
        assert _bzip2_crc(plain) == frame["plain_bzip2_crc"]
