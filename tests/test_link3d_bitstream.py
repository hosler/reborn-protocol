"""Bit stream and the two string forms (link3d.bitstream, link3d.huffman)."""
import pytest
from hypothesis import given, strategies as st

from reborn_protocol.link3d import BitReader, BitWriter, DecodeError
from reborn_protocol.link3d import huffman


def test_bits_are_lsb_first():
    w = BitWriter()
    w.bits(0b101, 3)
    w.bits(0xAB, 8)
    w.flag(True)
    data = w.to_bytes()
    r = BitReader(data)
    assert r.bits(3) == 0b101
    assert r.bits(8) == 0xAB
    assert r.flag() is True
    assert r.left() == len(data) * 8 - 12


def test_first_byte_layout():
    w = BitWriter()
    w.flag(True)
    w.flag(False)
    w.bits(3, 2)
    assert w.to_bytes() == bytes([0b1101])


def test_u32_byte_aligned_is_little_endian():
    w = BitWriter()
    w.u32(0x04030201)
    assert w.to_bytes() == bytes([1, 2, 3, 4])
    assert BitReader(w.to_bytes()).u32() == 0x04030201


def test_f32_raw_bits():
    w = BitWriter()
    w.f32(1.0)
    assert w.to_bytes() == bytes.fromhex("0000803f")
    assert BitReader(w.to_bytes()).f32() == 1.0


def test_f32_overflow_is_infinity_not_an_exception():
    w = BitWriter()
    w.f32(1e300)
    assert BitReader(w.to_bytes()).f32() == float("inf")


def test_read_past_end_raises_decode_error():
    r = BitReader(b"\x01")
    r.bits(8)
    with pytest.raises(DecodeError):
        r.flag()
    with pytest.raises(DecodeError):
        BitReader(b"\x01").bits(9)
    with pytest.raises(DecodeError):
        BitReader(b"\x01").seek(9)


def test_huffman_tables_agree_with_stock_torque():
    assert len(huffman.FREQS) == 256 and sum(huffman.FREQS) == 32526
    # Space is the most frequent character, so it gets one of the shortest codes.
    assert huffman.CODES[ord(" ")][1] <= 4
    # A prefix-free code of 256 leaves: Kraft sum is exactly 1.
    assert sum(2.0 ** -n for _, n in huffman.CODES.values()) == pytest.approx(1.0)


def test_string_picks_huffman_when_shorter_and_raw_otherwise():
    w = BitWriter()
    w.string("GameConnection")
    assert BitReader(w.to_bytes()).flag() is True  # text is cheaper in Huffman
    w = BitWriter()
    w.string("\xff\xfe\xfd")  # unused symbols have long codes: raw wins
    assert BitReader(w.to_bytes()).flag() is False
    assert BitReader(w.to_bytes()).string() == "\xff\xfe\xfd"


def test_string_known_encoding_from_the_connect_request_vector():
    # The recorded 71-byte request starts with u8 type, u32 sequence, 16 digest bytes and
    # then the Huffman-coded class name: the bytes after the digest decode to it.
    from link3d_support import vec
    r = BitReader(vec("connect_request_5.12_71B"))
    r.skip(8 + 32 + 128)
    assert r.string() == "GameConnection"


def test_string_truncates_to_255_bytes():
    w = BitWriter()
    w.string("a" * 300)
    assert len(BitReader(w.to_bytes()).string()) == 255


def test_string_raw_length_beyond_data_is_a_decode_error():
    w = BitWriter()
    w.flag(False)
    w.u8(200)  # claims 200 raw bytes, none follow
    with pytest.raises(DecodeError):
        BitReader(w.to_bytes()).string()


def test_pstring_plain_and_prefix_forms():
    w = BitWriter()
    w.pstring("hello world")
    # a prefix-sharing string: keep 6 bytes of the previous string, then "there"
    w.flag(True)
    w.u8(6)
    w.string("there")
    # and a plain one resets the buffer
    w.pstring("x")
    r = BitReader(w.to_bytes())
    assert r.pstring() == "hello world"
    assert r.pstring() == "hello there"
    assert r.pstring() == "x"


def test_pstring_keep_larger_than_previous_is_clamped():
    w = BitWriter()
    w.pstring("ab")
    w.flag(True)
    w.u8(200)
    w.string("c")
    r = BitReader(w.to_bytes())
    r.pstring()
    assert r.pstring() == "abc"


def test_reset_strings_clears_the_previous_buffer():
    w = BitWriter()
    w.pstring("abc")
    w.flag(True)
    w.u8(2)
    w.string("z")
    r = BitReader(w.to_bytes())
    r.pstring()
    r.reset_strings()
    assert r.pstring() == "z"


def test_window_confines_reads():
    w = BitWriter()
    w.bits(0xFFFF, 16)
    r = BitReader(w.to_bytes())
    sub = r.window(4)
    sub.bits(4)
    with pytest.raises(DecodeError):
        sub.flag()
    with pytest.raises(DecodeError):
        r.window(17)


@given(st.text(alphabet=st.characters(min_codepoint=0, max_codepoint=255), max_size=255))
def test_string_round_trip(s):
    w = BitWriter()
    w.string(s)
    r = BitReader(w.to_bytes())
    assert r.string() == s


@given(st.lists(st.tuples(st.integers(1, 32), st.integers(0, 2 ** 32 - 1)), max_size=40))
def test_bits_round_trip(fields):
    w = BitWriter()
    for n, v in fields:
        w.bits(v, n)
    r = BitReader(w.to_bytes())
    for n, v in fields:
        assert r.bits(n) == v & ((1 << n) - 1)
