"""Server handshake, terrain builder, mission state machine and scene sanitising."""
import math
import zlib

import pytest

from reborn_protocol.link3d import BitReader, BitWriter, oob
from reborn_protocol.link3d import server_handshake as sh
from reborn_protocol.link3d import terrain as T
from reborn_protocol.link3d.mission import Control, MissionServer, Phase
from reborn_protocol.link3d.scene import SceneObject, TerrainSpec, clean_text, facing, finite, object_state

SECRET = b"k" * 32
ADDR = ("10.1.2.3", 5555)


# -- handshake ------------------------------------------------------------------------

def test_digest_is_deterministic_and_bound_to_secret_address_and_bucket():
    d = sh.challenge_digest(SECRET, ADDR, 7)
    assert d == sh.challenge_digest(SECRET, ADDR, 7) and len(d) == 4
    assert d != sh.challenge_digest(SECRET, ADDR, 8)
    assert d != sh.challenge_digest(SECRET, ("10.1.2.3", 5556), 7)
    assert d != sh.challenge_digest(SECRET, ("10.1.2.4", 5555), 7)
    assert d != sh.challenge_digest(b"j" * 32, ADDR, 7)


def test_digest_valid_for_its_bucket_and_the_next_only():
    d = sh.challenge_digest(SECRET, ADDR, 7)
    assert sh.digest_is_valid(d, SECRET, ADDR, 7) and sh.digest_is_valid(d, SECRET, ADDR, 8)
    assert not sh.digest_is_valid(d, SECRET, ADDR, 9) and not sh.digest_is_valid(d, SECRET, ADDR, 6)
    assert not sh.digest_is_valid((0, 0, 0, 0), SECRET, ADDR, 7)
    assert sh.time_bucket(59.9) == 0 and sh.time_bucket(60.0) == 1


def test_challenge_response_is_21_bytes_and_echoes_the_sequence():
    resp = sh.challenge_response(oob.encode_challenge_request(0x400), SECRET, ADDR, 3)
    assert len(resp) == 21
    pkt = oob.decode_oob(resp)
    assert pkt.sequence == 0x400 and pkt.digest == sh.challenge_digest(SECRET, ADDR, 3)
    assert sh.challenge_response(oob.encode_challenge_request(1) + b"\0", SECRET, ADDR, 3) is None
    assert sh.challenge_response(oob.encode_challenge_request(1)[:4], SECRET, ADDR, 3) is None


def _request(digest=None, game=oob.GAME_STRING, protocol=24, args=("guest", "Nick"), klass="GameConnection",
             min_protocol=None):
    w = BitWriter()
    w.u8(oob.CONNECT_REQUEST)
    w.u32(0x400)
    for x in digest or sh.challenge_digest(SECRET, ADDR, 3):
        w.u32(x)
    w.string(klass)
    w.u32(0)
    w.u32(0xFFFFFFFF)
    w.string(game)
    w.u32(protocol)
    w.u32(protocol if min_protocol is None else min_protocol)
    w.string("pw")
    w.u32(len(args))
    for a in args:
        w.string(a)
    return w.to_bytes()


def test_a_good_request_is_accepted_for_pairing():
    d = sh.parse_connect_request(_request(), SECRET, ADDR, 3)
    assert d.reply is None and d.request.args == ("guest", "Nick") and d.request.sequence == 0x400
    assert d.request.protocol == 24 and d.request.game == oob.GAME_STRING


@pytest.mark.parametrize("kw,reason", [
    (dict(klass="Other"), sh.REJECT_CLASS),
    (dict(game="Other"), sh.REJECT_GAME),
    (dict(protocol=21), sh.REJECT_PROTOCOL_LESS),
    (dict(protocol=25), sh.REJECT_PROTOCOL_GREATER),
    (dict(protocol=24, min_protocol=25), sh.REJECT_PROTOCOL_GREATER),
    (dict(args=()), sh.REJECT_ARGS),
    (dict(args=("",)), sh.REJECT_ARGS),
    (dict(args=("a" * 65,)), sh.REJECT_ARGS),
    (dict(args=("bad\nname",)), sh.REJECT_ARGS),
])
def test_bad_requests_get_the_reject_packet_with_a_reason(kw, reason):
    d = sh.parse_connect_request(_request(**kw), SECRET, ADDR, 3)
    assert d.request is None
    pkt = oob.decode_oob(d.reply)
    assert isinstance(pkt, oob.ConnectReject) and pkt.reason == reason and pkt.sequence == 0x400


def test_requests_that_took_no_challenge_or_are_malformed_get_no_reply():
    assert sh.parse_connect_request(_request(digest=(1, 2, 3, 4)), SECRET, ADDR, 3) is None
    assert sh.parse_connect_request(_request(), SECRET, ("10.9.9.9", 1), 3) is None
    assert sh.parse_connect_request(_request(), SECRET, ADDR, 20) is None            # digest too old
    raw = _request()
    for n in range(len(raw)):
        assert sh.parse_connect_request(raw[:n], SECRET, ADDR, 3) is None
    assert sh.parse_connect_request(_request(args=tuple("a" * 17)), SECRET, ADDR, 3) is None   # argc over 16


def test_prevalidate_checks_type_and_length_without_parsing():
    assert sh.prevalidate_oob(oob.encode_challenge_request(5)) == oob.CHALLENGE_REQUEST
    assert sh.prevalidate_oob(oob.encode_challenge_request(5) + b"x") is None
    assert sh.prevalidate_oob(b"") is None and sh.prevalidate_oob(b"\x1a") is None
    assert sh.prevalidate_oob(b"\x05" + bytes(10)) is None            # data-link packet
    assert sh.prevalidate_oob(b"\x1e" + bytes(20)) is None            # a type only a server sends
    assert sh.prevalidate_oob(_request()) == oob.CONNECT_REQUEST
    assert sh.prevalidate_oob(_request()[:10]) is None
    assert sh.prevalidate_oob(b"\x20" + bytes(2000)) is None
    assert sh.prevalidate_oob(oob.encode_disconnect(1, "")) == oob.DISCONNECT


# -- terrain --------------------------------------------------------------------------

def test_settle_reaches_a_fixed_point_and_the_stamp_is_the_inverted_crc_of_it():
    c = T.TerrainChunk(heights=[0 if x < 8 else 4000 for y in range(16) for x in range(16)])
    settled = T.settle_chunk(c)
    assert T.encode_chunk(T.decode_chunk(settled)) == settled
    assert T.settled_stamp(settled) == (zlib.crc32(settled) & 0xFFFFFFFF) ^ 0xFFFFFFFF
    # What a client does with the chunk it received: decode, re-encode, stamp: the same stamp.
    got, corrupt = T.decode_compressed_chunk(zlib.compress(settled, 9))
    assert not corrupt and T.chunk_stamp(T.encode_chunk(got)) == T.settled_stamp(settled)


def test_settle_of_random_chunks_always_converges():
    import random
    rng = random.Random(5)
    for _ in range(40):
        c = T.TerrainChunk(heights=[rng.randrange(-30000, 30000) for _ in range(256)],
                           materials=[rng.randrange(0, 31) for _ in range(256)])
        s = T.settle_chunk(c)
        assert T.encode_chunk(T.decode_chunk(s)) == s


def test_heights_info_writer():
    assert T.write_heights_info(["a.png", "b_2.jpg"]) == b"a.png\nb_2.jpg\n"
    for bad in ([], ["x" * 65], ["a b"], ["a,b"], ["a\nb"], ["../x"], [".hidden"], ["é"], ["n%d" % i for i in range(32)]):
        with pytest.raises(T.TerrainBuildError):
            T.write_heights_info(bad)


def _smooth(f):
    return [[f(x, y) for x in range(256)] for y in range(256)]


def test_heightmap_builds_256_chunks_that_decode_back_to_the_heights():
    hm = _smooth(lambda x, y: 20 + 0.25 * x + 0.125 * y)
    mats = _smooth(lambda x, y: 0 if x < 128 else 1)
    chunks = T.heightmap_to_chunks(hm, mats)
    assert len(chunks) == 256 and set(chunks) == {(x, y) for x in range(16) for y in range(16)}
    for (cx, cy), ch in chunks.items():
        assert T.chunk_fits_event(ch.data)
        got, corrupt = T.decode_compressed_chunk(ch.data)
        assert not corrupt
        assert got.heights[0] == round(hm[cy * 16][cx * 16] * 8)
        assert got.materials[0] == (0 if cx * 16 < 128 else 1)
        assert ch.stamp == T.chunk_stamp(T.encode_chunk(got))      # the stamp a client would report


def test_heightmap_errors():
    with pytest.raises(T.TerrainBuildError):
        T.heightmap_to_chunks([[0.0] * 255] * 256)
    with pytest.raises(T.TerrainBuildError):
        T.heightmap_to_chunks(_smooth(lambda x, y: 0.0), [[0] * 256] * 255)
    with pytest.raises(T.TerrainBuildError):
        T.heightmap_to_chunks(_smooth(lambda x, y: 0.0), _smooth(lambda x, y: 31))
    with pytest.raises(T.TerrainBuildError):
        T.heightmap_to_chunks(_smooth(lambda x, y: float("nan")))


def test_a_chunk_over_the_event_limit_is_an_error(monkeypatch):
    assert T.chunk_fits_event(b"x" * 1023) and not T.chunk_fits_event(b"x" * 1024) and not T.chunk_fits_event(b"")
    monkeypatch.setattr(T.zlib, "compress", lambda data, level=6: bytes(1024))
    with pytest.raises(T.TerrainBuildError):
        T.heightmap_to_chunks(_smooth(lambda x, y: 0.0))


def test_terrain_spec_compiles_once_and_checks_square_size():
    spec = TerrainSpec(_smooth(lambda x, y: 1.0), square_size=8)
    assert spec.compile() is spec.compile()
    with pytest.raises(T.TerrainBuildError):
        TerrainSpec(_smooth(lambda x, y: 1.0), square_size=0).compile()


# -- mission --------------------------------------------------------------------------

def _drive(m, now, lit=True, needed=True, answered=True, ready=True):
    return m.next_command(now, scene_ready=ready, lit_created=lit, terrain_needed=needed, terrain_answered=answered)


def test_phase1_waits_for_the_client_and_the_scene():
    m = MissionServer()
    assert _drive(m, 0) is None
    m.client_started()
    assert _drive(m, 0, ready=False) is None
    assert _drive(m, 0) == "MissionStartPhase1"
    assert _drive(m, 0) == "MissionStartPhase1"      # asked again until committed
    m.committed("MissionStartPhase1")
    assert m.phase is Phase.PHASE1_SENT and _drive(m, 0) is None


def test_phase2_is_held_until_lit_and_terrain_answered_with_a_15_second_cap():
    for case in ("lit_only", "terrain_only"):
        m = MissionServer()
        m.client_started()
        m.committed(_drive(m, 0))
        assert m.on_command("MissionStartPhase1Ack", 1.0)
        kw = dict(lit=(case == "lit_only"), answered=(case == "terrain_only"))
        assert _drive(m, 5.0, **kw) is None
        assert _drive(m, 15.9, **kw) is None
        assert _drive(m, 16.1, **kw) == "MissionStartPhase2" and m.hold_expired
    m = MissionServer()
    m.client_started()
    m.committed(_drive(m, 0))
    m.on_command("MissionStartPhase1Ack", 1.0)
    assert _drive(m, 1.0) == "MissionStartPhase2" and not m.hold_expired
    m = MissionServer()
    m.client_started()
    m.committed(_drive(m, 0))
    m.on_command("MissionStartPhase1Ack", 1.0)
    assert _drive(m, 1.0, answered=False, needed=False) == "MissionStartPhase2"   # no terrain: no wait


def test_control_object_only_after_phase2_ack_and_a_created_player_and_only_once():
    m = MissionServer()
    m.client_started()
    m.committed(_drive(m, 0))
    m.on_command("MissionStartPhase1Ack", 0.5)
    assert not m.control_due(True)
    m.committed(_drive(m, 0.6))
    assert not m.control_due(True)                    # phase 2 sent but not acknowledged
    m.on_command("MissionStartPhase2Ack", 0.7)
    assert not m.control_due(False) and m.control_due(True)
    assert not m.camera_named
    m.control_sent()
    assert m.camera_named and not m.control_due(True)
    assert not m.control_notified(False) and m.control_due(True)      # lost: sent again
    m.control_sent()
    assert m.control_notified(True) and m.control is Control.DELIVERED
    assert not m.control_due(True) and m.camera_named
    assert m.take_sky_resend() and not m.take_sky_resend()
    m.control_sent()
    assert m.control is Control.DELIVERED


def test_stray_and_repeated_acks_are_counted_not_acted_on():
    m = MissionServer()
    assert m.on_command("MissionStartPhase2Ack", 0) and m.stray_acks == 1 and m.control is Control.NONE
    m.client_started()
    m.committed(_drive(m, 0))
    m.on_command("MissionStartPhase1Ack", 1.0)
    m.on_command("MissionStartPhase1Ack", 9.0)
    assert m.stray_acks == 2 and m.phase1_acked_at == 1.0
    assert not m.on_command("something else", 0)


# -- scene ----------------------------------------------------------------------------

def test_object_state_is_sanitised():
    o = SceneObject("k", name="n" * 500, shape="s" * 500, skin="k" * 500, chat="c" * 500, nickname="x" * 500,
                    position=(float("nan"), float("inf"), 1e30), axis=(0, 0, 0), angle=float("nan"),
                    nick_color=(300, -1, 5, 6), flags=0x1FFFF, scale=(float("-inf"), 1, 2))
    st = object_state(o)
    assert len(st.name) <= 64 and len(st.shape) <= 128 and len(st.skin) <= 128 and len(st.chat) <= 200
    assert len(st.nickname) <= 32
    assert all(math.isfinite(v) and abs(v) <= 1e6 for v in st.position + st.scale)
    assert st.axis == (0.0, 0.0, 1.0) and st.angle == 0.0
    assert all(0 <= c <= 255 for c in st.nick_color) and st.flags <= 0xFFFF


def test_clean_text_and_finite():
    assert clean_text("a\x00b\x7fc€", 10) == "a?b?c?"
    assert finite("junk") == 0.0 and finite(float("nan")) == 0.0 and finite(1e9) == 1e6 and finite(-1e9) == -1e6


def test_facing_looks_at_the_target_and_degenerates_safely():
    assert facing((0, 0, 0), (0, 0, 0)) == ((0, 0, 0), (0.0, 0.0, 1.0), 0.0)
    pos, axis, angle = facing((0, 0, 0), (0, 10, 0))
    assert (pos, axis, angle) == ((0, 0, 0), (0.0, 0.0, 1.0), 0.0)        # straight along +y: no rotation
    pos, axis, angle = facing((0, 0, 0), (10, 0, 0))
    assert abs(sum(a * a for a in axis) - 1) < 1e-9 and math.isfinite(angle) and angle != 0.0
