"""Recorded wire vectors for the 3D link, decoded to their stated fields.

Vectors come from third-party/Graal_analysis/torque/udp-session.md (real 5.12
client bytes marked [run], test-server bytes marked [srv]) and
third-party/graal-client-repro/common/cpp/graal3dengine/tests/vectors.hpp (same hex).
Client-written packets are re-encoded and compared bit for bit.
"""
import zlib

import pytest
from link3d_support import SERVER_SESSION, VECTORS, vec

from reborn_protocol.link3d import (BitReader, BitWriter, Connected, ControlObject, GAME_STRING, GhostCreated,
                                    Link3D, LoginStep, RemoteCommand)
from reborn_protocol.link3d import oob
from reborn_protocol.link3d.events import encode_remote_command, read_event_payload
from reborn_protocol.link3d.gamesection import read_client_game_section
from reborn_protocol.link3d.objects import (GameObjectState, SkyState, SunState, read_game_object_update,
                                            read_sky_update, read_sun_update, section_bit,
                                            write_game_object_update)
from reborn_protocol.link3d.packets import PT_DATA, read_header
from reborn_protocol.link3d.terrain import (TerrainChunk, chunk_stamp, decode_chunk, encode_chunk, pack_chunk)

DIGEST = (0x03020100, 0x07060504, 0x0B0A0908, 0x0F0E0D0C)


def test_every_vector_is_present_and_sized():
    assert len(VECTORS) == 16
    for v in VECTORS.values():
        assert len(bytes.fromhex(v["hex"])) == v["byte_len"], v["name"]


def test_challenge_request_vector_encodes_bit_exact():
    pkt = oob.decode_oob(vec("challenge_request_seq0x400"))
    assert isinstance(pkt, oob.ChallengeRequest) and pkt.sequence == 0x400
    assert oob.encode_challenge_request(0x400) == vec("challenge_request_seq0x400")


def test_challenge_response_vector():
    pkt = oob.decode_oob(vec("challenge_response_digest_00_0f"))
    assert pkt.sequence == 0x400 and pkt.digest == DIGEST
    assert oob.encode_challenge_response(0x400, DIGEST) == vec("challenge_response_digest_00_0f")


def test_connect_request_vector_decodes_and_re_encodes_bit_exact():
    raw = vec("connect_request_5.12_71B")
    pkt = oob.decode_oob(raw)
    assert isinstance(pkt, oob.ConnectRequest)
    assert pkt.sequence == 0x400 and pkt.digest == DIGEST
    assert pkt.connection_class == "GameConnection"
    assert pkt.net_class_group == 0 and pkt.class_crc == 0xFFFFFFFF
    assert pkt.game == GAME_STRING
    assert pkt.protocol == 24 and pkt.min_protocol == 24
    assert pkt.args == ("guest", "")
    assert oob.encode_connect_request(pkt.sequence, pkt.digest, pkt.game, pkt.protocol, pkt.password,
                                      pkt.args) == raw
    assert len(raw) == 71  # bit-exact re-encode above leaves no bits over


def test_link_writes_the_recorded_connect_request():
    raw = vec("connect_request_5.12_71B")
    password = oob.decode_oob(raw).password
    link = Link3D("guest", password=password)
    link.start(0.0)
    assert link.poll(0.0) == [vec("challenge_request_seq0x400")]
    link.datagram_received(vec("challenge_response_digest_00_0f"), 0.1)
    assert link.poll(0.1) == [raw]


@pytest.mark.parametrize("name,protocol,objects,events", [
    ("connect_accept_empty_table", 24, 0, 0),
    ("connect_accept_full_276B", 24, 10, 9),
])
def test_connect_accept_vectors(name, protocol, objects, events):
    raw = vec(name)
    pkt = oob.decode_oob(raw)
    assert isinstance(pkt, oob.ConnectAccept)
    assert pkt.sequence == 0x400 and pkt.protocol == protocol
    assert len(pkt.object_classes) == objects and len(pkt.event_classes) == events
    assert oob.encode_connect_accept(pkt.sequence, pkt.object_classes, pkt.event_classes, pkt.protocol) == raw


def test_full_accept_class_names():
    pkt = oob.decode_oob(vec("connect_accept_full_276B"))
    assert pkt.object_classes == {
        0: "Camera", 1: "DynamicGrass", 2: "DynamicGrassReplicator", 3: "DynamicShapeReplicator",
        4: "GameObject", 5: "Sky", 6: "Sun", 7: "TerrainBlock", 8: "WaterBlock", 9: "fxSunLight"}
    assert pkt.event_classes == {
        0: "BigDataChunkEvent", 1: "BigDataStartEvent", 2: "ConnectionMessageEvent",
        3: "GhostAlwaysObjectEvent", 4: "NetStringEvent", 5: "RemoteCommandEvent", 6: "RequestReloadEvent",
        7: "TerrainChunkEvent", 8: "TerrainRequestUpdatesEvent"}


def test_first_client_packets_are_produced_bit_exact():
    link = Link3D("guest", password="x")
    link.start(0.0)
    link.poll(0.0)
    link.datagram_received(vec("challenge_response_digest_00_0f"), 0.0)
    link.poll(0.0)
    link.datagram_received(vec("connect_accept_empty_table"), 0.0)
    assert link.poll(0.0) == [vec("client_data_packet_1")]
    assert link.poll(0.5) == []  # nothing before the keep-alive is due
    assert link.poll(1.5) == [vec("client_data_packet_2")]
    assert link.stats.internal_errors == 0


def test_client_data_packet_1_fields():
    raw = vec("client_data_packet_1")
    r = BitReader(raw)
    h = read_header(r)
    assert (h.connect_bit, h.seq, h.ack, h.ptype, h.ack_bytes) == (0, 1, 0, PT_DATA, 0)
    assert r.flag() is False          # current rate unchanged
    assert r.flag() is True           # max rate
    assert (r.bits(10), r.bits(10)) == (32, 450)
    gs = read_client_game_section(r, GameObjectState())
    assert gs.first_person and gs.position == (0.0, 0.0, 0.0)
    assert gs.control_index is None and gs.own_sections is None and gs.fov is None


def test_client_data_packet_2_fields():
    r = BitReader(vec("client_data_packet_2"))
    h = read_header(r)
    assert (h.seq, h.ack, h.ptype, h.ack_bytes) == (2, 0, PT_DATA, 0)
    assert (r.flag(), r.flag()) == (False, False)


def test_gameobject_create_vector_decodes_and_re_encodes_bit_exact():
    raw = vec("gameobject_create_471bits")
    r = BitReader(raw)
    o = GameObjectState()
    sections = read_game_object_update(r, o)
    assert r.pos == 471
    assert o.name == "G3DPlayer_lab" and o.shape == "labcube.3ds" and o.nickname == "lab"
    assert o.position == (0.0, 0.0, 1.0) and o.axis == (0.0, 0.0, 1.0) and o.angle == 0.0
    assert o.nick_color == (255, 255, 255, 255) and o.flags == 0x48
    assert sections == sum(section_bit(n) for n in (1, 3, 5, 12, 13))
    w = BitWriter()
    write_game_object_update(w, o, sections)
    assert w.pos == 471 and w.to_bytes() == raw


def test_gameobject_empty_update_is_13_flags():
    r = BitReader(vec("gameobject_empty_update_13bits"))
    assert read_game_object_update(r, GameObjectState()) == 0 and r.pos == 13
    w = BitWriter()
    write_game_object_update(w, GameObjectState(), 0)
    assert w.pos == 13 and w.to_bytes() == vec("gameobject_empty_update_13bits")


def test_sun_vector():
    r = BitReader(vec("sun_379bits"))
    s = SunState()
    read_sun_update(r, s)
    assert r.pos == 379 and s.init and s.name == "Sun"
    assert s.direction == pytest.approx((0.57735, 0.57735, -0.57735), abs=1e-5)
    assert s.color == pytest.approx((0.8, 0.8, 0.8, 1.0), abs=1e-6)
    assert s.ambient == pytest.approx((0.3, 0.3, 0.35, 1.0), abs=1e-6)


def test_sky_vector():
    r = BitReader(vec("sky_956bits"))
    s = SkyState()
    read_sky_update(r, s)
    assert r.pos == 956 and s.init and s.name == "Sky"
    assert s.visible_distance == 500.0
    assert s.textures == "sky_fr,sky_rt,sky_bk,sky_lf,sky_up,sky_dn"
    assert s.fog_color == pytest.approx((0.5, 0.6, 0.8), abs=1e-6)
    assert s.fog_volumes == () and s.options == (1, 0, 0)
    assert s.solid_color == pytest.approx((0.4, 0.6, 0.9), abs=1e-6)


def test_recorded_server_session_end_to_end():
    link = Link3D("guest", password="pw")
    link.start(0.0)
    link.poll(0.0)
    link.datagram_received(vec("challenge_response_digest_00_0f"), 0.01)
    link.poll(0.01)
    link.datagram_received(vec("connect_accept_full_276B"), 0.02)
    assert link.poll(0.02) == [vec("client_data_packet_1")]
    t = 0.03
    replies = []
    for name in SERVER_SESSION:
        if name == SERVER_SESSION[4]:
            # The recorded seq 5 acks our own keep-alive (our data packet 5): send it first.
            t += 1.0
            assert len(link.poll(t)) == 1
        link.datagram_received(vec(name), t)
        replies.append(link.poll(t))
        t += 0.1
    assert link.stats.malformed == link.stats.malformed_body == link.stats.internal_errors == 0
    events = link.drain_events()
    assert isinstance(events[0], Connected)
    cmds = [e.name for e in events if isinstance(e, RemoteCommand)]
    assert cmds == ["MissionStartPhase1", "MissionStartPhase2"]
    assert [e.step for e in events if isinstance(e, LoginStep)] == [2, 3, 4, 5, 6]
    created = [e for e in events if isinstance(e, GhostCreated)]
    assert [(e.index, e.class_name) for e in created] == [(0, "Sun"), (1, "GameObject")]
    assert created[0].state.name == "Sun" and created[1].state.name == "G3DPlayer_lab"
    ctrl = [e for e in events if isinstance(e, ControlObject)]
    assert len(ctrl) == 1 and ctrl[0].index == 1 and ctrl[0].server_time_ms == 1180
    # The replies: Phase1Ack, Phase2Ack, then own object back, then a bare ack (5 bytes).
    ev = link.event_classes
    assert len(replies[0]) == len(replies[1]) == len(replies[2]) == 1
    assert len(replies[3]) == 1 and len(replies[3][0]) == 5 and len(replies[4]) == 1 and len(replies[4][0]) == 5
    for reply, expect in ((replies[0][0], "MissionStartPhase1Ack"), (replies[1][0], "MissionStartPhase2Ack")):
        r = BitReader(reply)
        read_header(r)
        r.flag()
        r.flag()
        read_client_game_section(r, GameObjectState())
        assert not r.flag()           # no unguaranteed events
        assert r.flag() and not r.flag()  # one guaranteed event, explicit seq
        r.bits(7)
        class_id = r.bits(12)
        assert ev[class_id] == "RemoteCommandEvent"
        length = r.bits(14)
        sub = r.window(length)
        parsed = read_event_payload(sub, class_id, ev[class_id], length)
        assert parsed.args == [(1, expect)]
    # Third reply carries the control object back: shape, transform (axis 1,0,0), flags.
    r = BitReader(replies[2][0])
    h = read_header(r)
    assert h.seq == 4 and h.ack == 3
    r.flag()
    r.flag()
    own = GameObjectState()
    gs = read_client_game_section(r, own)
    assert gs.control_index == 1
    assert gs.own_sections == sum(section_bit(n) for n in (3, 5, 13))
    assert own.shape == "labcube.3ds" and own.axis == (1.0, 0.0, 0.0) and own.flags == 0x48


def test_remote_command_round_trip_with_integers():
    args = ["MissionStartPhase1Ack", 7, -300, 100000, None, 0]
    w = encode_remote_command(args)
    got = read_event_payload(BitReader(w.to_bytes()), 5, "RemoteCommandEvent", w.pos)
    decoded = [v for _, v in got.args]
    assert decoded == args


def test_crc32_stamp_relation():
    assert zlib.crc32(b"123456789") == 0xCBF43926
    assert chunk_stamp(b"123456789") == 0xCBF43926 ^ 0xFFFFFFFF == 0x340BC6D9


def _slope_chunk() -> TerrainChunk:
    c = TerrainChunk()
    c.heights = [400 + 3 * x + 2 * y for y in range(16) for x in range(16)]
    c.hole_mode = 2
    return c


def test_chunk_round_trip_flat_and_slope():
    flat = TerrainChunk(heights=[800] * 256)
    for c in (flat, _slope_chunk()):
        again = decode_chunk(encode_chunk(c))
        assert again.heights == c.heights
        assert encode_chunk(again) == encode_chunk(c)
    assert flat.height_metres(0, 0) == 100.0  # 800 wire units, 8 per world unit
    assert len(pack_chunk(flat)) <= 1023


def test_chunk_cliff_settles_to_a_fixed_point():
    c = TerrainChunk(heights=[0 if x < 8 else 4000 for y in range(16) for x in range(16)])
    once = decode_chunk(encode_chunk(c))
    assert once.heights != c.heights  # a cliff over 127 per step does not survive
    twice = decode_chunk(encode_chunk(once))
    assert encode_chunk(twice) == encode_chunk(once)
