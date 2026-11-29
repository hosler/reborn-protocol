"""Scripted sessions against the 3D link: server packets in, events and replies out.

Packet shapes follow third-party/Graal_analysis/torque/udp-session.md and the
scenarios of third-party/graal-client-repro/common/cpp/graal3dengine/tests/link_test.cpp.
"""
import zlib

import pytest
from link3d_support import (connected_link, event_id, object_id, server_data_packet, vec)

from reborn_protocol.link3d import (BitReader, BitWriter, CameraSelected, ControlObject, Disconnected,
                                    FieldOfView, GhostCreated, GhostDeleted, GhostUpdated, Link3D, LinkState,
                                    LoginStep, Rejected, RemoteCommand, TerrainChunkReceived, TextChannelMessage)
from reborn_protocol.link3d import oob
from reborn_protocol.link3d.events import (encode_bigdata_chunk, encode_bigdata_start, encode_ghost_always,
                                           encode_net_string, encode_remote_command,
                                           encode_terrain_chunk_event, read_event_payload)
from reborn_protocol.link3d.gamesection import read_client_game_section
from reborn_protocol.link3d.limits import MAX_IN_FLIGHT
from reborn_protocol.link3d.objects import (GameObjectState, section_bit, write_game_object_update)
from reborn_protocol.link3d.packets import PT_ACK, PT_DATA, PT_PING, read_header
from reborn_protocol.link3d.terrain import TerrainChunk, pack_chunk


def parse_client_packet(link, raw, own=None):
    """What a server reads from one client data packet: (header, game section, [(class name, parsed)])."""
    r = BitReader(raw)
    h = read_header(r)
    if h.ptype != PT_DATA:
        return h, None, []
    if r.flag():
        r.bits(20)
    if r.flag():
        r.bits(20)
    gs = read_client_game_section(r, own or GameObjectState())
    while r.flag():  # unguaranteed
        r.bits(12)
        r.skip(r.bits(14))
    events = []
    while r.flag():
        if not r.flag():
            r.bits(7)
        cid = r.bits(12)
        n = r.bits(14)
        sub = r.window(n)
        name = link.event_classes[cid]
        events.append((name, read_event_payload(sub, cid, name, n)))
        r.adopt(sub)
    return h, gs, events


def terrain_block_payload() -> BitWriter:
    t = BitWriter()
    t.flag(True)
    t.pstring("Terrain")
    t.u32(0)
    t.pstring("")
    t.pstring("")
    t.f32(1.0)
    t.f32(0.01)
    t.u32(8)
    t.u32(8)   # square size
    t.u8(1)    # repeat
    return t


def water_payload() -> BitWriter:
    w = BitWriter()
    w.flag(True)
    w.pstring("Lake")
    for f in (10.0, 20.0, 3.0, 0.0, 0.0, 0.0):
        w.f32(f)
    w.flag(False)
    for f in (2048.0, 1024.0, 5.0):
        w.f32(f)
    for tx in ("water", "spec", "envover", "envunder", "shore", "sub1", "sub2"):
        w.pstring(tx)
    w.u32(1)
    for f in (1.0, 0.5, 0.2, 0.75, 0.3):
        w.f32(f)
    w.u8(1)
    w.u8(0)
    for i in range(12):
        w.f32(float(i))
    for _ in range(4):
        w.u8(255)
    w.f32(8.0)
    w.u8(1)
    return w


def test_terrain_water_and_request():
    link = connected_link()
    terrain_cls, water_cls = object_id(link, "TerrainBlock"), object_id(link, "WaterBlock")
    chunk_ev, always = event_id(link, "TerrainChunkEvent"), event_id(link, "GhostAlwaysObjectEvent")
    chunk = TerrainChunk(heights=[800] * 256)
    zdata = pack_chunk(chunk)
    events = [
        (chunk_ev, encode_terrain_chunk_event(1, 1, 0xDEADBEEF, b"early")),      # before the block: dropped
        (always, encode_ghost_always(1, terrain_cls, terrain_block_payload())),
        (always, encode_ghost_always(2, water_cls, water_payload())),
        (chunk_ev, encode_terrain_chunk_event(3, 4, 0, zdata)),
        (chunk_ev, encode_terrain_chunk_event(5, 5, 0, b"")),                    # empty: ignored
        (chunk_ev, encode_terrain_chunk_event(6, 6, 0, b"not zlib")),            # corrupt: zeros
    ]
    link.datagram_received(server_data_packet(1, 0, events=events), 1.0)
    evs = link.drain_events()
    created = {e.index: e for e in evs if isinstance(e, GhostCreated)}
    tb = created[1].state
    assert created[1].class_name == "TerrainBlock" and tb.init and tb.name == "Terrain"
    assert tb.square_size == 8 and tb.repeat
    wb = created[2].state
    assert (wb.name, wb.position[1], wb.scale[0], wb.rotation[3]) == ("Lake", 20.0, 2048.0, 1.0)
    assert wb.textures[0] == "water" and wb.textures[4] == "shore" and wb.submerge_textures[1] == "sub2"
    assert wb.liquid_type == 1 and wb.opacity == pytest.approx(0.75) and wb.remove_wet_edges and not wb.use_depth_mask
    assert wb.shading[11] == 11.0 and wb.specular_color[2] == 1.0 and wb.specular_power == 8.0 and wb.ignore_terrain
    chunks = [e for e in evs if isinstance(e, TerrainChunkReceived)]
    assert [(c.x, c.y, c.corrupt) for c in chunks] == [(3, 4, False), (6, 6, True)]
    assert chunks[0].chunk.heights == [800] * 256 and chunks[1].chunk.heights == [0] * 256
    assert link.stats.terrain_dropped == 2
    # One request with 256 zero stamps, sent once.
    out = link.poll(1.0)
    assert len(out) == 1
    _, _, parsed = parse_client_packet(link, out[0])
    assert [n for n, _ in parsed] == ["TerrainRequestUpdatesEvent"]
    assert parsed[0][1].stamps == (0,) * 256
    link.datagram_received(server_data_packet(2, 1, events=[], ghosts=[]), 1.1)
    assert all(parse_client_packet(link, d)[2] == [] for d in link.poll(1.1))


def test_terrain_request_carries_given_stamps():
    stamps = list(range(256))
    link = connected_link(terrain_stamps=stamps)
    link.datagram_received(server_data_packet(
        1, 0, events=[(event_id(link, "GhostAlwaysObjectEvent"),
                       encode_ghost_always(1, object_id(link, "TerrainBlock"), terrain_block_payload()))]), 1.0)
    raw = link.poll(1.0)[0]
    _, _, parsed = parse_client_packet(link, raw)
    assert parsed[0][1].stamps == tuple(stamps)


def test_tagged_command_names_are_accepted_and_answered_with_plain_strings():
    link = connected_link()
    net, cmd = event_id(link, "NetStringEvent"), event_id(link, "RemoteCommandEvent")
    tagged = BitWriter()
    tagged.bits(1, 5)
    tagged.bits(2, 2)   # code 2: tag
    tagged.bits(0, 5)   # tag id 0
    events = [(net, encode_net_string(0, "MissionStartPhase1")), (cmd, tagged)]
    link.datagram_received(server_data_packet(1, 0, events=events), 1.0)
    evs = link.drain_events()
    assert [e.name for e in evs if isinstance(e, RemoteCommand)] == ["MissionStartPhase1"]
    assert [e.step for e in evs if isinstance(e, LoginStep)] == [2]
    _, _, parsed = parse_client_packet(link, link.poll(1.0)[0])
    assert parsed[0][1].args == [(1, "MissionStartPhase1Ack")]  # plain string, code 1


def test_unknown_command_names_are_ignored():
    link = connected_link()
    link.datagram_received(server_data_packet(
        1, 0, events=[(event_id(link, "RemoteCommandEvent"), encode_remote_command(["Whatever", 5, "x"]))]), 1.0)
    evs = link.drain_events()
    assert [(e.name, e.args) for e in evs if isinstance(e, RemoteCommand)] == [("Whatever", [5, "x"])]
    assert not [e for e in evs if isinstance(e, LoginStep)]
    assert len(link.poll(1.0)[0]) == 5  # only an ack


def test_guaranteed_events_are_delivered_in_order_across_packets():
    link = connected_link()
    cmd = event_id(link, "RemoteCommandEvent")

    def command(n):
        return (cmd, encode_remote_command(["c%d" % n]))

    # Packet seq 1 carries event 1 only (event 0 is missing): held.
    link.datagram_received(server_data_packet(1, 0, events=[command(1)], first_event_seq=1), 1.0)
    assert not [e for e in link.drain_events() if isinstance(e, RemoteCommand)]
    # Packet seq 2 carries events 0 and 1 (retransmission): both delivered once, in order.
    link.datagram_received(server_data_packet(2, 0, events=[command(0), command(1)], first_event_seq=0), 1.1)
    names = [e.name for e in link.drain_events() if isinstance(e, RemoteCommand)]
    assert names == ["c0", "c1"]
    # A replay of event 1 is not delivered again.
    link.datagram_received(server_data_packet(3, 0, events=[command(1)], first_event_seq=1), 1.2)
    assert not [e for e in link.drain_events() if isinstance(e, RemoteCommand)]


def test_event_numbers_wrap_past_127():
    link = connected_link()
    cmd = event_id(link, "RemoteCommandEvent")
    for n in range(300):
        pkt = server_data_packet((n + 1) & 0x1FF, 0, events=[(cmd, encode_remote_command(["e%d" % n]))],
                                 first_event_seq=n)
        link.datagram_received(pkt, 1.0 + n * 0.01)
        link.poll(1.0 + n * 0.01)
    names = [e.name for e in link.drain_events() if isinstance(e, RemoteCommand)]
    assert names == ["e%d" % n for n in range(300)]


def test_camera_control_object_and_field_of_view():
    link = connected_link()
    always = event_id(link, "GhostAlwaysObjectEvent")
    cam = GameObjectState(name="TestCamera", position=(-3.0, 4.0, 2.8), axis=(0.0, 0.0, 1.0), angle=2.44)
    cp = BitWriter()
    write_game_object_update(cp, cam, section_bit(1) | section_bit(5))
    cp.flag(False)
    cp.flag(False)
    link.datagram_received(server_data_packet(1, 0, events=[(always, encode_ghost_always(2, 0, cp))]), 1.0)
    link.poll(1.0)
    g = link.ghosts.get(2)
    assert g.class_name == "Camera" and g.state.object.name == "TestCamera"
    # The Camera as control object (empty update), camera ghost and a fov of 60.
    link.datagram_received(server_data_packet(2, 1, control=(2, GameObjectState(), 0), camera_index=2, fov=60,
                                              camera_control=True), 1.1)
    evs = link.drain_events()
    assert [e.index for e in evs if isinstance(e, ControlObject)] == [2]
    assert [e.index for e in evs if isinstance(e, CameraSelected)] == [2]
    assert [e.degrees for e in evs if isinstance(e, FieldOfView)] == [60]
    assert link.control_index == 2 and link.camera_index == 2 and link.field_of_view == 60
    assert not [e for e in evs if isinstance(e, LoginStep)]  # no mission phases came
    # The reply names the camera and writes it back: transform and flags 0, then two camera flags.
    out = link.poll(1.1)
    r = BitReader(out[0])
    read_header(r)
    r.flag()
    r.flag()
    own = GameObjectState()
    gs = read_client_game_section(r, own, camera_control=True)
    assert gs.control_index == 2 and gs.own_sections == section_bit(5) | section_bit(13)
    assert gs.position[0] == pytest.approx(-3.0)
    # Later keep-alives send an empty update.
    r = BitReader(link.poll(2.5)[0])
    read_header(r)
    r.flag()
    r.flag()
    assert read_client_game_section(r, GameObjectState(), camera_control=True).own_sections == 0


def test_ghost_section_create_update_delete():
    link = connected_link()
    obj = object_id(link, "GameObject")
    a = GameObjectState(name="one", shape="a.dts")
    pa = BitWriter()
    write_game_object_update(pa, a, section_bit(1) | section_bit(3))
    link.datagram_received(server_data_packet(1, 0, ghosts=[(5, obj, pa)]), 1.0)
    pb = BitWriter()
    write_game_object_update(pb, GameObjectState(name="two"), section_bit(1))
    link.datagram_received(server_data_packet(2, 0, ghosts=[(5, obj, pb)]), 1.1)
    link.datagram_received(server_data_packet(3, 0, ghosts=[(5, obj, None)]), 1.2)
    evs = link.drain_events()
    kinds = [type(e).__name__ for e in evs if isinstance(e, (GhostCreated, GhostUpdated, GhostDeleted))]
    assert kinds == ["GhostCreated", "GhostUpdated", "GhostDeleted"]
    updated = [e for e in evs if isinstance(e, GhostUpdated)][0]
    assert updated.state.name == "two" and updated.state.shape == "a.dts"  # shape kept from the create
    assert 5 not in link.ghosts


def test_unknown_ghost_class_is_kept_raw():
    link = connected_link()
    payload = BitWriter()
    payload.bits(0x2AB, 10)
    link.datagram_received(server_data_packet(1, 0, ghosts=[(3, object_id(link, "fxSunLight"), payload)]), 1.0)
    (ev,) = [e for e in link.drain_events() if isinstance(e, GhostCreated)]
    assert ev.class_name == "fxSunLight" and ev.state is None and ev.bit_length == 10
    assert int.from_bytes(ev.raw, "little") == 0x2AB


def test_text_channel_plain_and_zlib():
    link = connected_link()
    start, chunk = event_id(link, "BigDataStartEvent"), event_id(link, "BigDataChunkEvent")
    plain = b"s lab.flag\n"
    packed = zlib.compress(b"addweapon text " * 20)
    events = [
        (start, encode_bigdata_start(7, "", "events", "", len(plain))),
        (chunk, encode_bigdata_chunk(7, plain)),
        (start, encode_bigdata_start(8, "Bow", "addweapon", "Bow", len(packed), 1)),
        (chunk, encode_bigdata_chunk(8, packed[:150])),
        (chunk, encode_bigdata_chunk(8, packed[150:])),
    ]
    link.datagram_received(server_data_packet(1, 0, events=events), 1.0)
    msgs = [e.message for e in link.drain_events() if isinstance(e, TextChannelMessage)]
    assert [(m.s1, m.s2, m.s3) for m in msgs] == [("", "events", ""), ("Bow", "addweapon", "Bow")]
    assert msgs[0].data == plain and msgs[0].text == "s lab.flag\n"
    assert msgs[1].data == b"addweapon text " * 20


def test_client_text_lines_go_out_as_one_events_message():
    link = connected_link()
    link.send_text_line("w Bow")
    link.send_text_line("s client.lab=1")
    out = link.poll(0.5)
    assert len(out) == 1
    _, _, parsed = parse_client_packet(link, out[0])
    assert [n for n, _ in parsed] == ["BigDataStartEvent", "BigDataChunkEvent"]
    start, chunk = parsed[0][1], parsed[1][1]
    assert (start.s1, start.s2, start.s3, start.total, start.compression) == ("", "events", "", 20, 0)
    assert chunk.data == b"w Bow\ns client.lab=1"


def test_send_remote_command_and_event_numbering():
    link = connected_link()
    assert link.send_remote_command("hello", 5, "x")
    assert link.send_remote_command("second")
    out = link.poll(0.5)
    _, _, parsed = parse_client_packet(link, out[0])
    assert [p.args[0] for _, p in parsed] == [(1, "hello"), (1, "second")]
    assert parsed[0][1].args[1:] == [(3, 5), (1, "x")]


def test_lost_packet_events_are_sent_again():
    link = connected_link()
    link.send_remote_command("important")
    first = link.poll(0.5)
    assert len(first) == 1
    # Server packet 1 acks our packet 2 but not packet 1... we sent seq 1 (handshake) and seq 2.
    # highest ack 2 with only bit 1 set (our seq 1): our seq 2 is lost.
    link.datagram_received(server_data_packet(1, 2, mask=0x02), 0.6)
    out = link.poll(0.6)
    names = [n for d in out for n, _ in parse_client_packet(link, d)[2]]
    assert names == ["RemoteCommandEvent"]


def test_delivered_packet_events_are_not_resent():
    link = connected_link()
    link.send_remote_command("once")
    link.poll(0.5)
    link.datagram_received(server_data_packet(1, 2, mask=0x03), 0.6)
    out = link.poll(0.6)
    assert [n for d in out for n, _ in parse_client_packet(link, d)[2]] == []


def test_window_of_unacknowledged_packets():
    link = connected_link()
    t = 5.0
    sent = 1  # the packet right after accept
    for i in range(60):
        link.send_remote_command("e%d" % i)
        t += 0.05
        for d in link.poll(t):
            if read_header(BitReader(d)).ptype == PT_DATA:
                sent += 1
    assert sent <= MAX_IN_FLIGHT  # no more than 30 data packets in flight; the rest wait


def test_keepalive_ping_and_silence_timeout():
    link = connected_link()
    assert link.poll(0.5) == []
    out = link.poll(1.5)
    assert len(out) == 1 and read_header(BitReader(out[0])).ptype == PT_DATA
    assert len(out[0]) == 17  # idle data packet before a control object
    # Nothing is acked for 4.6 s: a ping.
    pings = []
    t = 1.5
    while t < 8.0:
        t += 0.25
        for d in link.poll(t):
            if read_header(BitReader(d)).ptype == PT_PING:
                pings.append(t)
    assert pings and pings[0] >= 0.02 + 4.6
    link.poll(40.0)
    assert link.state is LinkState.CLOSED
    assert any(isinstance(e, Disconnected) for e in link.drain_events())


def test_ping_is_answered_with_an_ack():
    link = connected_link()
    from reborn_protocol.link3d.packets import write_header
    w = BitWriter()
    write_header(w, 0, 0, 0, PT_PING, 0, 0)
    link.datagram_received(w.to_bytes(), 1.0)
    out = link.poll(1.0)
    assert len(out) == 1 and read_header(BitReader(out[0])).ptype == PT_ACK


def test_idle_data_packet_after_control_object_is_21_bytes():
    link = connected_link()
    link.datagram_received(vec("server_seq1_142B_phase1_and_ghosts"), 1.0)
    link.datagram_received(vec("server_seq2_28B_phase2"), 1.0)
    link.datagram_received(vec("server_seq3_13B_control_object"), 1.0)
    link.poll(1.0)
    link.datagram_received(vec("server_seq4_6B_keepalive"), 1.0)
    link.poll(1.0)
    out = link.poll(2.5)
    assert len(out) == 1 and len(out[0]) == 21


def test_set_position_reports_the_transform_once():
    link = connected_link()
    for n in ("server_seq1_142B_phase1_and_ghosts", "server_seq2_28B_phase2", "server_seq3_13B_control_object"):
        link.datagram_received(vec(n), 1.0)
    link.poll(1.0)
    link.set_position((5.0, 6.0, 7.0))
    out = link.poll(1.1)
    assert len(out) == 1
    r = BitReader(out[0])
    read_header(r)
    r.flag()
    r.flag()
    own = GameObjectState()
    gs = read_client_game_section(r, own)
    assert gs.position == (5.0, 6.0, 7.0) and gs.own_sections == section_bit(5)
    assert own.position == (5.0, 6.0, 7.0)
    # Not repeated in the next keep-alive.
    out = link.poll(2.5)
    gs = read_client_game_section(*_skip_header(out[0]))
    assert gs.own_sections == 0


def _skip_header(raw):
    r = BitReader(raw)
    read_header(r)
    r.flag()
    r.flag()
    return r, GameObjectState()


def test_server_move_of_own_object_is_reported():
    link = connected_link()
    for n in ("server_seq1_142B_phase1_and_ghosts", "server_seq2_28B_phase2", "server_seq3_13B_control_object"):
        link.datagram_received(vec(n), 1.0)
    link.poll(1.0)
    moved = GameObjectState(position=(3.0, 0.0, 1.0), axis=(0.0, 0.0, 1.0), angle=0.5)
    link.datagram_received(server_data_packet(4, 3, control=(1, moved, section_bit(5))), 1.1)
    out = [d for d in link.poll(1.1) if read_header(BitReader(d)).ptype == PT_DATA]
    assert len(out) == 1
    gs = read_client_game_section(*_skip_header(out[0]))
    assert gs.position == (3.0, 0.0, 1.0) and gs.own_sections == section_bit(5)


# -- handshake --------------------------------------------------------------------


def test_handshake_retries_and_gives_up_after_15_seconds():
    link = Link3D("guest")
    link.start(0.0)
    assert len(link.poll(0.0)) == 1
    assert link.poll(0.2) == []
    again = link.poll(0.5)
    assert again == [vec("challenge_request_seq0x400")]
    link.poll(15.2)
    assert link.state is LinkState.CLOSED
    assert any(isinstance(e, Rejected) for e in link.drain_events())


def test_connect_request_is_retried_until_accept():
    link = Link3D("guest", password="pw")
    link.start(0.0)
    link.poll(0.0)
    link.datagram_received(vec("challenge_response_digest_00_0f"), 0.1)
    first = link.poll(0.1)
    assert len(first) == 1 and link.poll(0.3) == []
    assert link.poll(0.7) == first


def test_connect_reject_and_wrong_protocol_and_foreign_sequence():
    link = Link3D("guest")
    link.start(0.0)
    link.poll(0.0)
    link.datagram_received(oob.encode_challenge_response(0x999, (1, 2, 3, 4)), 0.1)  # another link
    assert link.state is LinkState.CHALLENGING and link.stats.dropped == 1
    link.datagram_received(vec("challenge_response_digest_00_0f"), 0.1)
    link.datagram_received(oob.encode_connect_reject(0x400, "CHR_PASSWORD"), 0.2)
    (ev,) = [e for e in link.drain_events() if isinstance(e, Rejected)]
    assert ev.reason == "CHR_PASSWORD" and link.state is LinkState.CLOSED

    old = Link3D("guest", protocol=21)
    old.start(0.0)
    old.datagram_received(vec("challenge_response_digest_00_0f"), 0.1)
    old.datagram_received(vec("connect_accept_empty_table"), 0.2)
    (ev,) = [e for e in old.drain_events() if isinstance(e, Rejected)]
    assert "protocol 24" in ev.reason


def test_protocol_21_connects_with_its_own_number():
    link = Link3D("guest", protocol=21)
    link.start(0.0)
    link.datagram_received(vec("challenge_response_digest_00_0f"), 0.1)
    (req,) = link.poll(0.1)[-1:]
    pkt = oob.decode_oob(req)
    assert pkt.protocol == 21 and pkt.min_protocol == 21
    link.datagram_received(oob.encode_connect_accept(0x400, {4: "GameObject"}, {5: "RemoteCommandEvent"}, 21), 0.2)
    assert link.state is LinkState.CONNECTED


def test_server_disconnect_closes_the_link():
    link = connected_link()
    link.datagram_received(oob.encode_disconnect(0x400, "bye"), 1.0)
    (ev,) = [e for e in link.drain_events() if isinstance(e, Disconnected)]
    assert ev.reason == "bye" and link.state is LinkState.CLOSED


def test_disconnect_sends_0x26():
    link = connected_link()
    link.disconnect("")
    (d,) = link.poll(1.0)
    assert isinstance(oob.decode_oob(d), oob.Disconnect)


def test_wrong_connect_bit_is_dropped():
    link = connected_link()
    link.datagram_received(server_data_packet(1, 0, connect_bit=1), 1.0)
    assert link.stats.dropped == 1


def test_custom_connect_sequence_odd_sets_the_connect_bit():
    link = Link3D("guest", connect_sequence=0x401)
    link.start(0.0)
    link.datagram_received(oob.encode_challenge_response(0x401, (0, 0, 0, 0)), 0.0)
    link.datagram_received(oob.encode_connect_accept(0x401, {}, {}, 24), 0.0)
    (first,) = link.poll(0.0)[-1:]
    assert read_header(BitReader(first)).connect_bit == 1
