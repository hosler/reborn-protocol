"""Regressions for the five review findings on the link3d package (each failed before its fix).

Oracle: third-party/graal-client-repro/common/cpp/graal3dengine/src/link.cpp
(GhostAlways payload decoded with the packet reader at :405-415; guaranteed
event stall noted in the Link3D docstring).
"""
import time

from hypothesis import HealthCheck, given, settings, strategies as st
from link3d_support import connected_link, event_id, object_id, server_data_packet

from reborn_protocol.link3d import BitWriter, Disconnected, GhostCreated, LinkState, TerrainChunkReceived
from reborn_protocol.link3d.events import (encode_ghost_always, encode_net_string, encode_remote_command,
                                           encode_terrain_chunk_event)
from reborn_protocol.link3d.limits import (MAX_DATAGRAM_BYTES, MAX_TERRAIN_EVENTS_PER_PACKET,
                                           MAX_UNDECODABLE_RUN)
from reborn_protocol.link3d.objects import GameObjectState, section_bit, write_game_object_update
from reborn_protocol.link3d.packets import PT_DATA, write_header


# -- 1. GhostAlways payload shares the packet's previous-string buffer ------------------

def test_ghost_always_payload_shares_the_packet_previous_string_buffer():
    link = connected_link()
    ga, ns = event_id(link, "GhostAlwaysObjectEvent"), event_id(link, "NetStringEvent")
    go = object_id(link, "GameObject")
    p = BitWriter()
    write_game_object_update(p, GameObjectState(name="abcdef"), section_bit(1))
    ev1 = encode_ghost_always(7, go, p)
    ev2 = BitWriter()  # NetString: tag 4, pstring with prefix flag, keep 3, then "XY"
    ev2.bits(4, 5)
    ev2.flag(True)
    ev2.u8(3)
    ev2.string("XY")
    link.datagram_received(server_data_packet(1, 0, events=[(ga, ev1), (ns, ev2)]), 1.0)
    assert link.tags[4] == "abcXY"
    assert link.ghosts.get(7).state.name == "abcdef"


def test_widen_is_always_at_or_ahead_and_the_window_is_enforced():
    import pytest
    from reborn_protocol.link3d import DecodeError
    from reborn_protocol.link3d.events import GuaranteedReceiver
    rx = GuaranteedReceiver()
    rx.next_seq = 1
    assert rx.widen(1) == 1 and rx.widen(40) == 40 and rx.widen(100) == 100
    with pytest.raises(DecodeError):
        rx.widen(0)  # 127 ahead: outside the 126 window
    rx.next_seq = 200
    assert rx.widen(205 & 0x7F) == 205


def _chunk_link():
    link = connected_link()
    tb = object_id(link, "TerrainBlock")
    blk = BitWriter()
    blk.flag(False)
    link.datagram_received(server_data_packet(1, 0, ghosts=[(5, tb, blk)]), 0.1)
    link.drain_events()
    return link, event_id(link, "TerrainChunkEvent")


def _chunk_events(tc, first, last):
    from reborn_protocol.link3d.terrain import TerrainChunk, pack_chunk
    return [(tc, encode_terrain_chunk_event(i % 16, 0, 0, pack_chunk(TerrainChunk(heights=[i] * 256))))
            for i in range(first, last + 1)]


def _received(link):
    return [e.chunk.heights[0] for e in link.drain_events() if isinstance(e, TerrainChunkReceived)]


def test_events_1_to_125_arriving_before_event_0_are_held_then_delivered_in_order():
    link, tc = _chunk_link()
    evs = _chunk_events(tc, 0, 125)
    seq = 1
    for n in range(1, 126, 5):
        seq += 1
        link.datagram_received(server_data_packet(seq, 0, events=evs[n:n + 5], first_event_seq=n), 1.0 + seq)
    assert _received(link) == [] and link.stats.undecodable == 0
    seq += 1
    link.datagram_received(server_data_packet(seq, 0, events=evs[0:1], first_event_seq=0), 9.0)
    assert _received(link) == list(range(126))


def test_300_chunk_stream_with_every_third_packet_dropped_delivers_each_exactly_once():
    link, tc = _chunk_link()
    evs = _chunk_events(tc, 0, 299)
    blocks = [list(range(i, min(i + 5, 300))) for i in range(0, 300, 5)]
    fresh, lost, got, seq, tick = list(blocks), [], [], 1, 0
    while fresh or lost:
        tick += 1
        block = lost.pop(0) if lost and tick % 2 == 0 else (fresh.pop(0) if fresh else lost.pop(0))
        seq += 1
        if seq % 3 == 0:
            lost.append(block)   # the server learns the loss and will resend these events
            continue
        link.datagram_received(server_data_packet(seq & 0x1FF, 0, events=[evs[i] for i in block],
                                                  first_event_seq=block[0]), 1.0 + tick * 0.01)
        got += _received(link)
    assert sorted(got) == list(range(300)) and len(got) == 300 and link.stats.undecodable == 0
    assert got == sorted(got)


# -- 2. poll() frequency never sets the datagram rate -----------------------------------

def _full_window_link():
    link = connected_link()
    t = 1.0
    for s in range(1, 40):
        link.datagram_received(server_data_packet(s, 0, mask=0), t)
        t += 1.01
        link.poll(t)
    assert len(link._pk.in_flight) >= 30
    return link, t


def test_full_window_acks_are_paced_by_the_send_timer():
    link, t = _full_window_link()
    n = 0
    for _ in range(1000):
        t += 0.001
        n += len(link.poll(t))
    assert n <= 2  # about one keepalive in 1 s, never one per poll


@settings(deadline=500, max_examples=120, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.tuples(st.sampled_from(["data", "cmd", "poll"]), st.sampled_from([0.0, 0.001, 0.04, 0.6, 1.2, 5.0])),
                max_size=60), st.integers(2, 20))
def test_poll_at_one_instant_emits_at_most_once(ops, repeats):
    link = connected_link()
    t, seq = 1.0, 0
    for op, dt in ops:
        t += dt
        if op == "data":
            seq += 1
            link.datagram_received(server_data_packet(seq, 0, mask=0), t)
        elif op == "cmd":
            link.send_remote_command("x")
        else:
            link.poll(t)
    link.poll(t)
    assert [link.poll(t) for _ in range(repeats)] == [[]] * repeats


# -- 3. an undecodable event section is not acknowledged --------------------------------

def _two_net_strings(link, seq, first_event_seq=0, cut=0):
    ns = event_id(link, "NetStringEvent")
    pkt = server_data_packet(seq, 0, events=[(ns, encode_net_string(1, "a")),
                                             (ns, encode_net_string(3, "x" * 200))], first_event_seq=first_event_seq)
    return pkt[:-cut] if cut else pkt


def test_packet_with_broken_event_framing_is_not_acknowledged_and_resend_dedups():
    link = connected_link()
    link.datagram_received(_two_net_strings(link, 1, cut=60), 1.0)
    assert link.stats.undecodable == 1
    assert link._pk.recv_mask & 1 == 0          # the peer will see seq 1 as lost and resend
    assert link.tags[1] == "" and link._receiver.next_seq == 0   # nothing delivered from the broken packet
    link.datagram_received(_two_net_strings(link, 2), 1.5)   # the resend, new packet number
    assert link.tags[1] == "a" and link.tags[3] == "x" * 200
    assert link._receiver.next_seq == 2 and link._pk.recv_mask & 1 == 1
    assert link.stats.duplicates == 0


def test_sixteen_undecodable_packets_close_the_link_with_a_reason():
    link = connected_link()
    for s in range(1, MAX_UNDECODABLE_RUN + 1):
        assert link.state is LinkState.CONNECTED
        link.datagram_received(_two_net_strings(link, s, cut=60), 1.0 + s)
    assert link.state is LinkState.CLOSED
    (ev,) = [e for e in link.drain_events() if isinstance(e, Disconnected)]
    assert "undecodable" in ev.reason


def test_a_decodable_packet_resets_the_undecodable_run():
    link = connected_link()
    for s in range(1, MAX_UNDECODABLE_RUN):
        link.datagram_received(_two_net_strings(link, s, cut=60), 1.0 + s)
    link.datagram_received(_two_net_strings(link, MAX_UNDECODABLE_RUN), 30.0)
    link.datagram_received(_two_net_strings(link, MAX_UNDECODABLE_RUN + 1, cut=60), 31.0)
    assert link.state is LinkState.CONNECTED


def test_intact_framing_with_a_bad_payload_still_advances_the_sequence():
    """The reference stalls on such an event; holding the sequence would wedge every later one."""
    link = connected_link()
    ns = event_id(link, "NetStringEvent")
    bad = BitWriter()
    bad.bits(1, 3)  # a NetString payload far too short for its tag and string
    link.datagram_received(server_data_packet(1, 0, events=[(ns, bad), (ns, encode_net_string(5, "ok"))]), 1.0)
    assert link.stats.bad_events == 1 and link.stats.undecodable == 0
    assert link._receiver.next_seq == 2 and link.tags[5] == "ok"


# -- 4. GhostAlways on an existing index replaces ---------------------------------------

def test_ghost_always_on_an_existing_index_is_a_fresh_create():
    link = connected_link()
    ga, go = event_id(link, "GhostAlwaysObjectEvent"), object_id(link, "GameObject")
    p1, p2 = BitWriter(), BitWriter()
    write_game_object_update(p1, GameObjectState(name="old"), section_bit(1))
    write_game_object_update(p2, GameObjectState(), 0)
    link.datagram_received(server_data_packet(1, 0, events=[(ga, encode_ghost_always(3, go, p1))]), 1.0)
    link.datagram_received(server_data_packet(2, 0, events=[(ga, encode_ghost_always(3, go, p2))], first_event_seq=1), 1.1)
    created = [e for e in link.drain_events() if isinstance(e, GhostCreated)]
    assert len(created) == 2
    assert link.ghosts.get(3).state.name != "old" and link.ghosts.get(3).updates == 1


# -- 5. datagram and terrain caps -------------------------------------------------------

def test_datagram_cap_is_one_mtu():
    assert MAX_DATAGRAM_BYTES == 1500


def test_terrain_flood_in_one_datagram_is_a_counted_failure_and_cheap():
    link = connected_link()
    tc, tb = event_id(link, "TerrainChunkEvent"), object_id(link, "TerrainBlock")
    block = BitWriter()
    block.flag(False)
    link.datagram_received(server_data_packet(1, 0, ghosts=[(5, tb, block)]), 0.1)
    link.drain_events()
    w = BitWriter()
    write_header(w, 0, 2, link._pk.send_seq, PT_DATA, 1, 1)
    for _ in range(5):
        w.flag(False)
    n = 0
    while w.pos + 1 + 12 + 14 + 59 + 3 < MAX_DATAGRAM_BYTES * 8:
        w.flag(True)
        w.bits(tc, 12)
        w.bits(58, 14)
        w.bits(1, 4)
        w.bits(1, 4)
        w.u32(0)
        w.bits(1, 10)
        w.u8(0x78)
        n += 1
    w.flag(False)
    w.flag(False)
    w.flag(False)
    assert n > MAX_TERRAIN_EVENTS_PER_PACKET
    t0 = time.perf_counter()
    link.datagram_received(w.to_bytes(), 0.2)
    assert time.perf_counter() - t0 < 0.05
    assert link.stats.undecodable == 1 and link.stats.internal_errors == 0
    got = [e for e in link.drain_events() if isinstance(e, TerrainChunkReceived)]
    assert len(got) <= MAX_TERRAIN_EVENTS_PER_PACKET


# -- third-party 5.12 server session (scripted from the lab note) ------------------------
# Oracle: third-party/Graal_analysis/torque/live-512-third-party-session-2026-11-24.md (no mission
# phases, no RemoteCommandEvent in the class table, every object a GhostAlwaysObjectEvent, a Camera
# as control object, connect sequence 0); 3d-engine-dll-interface-and-events-2026-11-26.md:102
# (ConnectionMessageEvent = raw32, int3, int11); link.cpp:308-336 (control entry is read as the
# ghost's own class and needs the ghost to exist already).

def _third_party_link():
    from reborn_protocol.link3d import Link3D, oob
    link = Link3D("guest", connect_sequence=0)
    link.start(0.0)
    link.poll(0.0)
    link.datagram_received(oob.encode_challenge_response(0, (1, 2, 3, 4)), 0.01)
    link.poll(0.01)
    link.datagram_received(oob.encode_connect_accept(
        0, {0: "Sun", 1: "GameObject", 2: "Camera", 3: "Sky"},
        {0: "BigDataStartEvent", 1: "BigDataChunkEvent", 2: "ConnectionMessageEvent",
         3: "GhostAlwaysObjectEvent"}, 24), 0.02)
    link.poll(0.02)
    link.drain_events()
    return link


def test_camera_control_object_session_without_mission_phases():
    from reborn_protocol.link3d import CameraSelected, ConnectionMessage, ControlObject, FieldOfView
    from reborn_protocol.link3d.events import encode_connection_message
    from reborn_protocol.link3d.gamesection import read_client_game_section
    from reborn_protocol.link3d.packets import read_header
    from reborn_protocol.link3d import BitReader
    link = _third_party_link()
    assert link.state is LinkState.CONNECTED
    ga, cm = 3, 2
    sun = BitWriter()
    sun.flag(False)
    obj = BitWriter()
    write_game_object_update(obj, GameObjectState(name="lantern"), section_bit(1))
    cam = BitWriter()
    write_game_object_update(cam, GameObjectState(), section_bit(5))
    cam.flag(False)
    cam.flag(False)
    events = [(ga, encode_ghost_always(0, 0, sun)), (ga, encode_ghost_always(1, 1, obj)),
              (ga, encode_ghost_always(2, 2, cam)),
              (cm, encode_connection_message(0xDEADBEEF, 5, 1023)), (cm, encode_connection_message(7, 0, 0))]
    # connect_bit of sequence 0 is 0; ack 0.
    link.datagram_received(server_data_packet(1, 0, events=events), 1.0)
    evs = link.drain_events()
    assert [(e.raw, e.kind, e.value) for e in evs if isinstance(e, ConnectionMessage)] == [(0xDEADBEEF, 5, 1023), (7, 0, 0)]
    assert sorted((g, link.ghosts.get(g).class_name) for g in link.ghosts) == [(0, "Sun"), (1, "GameObject"), (2, "Camera")]
    # The control entry arrives once the Camera ghost exists.
    link.datagram_received(server_data_packet(2, 0, control=(2, GameObjectState(), section_bit(5)),
                                              camera_control=True, camera_index=2, fov=60), 1.1)
    evs = link.drain_events()
    assert [(e.index, e.class_name) for e in evs if isinstance(e, ControlObject)] == [(2, "Camera")]
    assert [e.index for e in evs if isinstance(e, CameraSelected)] == [2]
    assert [e.degrees for e in evs if isinstance(e, FieldOfView)] == [60]
    s = link.stats
    assert (s.malformed, s.malformed_body, s.bad_control, s.bad_events, s.undecodable, s.internal_errors) == (0,) * 6
    # The client answers with its control index (a Camera's own state flags follow).
    link.poll(2.5)
    out = [d for d in link.poll(3.6)] or [d for d in link.poll(4.7)]
    out = [d for d in out if read_header(BitReader(d)).ptype == PT_DATA]
    assert out
    r = BitReader(out[0])
    read_header(r)
    r.flag()
    r.flag()
    gs = read_client_game_section(r, GameObjectState(), camera_control=True)
    assert gs.control_index == 2


def test_control_entry_before_its_ghost_is_counted_not_fatal_to_later_packets():
    """link.cpp:308-336: an unknown ghost is logged and ignored; the link must stay usable."""
    from reborn_protocol.link3d import ControlObject
    link = _third_party_link()
    link.datagram_received(server_data_packet(1, 0, control=(9, GameObjectState(), 0)), 1.0)
    assert link.stats.bad_control == 1 and link.control_index == -1
    cam = BitWriter()
    write_game_object_update(cam, GameObjectState(), 0)
    cam.flag(False)
    cam.flag(False)
    link.datagram_received(server_data_packet(2, 0, events=[(3, encode_ghost_always(9, 2, cam))]), 1.1)
    link.datagram_received(server_data_packet(3, 0, control=(9, GameObjectState(), 0), camera_control=True), 1.2)
    assert [e.index for e in link.drain_events() if isinstance(e, ControlObject)] == [9]


def test_unknown_event_keeps_its_raw_payload():
    from reborn_protocol.link3d.events import UnknownEvent, read_event_payload
    from reborn_protocol.link3d import BitReader
    w = BitWriter()
    w.bits(0x2AB, 10)
    ev = read_event_payload(BitReader(w.to_bytes(), 10), 9, "SomethingNew", 10)
    assert isinstance(ev, UnknownEvent) and ev.bit_length == 10 and int.from_bytes(ev.payload, "little") == 0x2AB
