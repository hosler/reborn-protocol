"""Second re-review of the client role: camera named before its ghost exists, an unparseable game
section, and one datagram per poll instant when a ping is due."""
from link3d_support import connected_link, event_id, object_id, server_data_packet

from reborn_protocol.link3d import BitWriter, CameraSelected, LinkState, TerrainChunkReceived
from reborn_protocol.link3d.events import encode_ghost_always, encode_net_string
from reborn_protocol.link3d.objects import GameObjectState, section_bit, write_game_object_update
from reborn_protocol.link3d.packets import PT_DATA, write_header


def _camera_payload() -> BitWriter:
    cp = BitWriter()
    write_game_object_update(cp, GameObjectState(name="Cam"), section_bit(1))
    cp.flag(False)
    cp.flag(False)
    return cp


def test_camera_named_before_its_ghost_is_created_in_the_same_packet_resolves_without_a_stall():
    """The third-party server's shape: the game section names camera ghost N and the same packet
    creates N through a GhostAlwaysObjectEvent (link.cpp:346-353 logs and drops the rest of the packet
    in the reference; here the index is kept pending and the events are still delivered)."""
    link = connected_link()
    always, ns = event_id(link, "GhostAlwaysObjectEvent"), event_id(link, "NetStringEvent")
    cam = object_id(link, "Camera")
    link.datagram_received(server_data_packet(1, 0, camera_index=7, events=[
        (always, encode_ghost_always(7, cam, _camera_payload())),
        (ns, encode_net_string(1, "after"))]), 1.0)
    evs = link.drain_events()
    assert [e.index for e in evs if isinstance(e, CameraSelected)] == [7]
    assert link.camera_index == 7 and link.ghosts.get(7).class_name == "Camera"
    assert link.tags[1] == "after"                                   # the events of that packet arrived
    assert link._pk.recv_mask & 1 == 1                                # acknowledged
    link.datagram_received(server_data_packet(2, 0, events=[(ns, encode_net_string(2, "next"))],
                                              first_event_seq=2), 1.1)
    assert link.tags[2] == "next"                                     # no stall
    assert link.stats.malformed_body == link.stats.undecodable == link.stats.bad_control == 0


def test_camera_named_before_its_ghost_exists_resolves_in_a_later_packet():
    link = connected_link()
    always = event_id(link, "GhostAlwaysObjectEvent")
    link.datagram_received(server_data_packet(1, 0, camera_index=9), 1.0)
    assert not [e for e in link.drain_events() if isinstance(e, CameraSelected)]
    link.datagram_received(server_data_packet(2, 0, events=[
        (always, encode_ghost_always(9, object_id(link, "Camera"), _camera_payload()))]), 1.1)
    assert [e.index for e in link.drain_events() if isinstance(e, CameraSelected)] == [9]
    assert link.camera_index == 9


def _camera_data_for_game_object_packet(link, seq, ns_seq):
    w = BitWriter()
    write_header(w, 0, seq, 0, PT_DATA, 1, 1)
    w.flag(False)
    w.flag(False)
    w.flag(False)                       # no control section
    w.flag(True)
    w.bits(1, 12)                       # camera: ghost 1, which is a GameObject
    w.flag(True)                        # camera data follows: its layout depends on the ghost's class
    w.flag(False)                       # unguaranteed
    w.flag(True)
    w.flag(False)
    w.bits(ns_seq, 7)
    w.bits(event_id(link, "NetStringEvent"), 12)
    p = encode_net_string(1, "lost")
    w.bits(p.pos, 14)
    w.append(p)
    w.flag(False)
    w.flag(False)
    return w.to_bytes()


def _link_with_game_object_ghost():
    link = connected_link()
    p = BitWriter()
    write_game_object_update(p, GameObjectState(name="o"), section_bit(1))
    link.datagram_received(server_data_packet(1, 0, ghosts=[(1, object_id(link, "GameObject"), p)]), 1.0)
    link.drain_events()
    return link


def test_game_section_that_cannot_be_parsed_is_unacknowledged_and_delivers_nothing():
    link = _link_with_game_object_ghost()
    link.datagram_received(_camera_data_for_game_object_packet(link, 2, 0), 1.1)
    assert link.stats.undecodable == 1 and link.stats.malformed_body == 1
    assert link._pk.recv_mask & 1 == 0 and link.tags[1] == "" and link._receiver.next_seq == 0
    assert not [e for e in link.drain_events() if isinstance(e, CameraSelected)]
    # The resend of the same events in a well-formed packet is delivered: nothing is lost for good.
    link.datagram_received(server_data_packet(3, 0, events=[(event_id(link, "NetStringEvent"),
                                                              encode_net_string(1, "lost"))]), 1.2)
    assert link.tags[1] == "lost"


def test_truncated_game_section_is_unacknowledged():
    link = connected_link()
    w = BitWriter()
    write_header(w, 0, 1, 0, PT_DATA, 1, 1)
    w.flag(False)
    w.flag(False)
    w.flag(True)
    w.flag(True)
    w.u32(5)                            # control object entry cut off after the time
    link.datagram_received(w.to_bytes(), 1.0)
    assert link.stats.undecodable == 1 and link._pk.recv_mask & 1 == 0


def test_sixteen_unparseable_game_sections_in_a_row_close_the_link():
    link = _link_with_game_object_ghost()
    for i in range(16):
        link.datagram_received(_camera_data_for_game_object_packet(link, 2 + i, 0), 1.1 + i * 0.01)
    assert link.state is LinkState.CLOSED


def test_ping_and_data_packet_never_share_a_poll_instant():
    """Repro: with an unacknowledged data packet in flight, the 4.6 s ping used to leave the send
    timer alone, so the same poll() also returned a keep-alive data packet."""
    link = connected_link()
    t, worst = 0.02, 0
    while t < 20:
        t += 0.25
        out = link.poll(t)
        worst = max(worst, len(out))
        assert link.poll(t) == []          # the same instant never yields a second datagram
    assert worst <= 1
