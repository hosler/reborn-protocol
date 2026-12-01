"""Link3D's public setters for the client's own control object (chat, nickname, transform, Camera transform).

Reference: the client's game section is ``writeClientGameSection`` in the 3D engine reproduction's
link.cpp (src/link.cpp:636-690 of its engine directory) -- a GameObject control object
sends sections 3, 5, 13 once (shape, transform, flags) and an empty update afterwards; a Camera control object
sends sections 5 and 13 (flags 0) then the camera mode and follow flags. Chat (9) and nickname (12) are
sections of the same GameObject update; our ServerLink reads them (server_link.py _CLIENT_SECTIONS).
"""
import math

import pytest
from link3d_server_support import Loopback
from link3d_support import connected_link, vec

from reborn_protocol.link3d.bitstream import BitReader
from reborn_protocol.link3d.gamesection import read_client_game_section
from reborn_protocol.link3d.limits import MAX_CHAT_BYTES, MAX_COORDINATE, MAX_NICKNAME_BYTES
from reborn_protocol.link3d.objects import GameObjectState, section_bit
from reborn_protocol.link3d.packets import read_header
from reborn_protocol.link3d.server_link import ClientCameraUpdate, ClientUpdate

CHAT, NICK, TRANSFORM = section_bit(9), section_bit(12), section_bit(5)


def _own_link():
    link = connected_link()
    for n in ("server_seq1_142B_phase1_and_ghosts", "server_seq2_28B_phase2", "server_seq3_13B_control_object"):
        link.datagram_received(vec(n), 1.0)
    link.poll(1.0)
    return link


def _read(raw, camera=False):
    r = BitReader(raw)
    read_header(r)
    r.flag()
    r.flag()
    own = GameObjectState()
    return read_client_game_section(r, own, camera_control=camera), own


def _connected(lb, **_):
    lb.run(60.0, until=lambda: lb.client.login_step == 6 and lb.server is not None
           and lb.server.control_state.name == "DELIVERED")
    assert lb.client.login_step == 6
    lb.run(2.0)
    lb.client_events.clear()
    lb.server_events.clear()


def _client_sections(lb, start):
    """Own-update section masks of the client's data packets sent from index ``start`` of the c2s log."""
    out = []
    for d in lb.c2s.log[start:]:
        if d[:1] and d[0] & 1:
            try:
                cg, _ = _read(d)
            except Exception:
                continue
            out.append(cg.own_sections)
    return out


def test_set_chat_is_sent_and_then_stops_once_acknowledged():
    lb = Loopback(seed=5)
    _connected(lb)
    mark = len(lb.c2s.log)
    assert lb.client.set_chat("hello \x07there\x00")
    lb.run(10, until=lambda: any(isinstance(e, ClientUpdate) and e.sections & CHAT for e in lb.server_events))
    ups = [e for e in lb.server_events if isinstance(e, ClientUpdate) and e.sections & CHAT]
    assert ups and ups[0].player.chat == "hello there"          # control characters dropped, not turned into '?'
    lb.run(5.0)
    mark2 = len(lb.c2s.log)
    lb.run(5.0)
    assert not any((s or 0) & CHAT for s in _client_sections(lb, mark2))   # acknowledged: not sent again
    assert any((s or 0) & CHAT for s in _client_sections(lb, mark))
    assert lb.client.set_chat("hello there")                    # unchanged text: nothing new goes out
    mark3 = len(lb.c2s.log)
    lb.run(3.0)
    assert not any((s or 0) & CHAT for s in _client_sections(lb, mark3))


def test_set_chat_repeats_while_packets_are_lost_and_a_new_line_replaces_the_pending_one():
    lb = Loopback(seed=6)
    _connected(lb)
    lb.c2s.loss = 1.0
    mark = len(lb.c2s.log)
    assert lb.client.set_chat("first")
    lb.run(3.0)
    assert sum(1 for s in _client_sections(lb, mark) if (s or 0) & CHAT) >= 2        # resent every packet
    assert lb.client.set_chat("second")
    lb.c2s.loss = 0.0
    lb.run(10, until=lambda: any(isinstance(e, ClientUpdate) and e.sections & CHAT for e in lb.server_events))
    chats = [e.player.chat for e in lb.server_events if isinstance(e, ClientUpdate) and e.sections & CHAT]
    assert chats[-1] == "second" and "first" not in chats
    assert lb.server.player.chat == "second"


def test_set_chat_clears_with_an_empty_line_and_is_capped():
    lb = Loopback(seed=7)
    _connected(lb)
    assert lb.client.set_chat("x" * 5000)
    lb.run(10, until=lambda: lb.server.player.chat != "")
    assert lb.server.player.chat == "x" * MAX_CHAT_BYTES
    assert lb.client.set_chat("")
    lb.run(10, until=lambda: lb.server.player.chat == "")
    assert lb.server.player.chat == ""


@pytest.mark.parametrize("bad", [None, 5, b"bytes", ["a"]])
def test_set_chat_refuses_non_text(bad):
    link = _own_link()
    assert link.set_chat(bad) is False


def test_set_chat_refuses_without_a_control_object():
    assert connected_link().set_chat("hi") is False


def test_set_chat_wire_fixed_vector_section_9_with_the_transform_pair():
    link = _own_link()
    link.set_chat("hi")
    out = link.poll(1.1)
    assert len(out) == 1
    cg, own = _read(out[0])
    assert cg.own_sections == CHAT and own.chat == "hi"


def test_set_nickname_and_color_round_trip_and_hostile_values():
    lb = Loopback(seed=8)
    _connected(lb)
    assert lb.client.set_nickname("Tess\x1b" + "n" * 100, (1, 2, 3, 999))
    lb.run(10, until=lambda: any(isinstance(e, ClientUpdate) and e.sections & NICK for e in lb.server_events))
    up = [e for e in lb.server_events if isinstance(e, ClientUpdate) and e.sections & NICK][0]
    assert up.player.nickname == ("Tess" + "n" * 100)[:MAX_NICKNAME_BYTES]
    assert up.player.nick_color == (1, 2, 3, 255)
    link = _own_link()
    assert link.set_nickname(None) is False
    assert link.set_nickname("a", (1, 2, 3)) is False
    assert link.set_nickname("a", (1, 2, 3, True)) is False
    assert link.set_nickname("a", 7) is False


def test_set_transform_round_trip_and_hostile_values():
    lb = Loopback(seed=9)
    _connected(lb)
    assert lb.client.set_transform((3.0, 4.0, 5.0), (0.0, 0.0, 1.0), 0.75)
    lb.run(10, until=lambda: any(isinstance(e, ClientUpdate) and e.sections & TRANSFORM for e in lb.server_events))
    p = lb.server.player
    assert p.position == (3.0, 4.0, 5.0) and p.axis == (0.0, 0.0, 1.0) and p.angle == 0.75
    link = _own_link()
    before = link.ghosts[link.control_index].state.position
    nan, inf = float("nan"), float("inf")
    for pos, ax, ang in (((nan, 0, 0), (0, 0, 1), 0.0), ((0, 0, inf), (0, 0, 1), 0.0), ((0, 0, 0), (0, nan, 1), 0.0),
                         ((0, 0, 0), (0, 0, 1), nan), ((0, 0), (0, 0, 1), 0.0), ((0, 0, 0), None, 0.0),
                         (("a", 0, 0), (0, 0, 1), 0.0), ((True, 0, 0), (0, 0, 1), 0.0)):
        assert link.set_transform(pos, ax, ang) is False
    assert link.ghosts[link.control_index].state.position == before
    assert link.set_position((1e30, -1e30, 0.0))
    assert link.ghosts[link.control_index].state.position == (MAX_COORDINATE, -MAX_COORDINATE, 0.0)
    assert link.set_transform((0, 0, 0), (0, 0, 0), 5.0)           # zero axis -> the server's default axis
    st = link.ghosts[link.control_index].state
    assert st.axis == (0.0, 0.0, 1.0) and st.angle == 0.0


def test_set_camera_transform_round_trip_through_the_server_link():
    lb = Loopback(seed=10, server_kw=dict(accept_camera_reports=True))
    _connected(lb)
    cam = lb.client.camera_index
    assert lb.client.ghosts[cam].class_name == "Camera"
    assert lb.client.set_camera_transform((1.0, 2.0, 3.0), (0.0, 1.0, 0.0), 0.5) is False   # control is the player
    lb.client.control_index = cam                                  # the server made the Camera the control object
    assert lb.client.set_camera_transform((1.0, 2.0, 3.0), (0.0, 1.0, 0.0), 0.5)
    lb.run(10, until=lambda: any(isinstance(e, ClientCameraUpdate) for e in lb.server_events))
    ups = [e for e in lb.server_events if isinstance(e, ClientCameraUpdate)]
    assert ups[0].position == (1.0, 2.0, 3.0) and ups[0].axis == (0.0, 1.0, 0.0) and ups[0].angle == 0.5
    assert ups[0].sections & TRANSFORM
    assert lb.server.stats.bad_control_index == 0 and lb.server.stats.undecodable == 0
    # events written after the camera trailer still frame: a command sent now arrives
    lb.client.send_remote_command("Ping", "x")
    lb.run(10)
    assert lb.server.stats.malformed_body == 0
    # acknowledged: no further camera updates until it changes
    lb.run(3.0)
    n = len([e for e in lb.server_events if isinstance(e, ClientCameraUpdate)])
    lb.run(3.0)
    assert len([e for e in lb.server_events if isinstance(e, ClientCameraUpdate)]) == n
    assert lb.client.set_camera_transform((9.0, 8.0, 7.0), (1.0, 0.0, 0.0), 1.0)
    lb.run(10, until=lambda: any(isinstance(e, ClientCameraUpdate) and e.position == (9.0, 8.0, 7.0)
                                 for e in lb.server_events))


def test_camera_reports_are_a_wrong_control_index_unless_the_host_enables_them():
    lb = Loopback(seed=11)
    _connected(lb)
    lb.client.control_index = lb.client.camera_index
    assert lb.client.set_camera_transform((1.0, 2.0, 3.0), (0.0, 1.0, 0.0), 0.5)
    lb.run(5.0)
    assert not any(isinstance(e, ClientCameraUpdate) for e in lb.server_events)
    assert lb.server.stats.bad_control_index >= 1


def test_set_camera_transform_hostile_values():
    lb = Loopback(seed=12, server_kw=dict(accept_camera_reports=True))
    _connected(lb)
    lb.client.control_index = lb.client.camera_index
    nan = float("nan")
    for args in (((nan, 0, 0), (0, 0, 1), 0.0), ((0, 0, 0), (0, 0, math.inf), 0.0), ((0, 0, 0), (0, 0, 1), -math.inf),
                 ((0, 0, 0), (0, 0, 1), True), ((0, 0), (0, 0, 1), 0.0), (None, (0, 0, 1), 0.0), (("x", 0, 0), (0, 0, 1), 0.0)):
        assert lb.client.set_camera_transform(*args) is False
    lb.run(3.0)
    assert not any(isinstance(e, ClientCameraUpdate) for e in lb.server_events)
    assert lb.client.set_camera_transform((1e30, 0.0, 0.0), (0.0, 0.0, 1.0), 1e30)
    lb.run(10, until=lambda: any(isinstance(e, ClientCameraUpdate) for e in lb.server_events))
    u = [e for e in lb.server_events if isinstance(e, ClientCameraUpdate)][0]
    assert u.position == (MAX_COORDINATE, 0.0, 0.0) and abs(u.angle) <= 1e3 and lb.server.stats.bad_position == 0


# -- field of view ------------------------------------------------------------------------------

def _fov_of(raw, camera=False):
    cg, _ = _read(raw, camera)
    return cg.fov


def _fovs(lb, start):
    """The field of view (or None) of each data packet the client sent from index ``start`` of the c2s log."""
    out = []
    for d in lb.c2s.log[start:]:
        if d[:1] and d[0] & 1:
            try:
                out.append(_fov_of(d))
            except Exception:
                continue
    return out


def test_set_field_of_view_is_validated_rounded_and_clamped():
    link = _own_link()
    for bad in (None, "90", float("nan"), float("inf"), True, [90], b"9"):
        assert link.set_field_of_view(bad) is False
    assert link._fov is None
    for given, wire in ((90, 90), (89.6, 90), (0, 1), (-5, 1), (1e9, 179), (180, 179), (179, 179), (1, 1)):
        link2 = _own_link()
        assert link2.set_field_of_view(given) is True
        out = link2.poll(1.1)
        assert len(out) == 1 and _fov_of(out[0]) == wire


def test_without_a_field_of_view_the_game_section_bytes_are_unchanged():
    """No value set: the flag is 0, as it always was (the recorded vectors keep passing in test_link3d_vectors)."""
    a, b = _own_link(), _own_link()
    a.set_chat("hi")
    b.set_chat("hi")
    b.set_field_of_view(70)
    b._fov = None                                       # set, then forgotten: the same bytes as never set
    b._own_pending.pop(1 << 40, None)
    out_a, out_b = a.poll(1.1), b.poll(1.1)
    assert len(out_a) == 1 and out_a == out_b and _fov_of(out_a[0]) is None


def test_field_of_view_round_trips_through_the_server_link_and_stops_when_acknowledged():
    lb = Loopback(seed=12)
    _connected(lb)
    assert lb.server.client_field_of_view == 0
    mark = len(lb.c2s.log)
    assert lb.client.set_field_of_view(75.4)
    lb.run(10, until=lambda: lb.server.client_field_of_view == 75)
    assert lb.server.client_field_of_view == 75
    lb.run(5.0)
    mark2 = len(lb.c2s.log)
    lb.run(3.0)
    assert not any(f is not None for f in _fovs(lb, mark2))    # acknowledged: not resent
    assert any(f is not None for f in _fovs(lb, mark))
    assert lb.client.set_field_of_view(75)                               # unchanged: nothing goes out
    mark3 = len(lb.c2s.log)
    lb.run(3.0)
    assert not any(f is not None for f in _fovs(lb, mark3))
    assert lb.client.set_field_of_view(1000)
    lb.run(10, until=lambda: lb.server.client_field_of_view == 179)
    assert lb.server.client_field_of_view == 179


def test_field_of_view_repeats_while_packets_are_lost():
    lb = Loopback(seed=13)
    _connected(lb)
    lb.c2s.loss = 1.0
    mark = len(lb.c2s.log)
    assert lb.client.set_field_of_view(60)
    lb.run(3.0)
    assert sum(1 for f in _fovs(lb, mark) if f == 60) >= 2
    lb.c2s.loss = 0.0
    lb.run(10, until=lambda: lb.server.client_field_of_view == 60)
    assert lb.server.client_field_of_view == 60


def test_field_of_view_before_the_control_object_is_sent_and_kept_across_a_control_change():
    link = connected_link()
    assert link.set_field_of_view(100)
    out = link.poll(1.1)
    assert out and _fov_of(out[0]) == 100
    link = _own_link()
    link.set_field_of_view(55)
    link.control_index = -1
    assert link._fov == 55
