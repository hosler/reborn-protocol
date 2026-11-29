"""Regression tests for the server-role review of the 3D link (items A to D).

A: client text is inflated with a streaming decompressor bounded to the client-text cap, in the
   modes a client may send only (0 and zlib), once per datagram, within a per-link budget.
B: scene specs are validated where the host hands them over; a writer exception never escapes poll().
C: the connect request digest is checked before any string is decoded.
D: both camera paths refuse and count a non-Camera ghost.
"""
import bz2
import statistics
import time
import zlib
from types import SimpleNamespace

import pytest
from link3d_server_support import ADDRESS, SECRET, Loopback, small_scene
from link3d_support import connected_link, object_id, server_data_packet
from test_link3d_review_m1b import _camera_payload, _link_with_game_object_ghost
from test_link3d_server_hostile import client_packet, established, send

from reborn_protocol.link3d import BitReader, BitWriter, CameraSelected, oob
from reborn_protocol.link3d.bigdata import BigDataReassembler, InflateBudget, inflate_bounded
from reborn_protocol.link3d.events import encode_bigdata_chunk, encode_bigdata_start, encode_ghost_always
from reborn_protocol.link3d.gamesection import read_server_game_section
from reborn_protocol.link3d.ghostmgr import GhostManager
from reborn_protocol.link3d.limits import CLIENT_TEXT_COMPRESSION, MAX_CLIENT_TEXT_INFLATED
from reborn_protocol.link3d.objects import (CameraState, GameObjectState, MovementData, section_bit,
                                            write_game_object_update)
from reborn_protocol.link3d.scene import SceneObject, SkySpec, SunSpec
from reborn_protocol.link3d.server_handshake import (challenge_digest, classify_oob, parse_connect_request,
                                                     time_bucket)
from reborn_protocol.link3d.server_link import TextReceived


def _messages(blob, kind, transfer, count=13):
    """``count`` (start, one chunk) pairs of a compressed text message (the blob fits one 191-byte chunk)."""
    evs = []
    for j in range(count):
        t = (transfer + j) & 0xFFFF
        evs += [("BigDataStartEvent", encode_bigdata_start(t, "", "events", "", len(blob), kind)),
                ("BigDataChunkEvent", encode_bigdata_chunk(t, blob))]
    return evs


# -- A ------------------------------------------------------------------------------------------

def test_client_text_accepts_only_none_and_zlib():
    assert CLIENT_TEXT_COMPRESSION == (0, 1)
    link = established().server
    bomb = bz2.compress(bytes(50_000_000), 9)
    assert len(bomb) < 200                                     # 81 bytes of bzip2: ~50 MB of work
    send(link, client_packet(link, events=_messages(bomb, 2, 10)))
    assert link.stats.text_refused == 13 and not link._big._transfers
    assert not [e for e in link.drain_events() if isinstance(e, TextReceived)]


def test_zlib_text_is_inflated_up_to_the_cap_and_never_past_it():
    assert inflate_bounded(1, zlib.compress(bytes(300_000), 9), MAX_CLIENT_TEXT_INFLATED) is None
    assert len(inflate_bounded(1, zlib.compress(bytes(200_000), 9), MAX_CLIENT_TEXT_INFLATED)) == 200_000
    # Streaming: the decompressor is not asked for more than cap + 1 bytes, whatever the input would give.
    assert inflate_bounded(1, zlib.compress(bytes(50_000_000), 9), 1000) is None
    assert inflate_bounded(2, bz2.compress(bytes(50_000_000), 9), 1000) is None


def test_one_inflate_per_datagram_and_the_rest_are_dropped_counted():
    link = established().server
    blob = zlib.compress(b"w x\n" * 40, 9)
    send(link, client_packet(link, events=_messages(blob, 1, 100)))
    got = [e for e in link.drain_events() if isinstance(e, TextReceived)]
    assert len(got) == 1 and link.stats.text_budget_dropped == 12


def test_inflate_budget_refills_over_time_and_drops_beyond_it():
    b = InflateBudget(rate=1000, burst=3000)
    b.begin_datagram(0.0)
    assert b.grant() == 3000 and b.grant() == 0           # once per datagram
    b.spend(3000)
    b.begin_datagram(0.5)
    assert b.grant() == 500                               # refilled at the rate
    b.spend(500)
    b.begin_datagram(0.5)
    assert b.grant() == 0 and b.refused == 2              # empty: refused, counted
    r = BigDataReassembler((0, 1), 100_000, InflateBudget(10, 10))
    r.budget.begin_datagram(0.0)
    blob = zlib.compress(bytes(100), 9)
    from reborn_protocol.link3d.events import BigDataChunkEvent, BigDataStartEvent
    r.start(BigDataStartEvent(1, "", "events", "", len(blob), 1))
    assert r.chunk(BigDataChunkEvent(1, blob)) is None and r.budget_dropped == 1   # 100 bytes > the 10-byte allowance


def test_sustained_inflate_flood_is_cut_by_the_per_link_budget():
    link = established().server
    blob = zlib.compress(bytes(150_000), 9)
    assert len(blob) <= 191
    t = link._last_heard
    for k in range(40):                                    # 40 datagrams in 0.4 s, 150 kB inflated each
        t += 0.01
        link.datagram_received(client_packet(link, events=_messages(blob, 1, 200 + 13 * k, 1)), t)
    assert link.stats.text_budget_dropped >= 30
    assert len([e for e in link.drain_events() if isinstance(e, TextReceived)]) <= 4


@pytest.mark.parametrize("name,blob,pairs", [
    ("truncated zlib bombs", zlib.compress(bytes(50_000_000), 9)[:191], 13),
    ("under the cap", zlib.compress(bytes(150_000), 9), 13),
    ("bzip2", bz2.compress(bytes(50_000_000), 9), 13)])
def test_worst_case_datagram_costs_under_5_ms(name, blob, pairs):
    """Measured before the fix: 187 ms per datagram (13 bzip2 bombs of 81 bytes)."""
    link = established().server
    assert len(blob) <= 191
    cost, t = [], link._last_heard
    for k in range(20):
        t += 2.0                                           # the budget refills between datagrams
        p = client_packet(link, events=_messages(blob, 1 if name != "bzip2" else 2, 300 + 13 * k, pairs))
        t0 = time.perf_counter()
        link.datagram_received(p, t)
        cost.append(time.perf_counter() - t0)
    assert statistics.median(cost) < 0.005, (name, statistics.median(cost))


def test_plain_and_zlib_text_still_arrive_and_the_client_role_still_reads_bzip2():
    link = established().server
    send(link, client_packet(link, events=[
        ("BigDataStartEvent", encode_bigdata_start(1, "", "events", "", 3, 0)),
        ("BigDataChunkEvent", encode_bigdata_chunk(1, b"w x"))]))
    send(link, client_packet(link, events=_messages(zlib.compress(b"s a=b"), 1, 9, 1)))
    assert [e.data for e in link.drain_events() if isinstance(e, TextReceived)] == [b"w x", b"s a=b"]
    r = BigDataReassembler()                               # the client role: the server's own modes
    blob = bz2.compress(b"hello")
    from reborn_protocol.link3d.events import BigDataChunkEvent, BigDataStartEvent
    r.start(BigDataStartEvent(1, "", "events", "", len(blob), 2))
    assert r.chunk(BigDataChunkEvent(1, blob)).data == b"hello"


# -- B ------------------------------------------------------------------------------------------

def test_wrong_length_specs_are_refused_at_set_scene_not_inside_poll():
    for bad in (SkySpec(options=(1, 0)), SkySpec(fog_color=(1, 2)), SkySpec(solid_color=(1, 2, 3, 4)),
                SunSpec(color=(1.0, 1.0, 1.0)), SunSpec(direction=(0, 1)), SunSpec(ambient=(1,) * 5),
                SunSpec(color=(0.0, 0.0, 0.0, float("nan"))), SkySpec(visible_distance=float("inf")),
                SkySpec(options=(1, 0, 0.5))):
        sc = small_scene(terrain=False)
        if isinstance(bad, SunSpec):
            sc.sun = bad
        else:
            sc.sky = bad
        lb = Loopback(seed=1, scene=None)
        lb.run(3.0, until=lambda: lb.server is not None)
        link = lb.server
        with pytest.raises(ValueError):
            link.set_scene(sc, lb.now)
        lb.run(2.0)                                         # poll() keeps working
        assert link.stats.internal_errors == 0


def test_a_scene_given_to_the_constructor_is_validated_too():
    sc = small_scene(terrain=False)
    sc.sky = SkySpec(options=(1, 0))
    lb = Loopback(seed=1, scene=sc)
    with pytest.raises(ValueError):
        lb.run(3.0)


@pytest.mark.parametrize("bad", [
    SceneObject("o", position=(0.0, 0.0)), SceneObject("o", axis=(0, 0, 1, 1)), SceneObject("o", scale=(1,)),
    SceneObject("o", nick_color=(1, 2, 3)), SceneObject("o", angle=float("nan")),
    SceneObject("o", position=(0.0, float("inf"), 0.0)), SceneObject("o", name=5),
    SceneObject([1], name="unhashable key"), SceneObject("o", flags="x")])
def test_malformed_objects_are_refused_by_upsert_object(bad):
    link = established().server
    n = link.ghost_count
    with pytest.raises(ValueError):
        link.upsert_object(bad)
    assert link.ghost_count == n


def test_a_writer_that_raises_is_a_counted_failure_and_never_marks_the_ghost_delivered():
    class Boom:
        class_name = "Sun"

        def full_mask(self):
            return 1

        def write(self, w, mask):
            raise IndexError("short tuple")

    gm = GhostManager({"Sun": 6})
    idx = gm.add(("sun",), Boom())
    w = BitWriter()
    gm.write(w, 1)                                          # must not raise
    assert gm.write_errors == 1 and idx is not None
    assert not gm.is_created(("sun",)) and gm.slots_in_use() == 0
    gm.notify(1, True)                                      # even a delivered report finds nothing to mark
    assert not gm.is_created(("sun",))


def test_server_poll_survives_a_scene_object_whose_writer_raises(monkeypatch):
    lb = Loopback(seed=1, scene=small_scene(terrain=False))

    def boom(*a, **k):
        raise IndexError("short tuple")
    import reborn_protocol.link3d.server_link as sl
    monkeypatch.setattr(sl, "write_sun_update", boom)
    sc = small_scene(terrain=False)
    sc.sun = SunSpec()
    lb.scene = sc
    lb.run(5.0)
    assert lb.server is not None and lb.server.stats.internal_errors == 0


# -- C ------------------------------------------------------------------------------------------

def test_connect_request_digest_is_checked_before_any_string_is_decoded(monkeypatch):
    calls = []
    real = oob.decode_oob
    monkeypatch.setattr(oob, "decode_oob", lambda d: calls.append(1) or real(d))
    good = challenge_digest(SECRET, ADDRESS, time_bucket(100.0))
    req = oob.encode_connect_request(7, good, oob.GAME_STRING, 24, "pw", ["acct"])
    forged = oob.encode_connect_request(7, (1, 2, 3, 4), oob.GAME_STRING, 24, "pw", ["acct"])
    assert parse_connect_request(forged, SECRET, ADDRESS, time_bucket(100.0)) is None and not calls
    assert parse_connect_request(req, SECRET, ADDRESS, time_bucket(100.0)).request is not None and calls
    assert classify_oob(req) == oob.CONNECT_REQUEST and classify_oob(b"") is None


# -- D ------------------------------------------------------------------------------------------

def test_an_existing_non_camera_ghost_named_as_camera_without_data_is_refused_and_counted():
    link = _link_with_game_object_ghost()
    link.datagram_received(server_data_packet(2, 0, camera_index=1), 1.1)
    assert not [e for e in link.drain_events() if isinstance(e, CameraSelected)]
    assert link.camera_index != 1 and link.stats.bad_control == 1


def test_a_pending_camera_index_resolving_to_a_non_camera_is_refused_and_counted_the_same():
    link = connected_link()
    link.datagram_received(server_data_packet(1, 0, camera_index=5), 1.0)
    p = BitWriter()
    write_game_object_update(p, GameObjectState(name="o"), section_bit(1))
    link.datagram_received(server_data_packet(2, 0, ghosts=[(5, object_id(link, "GameObject"), p)]), 1.1)
    assert not [e for e in link.drain_events() if isinstance(e, CameraSelected)]
    assert link.camera_index != 5 and link.stats.bad_control == 1


def test_camera_data_is_parsed_against_the_existing_ghosts_state():
    """Section 7 data follows only while the state has a movement object: the bits after it (the
    field of view) show whether the parse used the existing ghost."""
    state = CameraState(object=GameObjectState(name="Cam", movetype="rigid", has_movement=True,
                                               has_movement_data=True, movement=MovementData(position=(1.0, 2.0, 3.0))))
    w = BitWriter()
    w.flag(True)
    w.flag(False)                                           # no control
    w.flag(True)
    w.bits(7, 12)
    w.flag(True)                                            # camera data
    write_game_object_update(w, state.object, section_bit(7))
    w.flag(False)
    w.flag(False)
    w.flag(True)
    w.bits(60, 8)                                           # fov
    data = w.to_bytes()
    ghost = SimpleNamespace(class_name="Camera", state=state)
    table = SimpleNamespace(get=lambda i: ghost if i == 7 else None)
    gs = read_server_game_section(BitReader(data), table)
    assert gs.fov == 60 and gs.camera_state is not None and not gs.camera_wrong_class and not gs.aborted
    assert gs.camera_state.object.movement.position == (1.0, 2.0, 3.0)


# -- E: the ghosting handshake of a third-party server -------------------------------------------

from link3d_support import vec  # noqa: E402
from reborn_protocol.link3d import ConnectionMessage, Link3D  # noqa: E402
from reborn_protocol.link3d.events import (MSG_GHOST_ALWAYS_DONE, MSG_GHOST_ALWAYS_STARTING,  # noqa: E402
                                           MSG_READY_FOR_NORMAL_GHOSTS, encode_connection_message,
                                           read_event_list_header)
from reborn_protocol.link3d.gamesection import read_client_game_section  # noqa: E402
from reborn_protocol.link3d.packets import PT_DATA, read_header  # noqa: E402

FOUR_EVENTS = {0: "ConnectionMessageEvent", 1: "GhostAlwaysObjectEvent", 2: "RemoteCommandEvent", 3: "NetStringEvent"}
FEW_OBJECTS = {0: "Camera", 1: "GameObject"}


def _linked(event_classes=None, **kw):
    """A client through the handshake against an accept with a four-event class table (the shape of
    a third-party server whose table has no BigData, terrain or reload events)."""
    link = Link3D("guest", password="pw", **kw)
    link.start(0.0)
    link.poll(0.0)
    link.datagram_received(vec("challenge_response_digest_00_0f"), 0.01)
    link.poll(0.01)
    link.datagram_received(oob.encode_connect_accept(0x400, FEW_OBJECTS, event_classes or FOUR_EVENTS, 24), 0.02)
    link.poll(0.02)
    link.drain_events()
    return link


def _ghost(idx, name):
    p = BitWriter()
    write_game_object_update(p, GameObjectState(name=name), section_bit(1))
    return (1, encode_ghost_always(idx, 1, p))


class _Receiver:
    @staticmethod
    def widen(v):
        return v


def _sent_messages(datagram):
    """The (sequence, message, ghost count) of every ConnectionMessageEvent in a client data datagram."""
    r = BitReader(datagram)
    h = read_header(r)
    if h.ptype != PT_DATA:
        return h, []
    r.flag()
    r.flag()
    read_client_game_section(r, GameObjectState())
    out = []
    for guaranteed in (False, True):
        prev = -2
        while r.flag():
            seq, cid, length = read_event_list_header(r, guaranteed, prev, _Receiver)
            sub = r.window(length)
            if FOUR_EVENTS[cid] == "ConnectionMessageEvent":
                out.append((sub.u32(), sub.bits(3), sub.bits(11)))
            r.adopt(sub)
            if guaranteed:
                prev = seq
    return h, out


def _poll_all(link, t0, seconds, step=0.05):
    sent, t = [], t0
    while t < t0 + seconds:
        t += step
        sent += [(t, d) for d in link.poll(t)]
    return sent


def _third_party_burst(link):
    cm = 0
    evs = [(cm, encode_connection_message(9, MSG_GHOST_ALWAYS_STARTING, 3)), _ghost(2, "a"), _ghost(3, "b"),
           _ghost(4, "c"), (cm, encode_connection_message(9, MSG_GHOST_ALWAYS_DONE, 3))]
    link.datagram_received(server_data_packet(1, 0, events=evs), 1.0)


def test_done_is_answered_with_ready_carrying_the_same_sequence_exactly_once():
    link = _linked()
    _third_party_burst(link)
    got = [e for e in link.drain_events() if isinstance(e, ConnectionMessage)]
    assert [(e.sequence, e.message, e.ghost_count) for e in got] == [(9, MSG_GHOST_ALWAYS_STARTING, 3),
                                                                      (9, MSG_GHOST_ALWAYS_DONE, 3)]
    assert (got[1].raw, got[1].kind, got[1].value) == (9, 0, 3)           # the raw fields are kept
    assert all(link.ghosts.get(i) is not None for i in (2, 3, 4))      # the ghost events between them arrived
    sent = _poll_all(link, 1.0, 0.4)
    msgs = [m for _, d in sent for m in _sent_messages(d)[1]]
    assert msgs == [(9, MSG_READY_FOR_NORMAL_GHOSTS, 0)]
    # The server acknowledges the packet that carried it; a repeated "done" of the same sequence is not answered again.
    seq = max(_sent_messages(d)[0].seq for _, d in sent)
    link.datagram_received(server_data_packet(2, seq, events=[(0, encode_connection_message(9, MSG_GHOST_ALWAYS_DONE, 3))],
                                              first_event_seq=5), 1.5)
    later = _poll_all(link, 1.5, 3.0)
    assert [m for _, d in later for m in _sent_messages(d)[1]] == []
    # A done of a new sequence is answered.
    link.datagram_received(server_data_packet(3, seq, events=[(0, encode_connection_message(10, MSG_GHOST_ALWAYS_DONE, 0))],
                                              first_event_seq=6), 5.0)
    assert [m for _, d in _poll_all(link, 5.0, 0.4) for m in _sent_messages(d)[1]] == [(10, MSG_READY_FOR_NORMAL_GHOSTS, 0)]


def test_a_lost_ready_is_resent_with_the_same_sequence():
    link = _linked()
    _third_party_burst(link)
    first = _poll_all(link, 1.0, 0.4)
    seq = max(_sent_messages(d)[0].seq for _, d in first)
    assert [m for _, d in first for m in _sent_messages(d)[1]] == [(9, MSG_READY_FOR_NORMAL_GHOSTS, 0)]
    link.datagram_received(server_data_packet(2, seq, mask=0x00), 1.5)    # the server reports that packet lost
    again = _poll_all(link, 1.5, 1.0)
    assert [m for _, d in again for m in _sent_messages(d)[1]] == [(9, MSG_READY_FOR_NORMAL_GHOSTS, 0)]
    seq2 = max(_sent_messages(d)[0].seq for _, d in again)
    link.datagram_received(server_data_packet(3, seq2, mask=0x03), 3.0)   # the last two packets delivered: nothing more goes out
    assert [m for _, d in _poll_all(link, 3.0, 3.0) for m in _sent_messages(d)[1]] == []


def test_no_answer_when_disabled_or_when_the_class_table_lacks_the_event():
    off = _linked(answer_connection_messages=False)
    _third_party_burst(off)
    assert not [m for _, d in _poll_all(off, 1.0, 0.5) for m in _sent_messages(d)[1]]
    assert [e.message for e in off.drain_events() if isinstance(e, ConnectionMessage)] == [3, 0]
    no_table = _linked(event_classes={0: "NetStringEvent", 1: "GhostAlwaysObjectEvent", 2: "RemoteCommandEvent"})
    no_table.datagram_received(server_data_packet(1, 0, events=[_ghost(2, "a")]), 1.0)
    assert no_table.stats.unsendable == 0 and not no_table._sender.pending


def test_connection_message_encoder_round_trips_and_checks_its_fields():
    w = encode_connection_message(0xDEADBEEF, 1, 2047)
    r = BitReader(w.to_bytes())
    assert (r.u32(), r.bits(3), r.bits(11)) == (0xDEADBEEF, 1, 2047)
    for bad in ((1, 8, 0), (1, 0, 2048), (1, -1, 0)):
        with pytest.raises(ValueError):
            encode_connection_message(*bad)
