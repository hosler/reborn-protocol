"""The client is untrusted: truncated, oversized, replayed and random datagrams never raise or loop,
every cap holds and is counted, and seeded fuzzers are shown (by coverage counters) to reach the
deep parsers. Deadlines on every wait; no sockets, no sleeping."""
import random
import time
import zlib

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from link3d_server_support import ADDRESS, SECRET, Loopback, small_scene

from reborn_protocol.link3d import BitReader, BitWriter, oob
from reborn_protocol.link3d.events import (encode_bigdata_chunk, encode_bigdata_start, encode_ghost_always,
                                           encode_net_string, encode_remote_command, encode_terrain_chunk_event,
                                           encode_terrain_request)
from reborn_protocol.link3d.gamesection import write_client_game_section
from reborn_protocol.link3d.limits import (MAX_CLIENT_EVENTS_PER_PACKET, MAX_CLIENT_TEXT_BYTES, MAX_DATAGRAM_BYTES,
                                           MAX_HELD_EVENTS, MAX_SERVER_DATAGRAM_BYTES)
from reborn_protocol.link3d.objects import GameObjectState, section_bit
from reborn_protocol.link3d.packets import PT_DATA, PT_PING, write_header
from reborn_protocol.link3d.scene import SceneObject
from reborn_protocol.link3d.server_handshake import (EVENT_IDS, challenge_response, parse_connect_request,
                                                     prevalidate_oob)
from reborn_protocol.link3d.server_link import ClientUpdate, ServerLink, ServerLinkState, TextReceived

DEADLINE_S = 20.0


def established(seed=1):
    """A loopback run to the delivered control object, then its link and a copy of the client's datagrams."""
    lb = Loopback(seed=seed)
    lb.run(60, until=lambda: lb.server is not None and lb.server.control_state.name == "DELIVERED")
    lb.run(2.0)
    lb.server.drain_events()
    return lb


def client_packet(link, *, events=(), unguaranteed=(), seq=None, ptype=PT_DATA, position=(0.0, 0.0, 0.0),
                  control_index=None, own=None, own_sections=0, first_event_seq=None, ack=None, connect_bit=None):
    """A client data packet with fresh sequence number: ``events`` are (class name, payload) guaranteed events."""
    pk = link._pk
    seq = pk.last_recv + 1 if seq is None else seq
    w = BitWriter()
    write_header(w, link.connect_sequence & 1 if connect_bit is None else connect_bit, seq,
                 pk.highest_acked if ack is None else ack, ptype, 1, 1)
    w.flag(False)
    w.flag(False)
    write_client_game_section(w, position, control_index, own, own_sections)
    for name, payload in unguaranteed:
        w.flag(True)
        w.bits(EVENT_IDS[name], 12)
        w.bits(payload.pos, 14)
        w.append(payload)
    w.flag(False)
    prev = None
    base = link._receiver.next_seq if first_event_seq is None else first_event_seq
    for i, (name, payload) in enumerate(events):
        s = base + i
        w.flag(True)
        if not w.flag(prev is not None):
            w.bits(s & 0x7F, 7)
        w.bits(EVENT_IDS[name], 12)
        w.bits(payload.pos, 14)
        w.append(payload)
        prev = s
    w.flag(False)
    w.flag(False)
    return w.to_bytes()


def now_of(link):
    """A time just after the link last heard from its client (so no silence timeout intervenes)."""
    return link._last_heard + 0.1


def send(link, pkt, t=None):
    t = now_of(link) if t is None else t
    link.datagram_received(pkt, t)
    return link.poll(t)


def clean(stats, *names):
    return all(getattr(stats, n) == 0 for n in names)


# -- truncation, size, replay -------------------------------------------------------------

def test_every_truncation_of_every_recorded_client_packet_is_survived():
    lb = established()
    packets = lb.c2s.log[-40:]
    assert len(packets) >= 20
    t0 = time.perf_counter()
    for pkt in packets:
        for n in range(len(pkt)):
            link = lb.server
            link.datagram_received(pkt[:n], now_of(link))
            link.poll(now_of(link))
    assert time.perf_counter() - t0 < DEADLINE_S
    assert lb.server.stats.internal_errors == 0 and lb.server.state is ServerLinkState.LINKED


def test_oversize_datagram_is_counted_and_dropped():
    link = established().server
    link.datagram_received(b"\x01" * (MAX_DATAGRAM_BYTES + 1), now_of(link))
    assert link.stats.oversize == 1


def test_wrong_connect_bit_and_unsent_ack_are_dropped():
    link = established().server
    d0 = link.stats.dropped
    link.datagram_received(client_packet(link, connect_bit=1 - (link.connect_sequence & 1)), now_of(link))
    link.datagram_received(client_packet(link, ack=link._pk.send_seq + 5), now_of(link))
    link.datagram_received(client_packet(link, seq=link._pk.last_recv + 200), now_of(link))   # outside the window
    assert link.stats.dropped == d0 + 3


def test_flood_of_duplicate_packets_does_not_grow_state():
    link = established().server
    pkt = client_packet(link, events=[("RemoteCommandEvent", encode_remote_command(("x",)))])
    for _ in range(2000):
        link.datagram_received(pkt, now_of(link))
    assert link.stats.duplicates == 1999
    assert len(link._receiver._held) == 0 and len(link._pk.in_flight) <= 30
    assert [e for e in link.drain_events()].__len__() == 1       # the command was delivered once


def test_ping_flood_gets_at_most_one_datagram_per_poll_instant():
    link = established().server
    for _ in range(500):
        link.datagram_received(client_packet(link, ptype=PT_PING, seq=link._pk.last_recv), now_of(link))
    assert len(link.poll(now_of(link))) <= 1 and link.poll(now_of(link)) == []


def test_unauthenticated_disconnect_needs_the_connect_sequence():
    link = established().server
    link.datagram_received(oob.encode_disconnect(link.connect_sequence + 2, "x"), now_of(link))
    assert link.state is ServerLinkState.LINKED
    link.datagram_received(oob.encode_challenge_request(link.connect_sequence), now_of(link))   # not for a link
    assert link.state is ServerLinkState.LINKED


# -- caps ---------------------------------------------------------------------------------

def test_more_events_than_the_cap_in_one_packet_is_refused_unacknowledged():
    link = established().server
    evs = [("NetStringEvent", encode_net_string(1, "x")) for _ in range(MAX_CLIENT_EVENTS_PER_PACKET + 1)]
    send(link, client_packet(link, events=evs))
    assert link.stats.too_many_events == 1 and link.stats.undecodable == 1
    assert link._pk.recv_mask & 1 == 0 and link.tags[1] == ""
    ok = [("NetStringEvent", encode_net_string(2, "y")) for _ in range(MAX_CLIENT_EVENTS_PER_PACKET)]
    send(link, client_packet(link, events=ok))
    assert link.stats.too_many_events == 1 and link.tags[2] == "y"


def test_held_events_stay_under_the_cap():
    link = established().server
    base = link._receiver.next_seq
    for k in range(1, 120):      # skip the event the receiver waits for, send later ones
        send(link, client_packet(link, events=[("NetStringEvent", encode_net_string(3, "z"))] * 30,
                                 first_event_seq=base + 1 + (k % 90)))
    assert len(link._receiver._held) <= MAX_HELD_EVENTS and link.stats.internal_errors == 0


def test_bigdata_caps_total_count_and_inflate():
    link = established().server
    send(link, client_packet(link, events=[("BigDataStartEvent", encode_bigdata_start(1, "", "events", "", MAX_CLIENT_TEXT_BYTES + 1, 0))]))
    assert link.stats.text_refused == 1 and not link._big._transfers
    send(link, client_packet(link, events=[("BigDataStartEvent", encode_bigdata_start(i, "", "events", "", 100, 0))
                                           for i in range(20)]))
    assert len(link._big._transfers) <= 8
    bomb = zlib.compress(bytes(900_000), 9)          # inflates past the 256 KiB text cap: stopped there by the streaming inflate
    assert len(bomb) < MAX_CLIENT_TEXT_BYTES
    evs = [("BigDataStartEvent", encode_bigdata_start(77, "", "events", "", len(bomb), 1))]
    evs += [("BigDataChunkEvent", encode_bigdata_chunk(77, bomb[i:i + 191])) for i in range(0, len(bomb), 191)]
    for i in range(0, len(evs), 6):
        send(link, client_packet(link, events=evs[i:i + 6]))
    assert link.stats.text_refused == 2
    assert not [e for e in link.drain_events() if isinstance(e, TextReceived)]
    huge = zlib.compress(bytes(8_000_000), 9)        # far past the cap (and the 512 KiB budget has been spent)
    evs = [("BigDataStartEvent", encode_bigdata_start(78, "", "events", "", len(huge), 1))]
    evs += [("BigDataChunkEvent", encode_bigdata_chunk(78, huge[i:i + 191])) for i in range(0, len(huge), 191)]
    for i in range(0, len(evs), 6):
        send(link, client_packet(link, events=evs[i:i + 6]))
    assert not [e for e in link.drain_events() if isinstance(e, TextReceived)] and link._big.dropped >= 1


def test_terrain_request_must_be_exactly_256_entries_and_is_answered_once():
    lb = established()
    link = lb.server
    for n in (0, 1, 255, 257, 300):
        raw = BitWriter()
        for i in range(n):
            raw.u32(0)
        send(link, client_packet(link, events=[("TerrainRequestUpdatesEvent", raw)]))
    assert link.stats.bad_terrain_requests == 5
    # The established session already answered its one request: a second well-formed one is ignored.
    send(link, client_packet(link, events=[("TerrainRequestUpdatesEvent", encode_terrain_request())]))
    assert link.stats.ignored_terrain_requests == 1 and link.terrain_pending == 0
    # A scene without terrain: a request is a bad one.
    nt = Loopback(scene=small_scene(terrain=False), seed=3)
    nt.run(30, until=lambda: nt.server is not None and nt.server.control_state.name == "DELIVERED")
    send(nt.server, client_packet(nt.server, events=[("TerrainRequestUpdatesEvent", encode_terrain_request())]))
    assert nt.server.stats.bad_terrain_requests == 1


def test_event_classes_a_client_never_sends_are_counted_and_ignored():
    link = established().server
    block = BitWriter()
    block.flag(False)
    send(link, client_packet(link, events=[
        ("TerrainChunkEvent", encode_terrain_chunk_event(0, 0, 0, b"x")),
        ("GhostAlwaysObjectEvent", encode_ghost_always(5, 4, block)),
        ("ConnectionMessageEvent", BitWriter())]))
    assert link.stats.unexpected_events == 3 and link.stats.internal_errors == 0
    assert link.ghost_count == 8


def test_hostile_positions_and_wrong_control_index_are_refused():
    link = established().server
    before = link.player.position
    idx = link._ghosts.index_of(("player",))
    for pos in ((float("nan"), 0.0, 0.0), (float("inf"), 1.0, 1.0), (1e12, 0.0, 0.0), (0.0, -1e30, 0.0)):
        send(link, client_packet(link, position=pos, control_index=idx))
    assert link.stats.bad_position == 4 and link.player.position == before
    send(link, client_packet(link, position=(1.0, 2.0, 3.0), control_index=idx + 1))
    assert link.stats.bad_control_index == 1 and link.player.position == before
    own = GameObjectState(position=(float("nan"), 0.0, 0.0), axis=(0.0, 0.0, 1.0), angle=0.0)
    send(link, client_packet(link, position=(1.0, 1.0, 1.0), control_index=idx, own=own, own_sections=section_bit(5)))
    assert link.stats.bad_position == 5
    ok = GameObjectState(position=(4.0, 5.0, 6.0), axis=(0.0, 0.0, 1.0), angle=0.5, chat="hi " * 200, nickname="n" * 255,
                         shape="s" * 255)
    send(link, client_packet(link, position=(4.0, 5.0, 6.0), control_index=idx, own=ok,
                             own_sections=section_bit(5) | section_bit(9) | section_bit(12) | section_bit(3)))
    up = [e for e in link.drain_events() if isinstance(e, ClientUpdate)]
    assert up and len(up[-1].player.chat) <= 200 and len(up[-1].player.nickname) <= 32 and len(up[-1].player.shape) <= 128
    assert link.player.position == (4.0, 5.0, 6.0)


def test_client_state_is_ignored_before_the_control_object_is_delivered():
    lb = Loopback(seed=2)
    lb.run(0.6)
    link = lb.server
    assert link is not None and link.control_state.name == "NONE"
    send(link, client_packet(link, position=(9.0, 9.0, 9.0), control_index=0))
    assert link.player.position != (9.0, 9.0, 9.0)


# -- what the server writes ---------------------------------------------------------------

def test_everything_the_server_writes_is_bounded():
    lb = Loopback(seed=4)
    lb.server_kw = {}
    lb.run(60, until=lambda: lb.server is not None and lb.server.control_state.name == "DELIVERED")
    link = lb.server
    huge = SceneObject("huge", name="n" * 5000, shape="s" * 5000, skin="k" * 5000, chat="c" * 5000,
                       nickname="x" * 5000, position=(1e30, 1e30, -1e30), scale=(1e30, 0, 0))
    with pytest.raises(ValueError):      # a non-finite number is refused at the API boundary
        link.upsert_object(SceneObject("nan", position=(float("nan"), 0.0, 0.0)))
    assert link.upsert_object(huge)
    assert not link.send_remote_command("x", *["y" * 255] * 31)       # 31 long strings: over 16384 bits
    assert link.send_remote_command("ok", "fine")
    assert not link.send_text("s" * 255, "t" * 255, "u" * 255, "x" * (191 * 1100))   # over the queue room
    assert link.send_text("", "events", "", "abc")
    n0 = len(lb.server_datagrams)
    lb.run(10)
    assert all(size <= MAX_SERVER_DATAGRAM_BYTES for _, size in lb.server_datagrams)
    st = lb.client.ghosts.get(link.ghost_index("huge")).state
    assert len(st.name) <= 64 and len(st.shape) <= 128 and len(st.chat) <= 200
    assert lb.client.stats.malformed == lb.client.stats.malformed_body == lb.client.stats.bad_ghost_payloads == 0
    assert link.stats.refused_events == 2


def test_object_flood_is_capped_at_4096_ghosts_and_counted():
    link = established().server
    ok = 0
    for i in range(5000):
        ok += link.upsert_object(SceneObject("o%d" % i, name="o"))
    assert ok == 4096 - 8 and link.ghost_count == 4096 and link.ghost_refusals == 5000 - ok


# -- handshake input ----------------------------------------------------------------------

@settings(deadline=500, max_examples=300, suppress_health_check=[HealthCheck.too_slow])
@given(st.binary(max_size=1600))
def test_random_out_of_band_datagrams_never_raise(data):
    prevalidate_oob(data)
    challenge_response(data, SECRET, ADDRESS, 1)
    parse_connect_request(data, SECRET, ADDRESS, 1)


@settings(deadline=500, max_examples=300, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(0, 120), st.integers(0, 255))
def test_mutated_connect_requests_never_raise(i, v):
    raw = oob.encode_connect_request(0x400, (1, 2, 3, 4), oob.GAME_STRING, 24, "pw", ("guest", "n"))
    mutated = raw[:i] + bytes([v]) + raw[i + 1:]
    parse_connect_request(mutated, SECRET, ADDRESS, 1)


# -- fuzz ---------------------------------------------------------------------------------

@settings(deadline=500, max_examples=300, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(st.lists(st.binary(max_size=500), min_size=1, max_size=6))
def test_random_datagrams_never_raise_or_loop(datagrams):
    req = oob.decode_oob(oob.encode_connect_request(0x400, (0, 0, 0, 0), oob.GAME_STRING, 24, "", ("guest", "")))
    link = ServerLink(req, 0.0, small_scene(False))
    t = 1.0
    for d in datagrams:
        link.datagram_received(d, t)
        link.poll(t)
        t += 0.05
    link.drain_events()
    assert link.stats.internal_errors == 0


class _Coverage:
    def __init__(self, monkeypatch):
        from reborn_protocol.link3d import server_link as S
        self.n = {"cases": 0, "game_section": 0, "event_header": 0, "event_payload": 0, "apply_state": 0,
                  "deliver": 0, "terrain_request": 0}

        def wrap(owner, name, key):
            orig = getattr(owner, name)

            def spy(*a, **k):
                self.n[key] += 1
                return orig(*a, **k)
            monkeypatch.setattr(owner, name, spy)
        wrap(S, "read_client_game_section", "game_section")
        wrap(S, "read_event_list_header", "event_header")
        wrap(S, "read_event_payload", "event_payload")
        wrap(S.ServerLink, "_apply_client_state", "apply_state")
        wrap(S.ServerLink, "_deliver", "deliver")
        wrap(S.ServerLink, "_on_terrain_request", "terrain_request")


def _structured(rng, link):
    evs = []
    for _ in range(rng.randint(0, 6)):
        kind = rng.choice(["net", "cmd", "bigstart", "bigchunk", "terrain", "other"])
        if kind == "net":
            evs.append(("NetStringEvent", encode_net_string(rng.randrange(32), "s" * rng.randrange(8))))
        elif kind == "cmd":
            evs.append(("RemoteCommandEvent", encode_remote_command(("c", rng.randrange(1000), "z" * rng.randrange(5)))))
        elif kind == "bigstart":
            evs.append(("BigDataStartEvent", encode_bigdata_start(rng.randrange(4), "", "events", "", rng.randrange(400), 0)))
        elif kind == "bigchunk":
            evs.append(("BigDataChunkEvent", encode_bigdata_chunk(rng.randrange(4), bytes(rng.randrange(60)))))
        elif kind == "terrain":
            evs.append(("TerrainRequestUpdatesEvent", encode_terrain_request([rng.randrange(3) for _ in range(256)])))
        else:
            evs.append(("TerrainChunkEvent", encode_terrain_chunk_event(rng.randrange(16), rng.randrange(16), 0, b"")))
    own = GameObjectState(position=(rng.uniform(-50, 50), 1.0, 2.0), axis=(0.0, 0.0, 1.0), angle=rng.random(),
                          chat="c" * rng.randrange(10))
    idx = link._ghosts.index_of(("player",))
    return client_packet(link, events=evs, position=(rng.uniform(-9, 9), rng.uniform(-9, 9), 3.0),
                         control_index=rng.choice([idx, idx, None, 3]), own=own if rng.random() < 0.7 else None,
                         own_sections=rng.choice([0, section_bit(5), section_bit(5) | section_bit(9)]))


def _mutate(rng, pkt):
    b = bytearray(pkt)
    kind = rng.choice(["none", "flip", "flip", "truncate", "byte"])
    if kind == "flip":
        for _ in range(rng.randint(1, 3)):
            b[rng.randrange(5, len(b))] ^= 1 << rng.randrange(8)
    elif kind == "truncate":
        b = b[:rng.randrange(5, len(b) + 1)]
    elif kind == "byte":
        b[rng.randrange(5, len(b))] = rng.randrange(256)
    return bytes(b)


def test_seeded_fuzzers_reach_the_deep_parsers_and_never_fail(monkeypatch):
    rng = random.Random(20261128)
    base = established()
    link = base.server
    cov = _Coverage(monkeypatch)
    slowest, t = 0.0, link._last_heard + 1.0
    for case in range(800):
        cov.n["cases"] += 1
        t += 0.06
        if case % 3 == 0:
            body = rng.randbytes(rng.randint(0, 300))
            w = BitWriter()
            write_header(w, link.connect_sequence & 1, link._pk.last_recv + 1, link._pk.highest_acked, PT_DATA, 1, 1)
            for b in body:
                w.u8(b)
            d = w.to_bytes()
        else:
            d = _mutate(rng, _structured(rng, link))
        t0 = time.perf_counter()
        link.datagram_received(d, t)
        link.poll(t)
        link.drain_events()
        slowest = max(slowest, time.perf_counter() - t0)
        assert link.stats.internal_errors == 0
        if link.state is ServerLinkState.CLOSED:
            break
    n = cov.n
    assert n["cases"] >= 700, n                       # the silence timeout never fires: time moves 60 ms a case
    assert n["game_section"] >= 0.7 * n["cases"], n
    assert n["event_header"] >= 0.4 * n["cases"], n
    assert n["event_payload"] >= 0.3 * n["cases"], n
    assert n["apply_state"] >= 0.2 * n["cases"], n
    assert n["deliver"] >= 0.2 * n["cases"], n
    assert n["terrain_request"] >= 1, n
    print('slowest case %.4f s' % slowest)
    assert slowest < 0.05
    print("coverage", n)
