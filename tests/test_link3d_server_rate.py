"""Per-link send pacing follows the rate the client asks for (update delay ms + packet bytes, int10 each,
in the rate-changed block of a data packet; third-party/Graal_analysis/torque/udp-session.md:228-235), inside
the engine family's clamps (delay >= 32 ms, packet size 100..450 bytes:
third-party/Graal_analysis/torque/stock-tge-reference-mbg-2026-11-25.md:50-52) and never before our first packet was
acknowledged. A client that asks nothing is paced exactly as before (digests recorded from the code at 667a6bc)."""
import hashlib

from hypothesis import HealthCheck, given, settings, strategies as st
from link3d_server_support import ADDRESS, Loopback, small_scene

from reborn_protocol.link3d import BitWriter
from reborn_protocol.link3d.gamesection import write_client_game_section
from reborn_protocol.link3d.limits import MAX_IN_FLIGHT, MAX_SERVER_DATAGRAM_BYTES
from reborn_protocol.link3d.packets import PT_DATA, write_header
from reborn_protocol.link3d.scene import Scene, SceneObject, SkySpec, SunSpec
from reborn_protocol.link3d.server_link import (MAX_BURST, MAX_DELAY_MS, MAX_PACKET_BYTES, MIN_DELAY_MS,
                                                MIN_PACKET_BYTES, PACKET_BYTES, SEND_INTERVAL_S, ServerLink)

# sha256 over (len, bytes) of every server datagram of a 25 s loopback in which the client sends no rate field,
# recorded from the code before pacing followed the client (seeds and loss as listed).
DEFAULT_DIGESTS = {
    (0.0, 1): (122, "7087e3f3663369113665ec4f9c55f393daf11418c51734ad9da48db6c681b15a"),
    (0.1, 2): (135, "ac86da6ed1ff686856f6f9fccb957b80fd2c05dcaf744209115f62a2c2318211"),
}


def silent_client(loss, seed, **kw):
    lb = Loopback(loss, 0.0, 0.0, seed, **kw)
    lb.client._first_data_sent = True      # the client's first packet carries no rate block
    return lb


def test_a_client_that_asks_nothing_gets_todays_datagrams_byte_for_byte():
    for (loss, seed), (count, digest) in DEFAULT_DIGESTS.items():
        lb = silent_client(loss, seed)
        lb.run(25.0)
        h = hashlib.sha256()
        for d in lb.s2c.log:
            h.update(len(d).to_bytes(2, "big") + d)
        assert (len(lb.s2c.log), h.hexdigest()) == (count, digest)
        assert (lb.server.packet_bytes, lb.server.send_interval_s) == (PACKET_BYTES, SEND_INTERVAL_S)


def test_the_real_client_ask_of_32_ms_and_450_bytes_is_honoured_after_the_first_ack():
    lb = Loopback()
    lb.run(3.0)
    assert (lb.server.packet_bytes, lb.server.send_interval_s) == (450, 0.032)


def rated_packet(link, cur=None, mx=None, ack=0):
    pk = link._pk
    w = BitWriter()
    write_header(w, link.connect_sequence & 1, pk.last_recv + 1, ack, PT_DATA, 1, 1)
    for ask in (cur, mx):
        if w.flag(ask is not None):
            w.bits(ask[0], 10)
            w.bits(ask[1], 10)
    write_client_game_section(w, (0.0, 0.0, 0.0), None, None, 0)
    w.flag(False)
    w.flag(False)
    w.flag(False)
    return w.to_bytes()


def fresh_link(scene=None):
    lb = silent_client(0.0, 1)
    lb.run(0.5)
    return ServerLink(lb.server.request, 0.0, scene if scene is not None else small_scene(), address=ADDRESS)


def test_nothing_is_honoured_before_the_first_of_our_packets_is_acknowledged():
    link = fresh_link()
    link.datagram_received(rated_packet(link, mx=(32, 450)), 0.1)
    assert (link.packet_bytes, link.send_interval_s) == (PACKET_BYTES, SEND_INTERVAL_S)
    out = link.poll(0.2)
    assert len(out) == 1
    assert link.poll(0.24) == []    # still the default pacing: one datagram, 50 ms apart
    assert len(link.poll(0.3)) == 1 and link.poll(0.31) == []


def acked_link(cur=None, mx=None, scene=None):
    """A link that sent a datagram, had it acknowledged and was then asked for ``cur``/``mx``."""
    link = fresh_link(scene)
    link.datagram_received(rated_packet(link), 0.1)
    assert len(link.poll(0.2)) == 1
    link.datagram_received(rated_packet(link, cur, mx, ack=link._pk.send_seq), 0.3)
    return link


def test_hostile_values_are_clamped():
    for ask, want in (((0, 0), (MIN_DELAY_MS, MIN_PACKET_BYTES)), ((1023, 1023), (MAX_DELAY_MS, MAX_PACKET_BYTES)),
                      ((5, 5000 & 1023), (MIN_DELAY_MS, MAX_PACKET_BYTES)), ((40, 99), (40, MIN_PACKET_BYTES))):
        link = acked_link(mx=ask)
        assert (round(link.send_interval_s * 1000), link.packet_bytes) == want, ask


def test_the_slower_delay_and_smaller_size_of_the_two_fields_win():
    link = acked_link(cur=(100, 300), mx=(32, 450))
    assert (link.send_interval_s, link.packet_bytes) == (0.1, 300)


def big_scene(n=300):
    objs = [SceneObject("o%d" % i, name="O%d" % i, shape="crate.dts", position=(float(i), 8.0, 1.0)) for i in range(n)]
    return Scene(terrain=None, sun=SunSpec(), sky=SkySpec(), objects=objs, spawn=(10.0, 10.0, 40.0),
                 player_shape="player.dts")


def drive(link, steps, rng_dt):
    """Poll at the given gaps without ever acknowledging: returns [(time, length)]."""
    t, out = 0.3, []
    for dt in steps:
        t += rng_dt(dt)
        for d in link.poll(t):
            out.append((t, len(d)))
    return out


def test_a_host_polling_every_50_ms_gets_the_negotiated_rate_and_size():
    link = acked_link(mx=(32, 450), scene=big_scene(3000))
    link._pk.in_flight.clear()
    t, sent = 0.3, []
    for _ in range(100):                     # 5 s, acknowledging nothing new: the window is the only brake
        t += 0.05
        link._pk.in_flight.clear()           # (stand-in for acks: the test is about pacing, not the window)
        for d in link.poll(t):
            sent.append((t, len(d)))
    assert 5.0 / 0.032 * 0.9 < len(sent) <= 5.0 / 0.032 + MAX_BURST + 1
    assert max(n for _, n in sent) <= MAX_PACKET_BYTES + 60          # a single oversize entry may pass the budget
    assert max(n for _, n in sent) <= MAX_SERVER_DATAGRAM_BYTES


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(asks=st.lists(st.tuples(st.integers(0, 1023), st.integers(0, 1023)), min_size=1, max_size=12),
       gaps=st.lists(st.floats(0.001, 0.2), min_size=20, max_size=120))
def test_pacing_never_exceeds_the_clamped_budget_whatever_the_client_asks(asks, gaps):
    link = acked_link(scene=big_scene(120))
    t, sent, ai = 0.3, [], 0
    for i, dt in enumerate(gaps):
        t += dt
        if i % 5 == 0:                       # the ask changes every few packets (only the first counts)
            ask = asks[ai % len(asks)]
            ai += 1
            link.datagram_received(rated_packet(link, mx=ask if ai % 2 else None, cur=ask if ai % 2 == 0 else None,
                                                ack=link._pk.send_seq), t)
        link._pk.in_flight.clear()
        got = link.poll(t)
        assert len(got) <= MAX_BURST
        sent += [(t, len(d)) for d in got]
    window = t - 0.3
    first = asks[0]
    delay = max(MIN_DELAY_MS, min(MAX_DELAY_MS, first[0])) / 1000.0
    size = max(MIN_PACKET_BYTES, min(MAX_PACKET_BYTES, first[1]))
    assert (link.send_interval_s, link.packet_bytes) == (delay, size)      # frozen at the first ask
    biggest = max([n for _, n in sent] + [size])
    assert len(sent) <= window / (MIN_DELAY_MS / 1000.0) + MAX_BURST + 1
    assert sum(n for _, n in sent) <= (window / delay + 3) * max(size, biggest)
    assert all(n <= MAX_SERVER_DATAGRAM_BYTES for _, n in sent)
    # on average never faster than the negotiated delay (the burst slack is the +3)
    assert len(sent) <= window / delay + 3


def test_a_forged_later_rate_block_cannot_repace_the_link():
    link = acked_link(mx=(32, 450))
    for i in range(5):
        link.datagram_received(rated_packet(link, mx=(1023, 100), ack=link._pk.send_seq), 0.4 + i * 0.01)
    assert (link.send_interval_s, link.packet_bytes) == (0.032, 450)


def test_the_first_rate_block_ever_seen_is_honoured_even_when_it_comes_late():
    """The real client sends its block in its first packet; a client whose first packets carry none and a
    later one does is honoured once, so a forger landing before it would win only against such a client."""
    link = fresh_link()
    link.datagram_received(rated_packet(link), 0.1)
    link.datagram_received(rated_packet(link), 0.15)
    assert (link.send_interval_s, link.packet_bytes) == (SEND_INTERVAL_S, PACKET_BYTES)
    link.datagram_received(rated_packet(link, mx=(64, 300)), 0.2)
    link.datagram_received(rated_packet(link, mx=(32, 450)), 0.25)
    assert len(link.poll(0.3)) == 1
    link.datagram_received(rated_packet(link, ack=link._pk.send_seq), 0.35)
    assert (link.send_interval_s, link.packet_bytes) == (0.064, 300)


def test_the_in_flight_window_still_caps_a_fast_client():
    link = acked_link(mx=(32, 450), scene=big_scene())
    t = 0.3
    for _ in range(200):
        t += 0.05
        link.poll(t)
    assert len(link._pk.in_flight) <= MAX_IN_FLIGHT


def test_public_ghost_queue_accessors_follow_the_ghost_manager():
    link = fresh_link(big_scene(40))
    assert link.ghost_creates_waiting == len(link._ghosts._creates) > 0
    assert link.ghost_updates_waiting == len(link._ghosts._updates) == 0
    assert link.ghost_deletes_waiting == 0 and link.events_pending == len(link._sender.pending)
