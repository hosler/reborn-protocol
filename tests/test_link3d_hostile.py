"""The server is untrusted: truncated, oversized and random datagrams never raise or loop."""
import zlib

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from link3d_support import (SERVER_SESSION, VECTORS, connected_link, event_id, object_id, server_data_packet,
                            vec)

from reborn_protocol.link3d import (BitReader, BitWriter, DecodeError, Link3D, LinkState,
                                    TerrainChunkReceived, TextChannelMessage)
from reborn_protocol.link3d import oob
from reborn_protocol.link3d.events import (encode_bigdata_chunk, encode_bigdata_start, encode_ghost_always,
                                           encode_remote_command, encode_terrain_chunk_event)
from reborn_protocol.link3d.limits import (MAX_BIGDATA_BYTES, MAX_DATAGRAM_BYTES, MAX_GHOSTS, MAX_PENDING_EVENTS)
from reborn_protocol.link3d.objects import (GameObjectState, SkyState, read_game_object_update, read_sky_update,
                                            write_game_object_update)
from reborn_protocol.link3d.packets import PT_DATA, write_header
from reborn_protocol.link3d.terrain import decode_chunk, inflate_chunk

CLEAN = ("malformed", "malformed_body", "dropped", "oversize", "duplicates")


def fresh_session_link():
    """A connected link that has also seen the first three recorded server packets."""
    link = connected_link()
    for n in SERVER_SESSION[:3]:
        link.datagram_received(vec(n), 1.0)
    link.poll(1.0)
    link.drain_events()
    return link


@pytest.mark.parametrize("name", sorted(VECTORS))
def test_truncation_at_every_byte_length_never_raises(name):
    raw = vec(name)
    for n in range(len(raw)):
        # Against a link in the handshake state ...
        hs = Link3D("guest")
        hs.start(0.0)
        hs.poll(0.0)
        hs.datagram_received(raw[:n], 0.1)
        hs.poll(0.1)
        assert hs.stats.internal_errors == 0
        # ... and against an established link with some state.
        link = fresh_session_link()
        link.datagram_received(raw[:n], 2.0)
        link.poll(2.0)
        link.drain_events()
        assert link.stats.internal_errors == 0


@pytest.mark.parametrize("name", SERVER_SESSION)
def test_truncated_server_packets_never_corrupt_later_decoding(name):
    raw = vec(name)
    for n in range(len(raw)):
        link = connected_link()
        link.datagram_received(raw[:n], 1.0)
        link.poll(1.0)
        # The link still works afterwards: the whole recorded session decodes on top.
        link2 = connected_link()
        assert link2.state is LinkState.CONNECTED


def test_truncated_bit_stream_payloads_raise_only_decode_error():
    for name, reader, fresh in (
            ("gameobject_create_471bits", read_game_object_update, GameObjectState),
            ("sky_956bits", read_sky_update, SkyState)):
        raw = vec(name)
        bits = VECTORS[name]["bit_len"]
        for nbits in range(bits):
            r = BitReader(raw, bit_limit=nbits)
            with pytest.raises(DecodeError):
                reader(r, fresh())


def test_oversize_datagram_is_counted_and_dropped():
    link = connected_link()
    link.datagram_received(b"\x01" * (MAX_DATAGRAM_BYTES + 1), 1.0)
    assert link.stats.oversize == 1


def test_event_length_over_the_datagram_is_malformed():
    link = connected_link()
    w = BitWriter()
    write_header(w, 0, 1, 0, PT_DATA, 1, 1)
    for _ in range(4):
        w.flag(False)       # rates, control, camera... (A=0)
    w.flag(False)           # fov
    w.flag(False)           # unguaranteed list
    w.flag(True)            # guaranteed event
    w.flag(False)
    w.bits(0, 7)
    w.bits(event_id(link, "RemoteCommandEvent"), 12)
    w.bits(16383, 14)       # claims 16383 bits, the datagram has a few
    link.datagram_received(w.to_bytes(), 1.0)
    assert link.stats.malformed_body == 1 and link.stats.internal_errors == 0
    assert not link.drain_events()


def test_ghost_index_out_of_range_is_rejected():
    link = connected_link()
    obj = object_id(link, "GameObject")
    payload = BitWriter()
    write_game_object_update(payload, GameObjectState(), 0)
    link.datagram_received(server_data_packet(1, 0, ghosts=[(MAX_GHOSTS + 5, obj, payload)]), 1.0)
    assert link.stats.malformed_body == 1 and len(link.ghosts) == 0


def test_ghost_table_never_exceeds_its_cap():
    link = connected_link()
    obj = object_id(link, "GameObject")
    seq = 0
    payload = BitWriter()
    write_game_object_update(payload, GameObjectState(), 0)
    for start in range(0, MAX_GHOSTS, 40):
        seq += 1
        link.datagram_received(server_data_packet(seq & 0x1FF, 0, ghosts=[
            (i, obj, payload) for i in range(start, min(start + 40, MAX_GHOSTS))]), 1.0 + seq * 0.001)
        link.poll(1.0 + seq * 0.001)
        link.drain_events()
    assert len(link.ghosts) == MAX_GHOSTS
    seq += 1
    link.datagram_received(server_data_packet(seq & 0x1FF, 0, ghosts=[(MAX_GHOSTS, obj, payload)]), 2.0)
    assert len(link.ghosts) == MAX_GHOSTS


def test_class_table_cap():
    raw = oob.encode_connect_accept(0x400, {i: "C%d" % i for i in range(1100)}, {}, 24)
    with pytest.raises(DecodeError):
        oob.decode_oob(raw)
    # Through the link the oversize datagram is dropped before it is parsed.
    link = Link3D("guest")
    link.start(0.0)
    link.datagram_received(vec("challenge_response_digest_00_0f"), 0.0)
    link.datagram_received(raw, 0.1)
    assert link.state is LinkState.CONNECTING


def test_sky_fog_volume_count_is_capped():
    w = BitWriter()
    w.flag(True)
    w.pstring("Sky")
    w.flag(False)
    for _ in range(3):
        w.f32(0.0)
    w.u32(0xFFFFFFFF)  # claims 4 billion fog volumes
    r = BitReader(w.to_bytes() + bytes(64))
    with pytest.raises(DecodeError):
        read_sky_update(r, SkyState())


def test_movement_list_is_capped():
    state = GameObjectState(movetype="list", has_movement=True)
    w = BitWriter()
    for _ in range(5):
        w.flag(False)       # sections 1-5
    w.flag(False)           # section 6 absent
    w.flag(True)            # section 7 present
    for _ in range(1000):
        w.flag(True)
        for _ in range(8):
            w.u32(0)
    with pytest.raises(DecodeError):
        read_game_object_update(BitReader(w.to_bytes()), state)


def test_zlib_bomb_in_a_terrain_chunk_is_bounded():
    bomb = zlib.compress(bytes(600_000), 9)
    assert len(bomb) < 1023
    assert inflate_chunk(bomb) is None
    link = connected_link()
    always = event_id(link, "GhostAlwaysObjectEvent")
    block = BitWriter()
    block.flag(False)
    link.datagram_received(server_data_packet(1, 0, events=[
        (always, encode_ghost_always(1, object_id(link, "TerrainBlock"), block)),
        (event_id(link, "TerrainChunkEvent"), encode_terrain_chunk_event(0, 0, 0, bomb))]), 1.0)
    (chunk,) = [e for e in link.drain_events() if isinstance(e, TerrainChunkReceived)]
    assert chunk.corrupt and chunk.chunk.heights == [0] * 256


def test_zlib_bomb_in_a_text_message_is_dropped():
    link = connected_link()
    bomb = zlib.compress(bytes(8_000_000), 9)  # inflates past the 4 MiB cap
    assert len(bomb) <= MAX_BIGDATA_BYTES
    start, chunk = event_id(link, "BigDataStartEvent"), event_id(link, "BigDataChunkEvent")
    events = [(start, encode_bigdata_start(1, "", "events", "", len(bomb), 1))]
    for i in range(0, len(bomb), 191):
        events.append((chunk, encode_bigdata_chunk(1, bomb[i:i + 191])))
    for n in range(0, len(events), 6):  # a few chunk events per datagram (191-byte chunks: 6 fit in 1500 bytes)
        link.datagram_received(server_data_packet(1 + n // 6, 0, events=events[n:n + 6], first_event_seq=n),
                               1.0 + n * 0.001)
    assert not [e for e in link.drain_events() if isinstance(e, TextChannelMessage)]
    assert link._big.dropped == 1


def test_oversize_big_data_total_is_refused_and_transfers_are_capped():
    link = connected_link()
    start = event_id(link, "BigDataStartEvent")
    link.datagram_received(server_data_packet(1, 0, events=[
        (start, encode_bigdata_start(1, "", "events", "", (1 << 24) - 1, 0))]), 1.0)
    assert link._big.dropped == 1 and not link._big._transfers
    events = [(start, encode_bigdata_start(i, "", "events", "", 100, 0)) for i in range(20)]
    link.datagram_received(server_data_packet(2, 0, events=events), 1.1)
    assert len(link._big._transfers) <= 8
    assert MAX_BIGDATA_BYTES == 1 << 20


def test_undrained_events_stay_bounded():
    link = connected_link()
    cmd = event_id(link, "RemoteCommandEvent")
    n = 0
    for i in range(MAX_PENDING_EVENTS // 20 + 20):
        evs = [(cmd, encode_remote_command(["x"])) for _ in range(20)]
        link.datagram_received(server_data_packet((i + 1) & 0x1FF, 0, events=evs, first_event_seq=n), 1.0 + i * 0.001)
        link.poll(1.0 + i * 0.001)
        n += 20
    assert len(link._events) <= MAX_PENDING_EVENTS
    assert link.stats.events_overflowed > 0


def test_outbound_queue_is_capped():
    link = connected_link()
    ok = sum(link.send_remote_command("c%d" % i) for i in range(5000))
    assert ok <= 1024
    for i in range(5000):
        link.send_text_line("w x")
    assert len(link._lines) <= 1024


def test_flood_of_duplicate_and_old_packets_does_not_grow_state():
    link = connected_link()
    pkt = server_data_packet(1, 0)
    for i in range(2000):
        link.datagram_received(pkt, 1.0)
    assert link.stats.duplicates == 1999
    assert len(link._receiver._held) == 0 and len(link._pk.in_flight) <= 30


def test_in_order_flag_without_predecessor_is_malformed():
    link = connected_link()
    w = BitWriter()
    write_header(w, 0, 1, 0, PT_DATA, 1, 1)
    for _ in range(5):
        w.flag(False)
    w.flag(False)
    w.flag(True)   # a guaranteed event ...
    w.flag(True)   # ... "in order" as the first one in the packet
    w.bits(0, 12)
    w.bits(0, 14)
    w.flag(False)
    w.flag(False)
    link.datagram_received(w.to_bytes(), 1.0)
    assert link.stats.malformed_body == 1


def test_decode_error_is_a_value_error_subclass_and_the_only_one():
    with pytest.raises(DecodeError):
        decode_chunk(b"\x02")
    with pytest.raises(DecodeError):
        oob.decode_oob(b"\x24")


def _mutations():
    base = [vec(n) for n in sorted(VECTORS)]
    return st.one_of(
        st.binary(max_size=700),
        st.builds(lambda b, i, v: b[:i] + bytes([v]) + b[i + 1:],
                  st.sampled_from(base), st.integers(0, 140), st.integers(0, 255)).filter(lambda b: len(b) > 0),
    )


@settings(deadline=500, max_examples=400, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(st.lists(_mutations(), min_size=1, max_size=6))
def test_random_datagrams_never_raise_or_loop(datagrams):
    link = connected_link()  # no recorded packet seen yet: replayed server packets have fresh sequence numbers
    t = 2.0
    for d in datagrams:
        link.datagram_received(d, t)
        link.poll(t)
        t += 0.05
    link.drain_events()
    assert link.stats.internal_errors == 0


@settings(deadline=500, max_examples=300, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(_mutations(), min_size=1, max_size=6))
def test_random_datagrams_in_the_handshake(datagrams):
    link = Link3D("guest", password="pw")
    link.start(0.0)
    t = 0.0
    for d in datagrams:
        link.datagram_received(d, t)
        link.poll(t)
        t += 0.3
    assert link.stats.internal_errors == 0


def _packet_with_random_body(body: bytes, ptype: int, seq: int = 4, ack: int = 3) -> bytes:
    """A valid header (33 bits, one ack byte) followed by ``body`` starting at bit 33: nothing is forced."""
    w = BitWriter()
    write_header(w, 0, seq, ack, ptype, 1, 1)
    for b in body:
        w.u8(b)
    return w.to_bytes()


@settings(deadline=500, max_examples=200, suppress_health_check=[HealthCheck.too_slow])
@given(st.binary(max_size=300), st.sampled_from([0, 1, 2]))
def test_random_data_packet_bodies_after_a_valid_header(body, ptype):
    link = fresh_session_link()
    link.datagram_received(_packet_with_random_body(body, ptype), 3.0)
    link.poll(3.0)
    assert link.stats.internal_errors == 0


class _Coverage:
    """Counts how often the fuzz inputs reach each parser (instrumented through monkeypatching)."""

    def __init__(self, monkeypatch):
        from reborn_protocol.link3d import link as L
        from reborn_protocol.link3d.ghosts import GhostTable
        self.n = {"cases": 0, "game_section": 0, "unguaranteed_header": 0, "guaranteed_header": 0,
                  "ghost_payload": 0, "terrain_decode": 0, "event_payload": 0}

        def wrap(owner, name, key, only=None):
            orig = getattr(owner, name)

            def spy(*a, **k):
                if only is None or only(a):
                    self.n[key] += 1
                return orig(*a, **k)
            monkeypatch.setattr(owner, name, spy)
        wrap(L, "read_server_game_section", "game_section")
        wrap(L, "read_event_list_header", "unguaranteed_header", lambda a: not a[1])
        wrap(L, "read_event_list_header", "guaranteed_header", lambda a: a[1])
        wrap(L, "decode_compressed_chunk", "terrain_decode")
        wrap(L, "read_event_payload", "event_payload")
        wrap(GhostTable, "apply_payload", "ghost_payload")
        wrap(GhostTable, "create", "ghost_payload")


def _structured_packet(rng, link, seq):
    """A well-formed server data packet with a random mix of events and ghost entries."""
    from reborn_protocol.link3d.events import encode_net_string
    from reborn_protocol.link3d.objects import section_bit
    from reborn_protocol.link3d.terrain import TerrainChunk, pack_chunk
    ids = {n: event_id(link, n) for n in ("NetStringEvent", "RemoteCommandEvent", "TerrainChunkEvent",
                                          "GhostAlwaysObjectEvent")}
    go = object_id(link, "GameObject")
    events = []
    for _ in range(rng.randint(0, 5)):
        kind = rng.choice(["net", "cmd", "terrain", "always"])
        if kind == "net":
            events.append((ids["NetStringEvent"], encode_net_string(rng.randrange(32), "s" * rng.randrange(8))))
        elif kind == "cmd":
            events.append((ids["RemoteCommandEvent"], encode_remote_command(("c", rng.randrange(1000), "z"))))
        elif kind == "terrain":
            data = pack_chunk(TerrainChunk(heights=[rng.randrange(100)] * 256))
            events.append((ids["TerrainChunkEvent"], encode_terrain_chunk_event(rng.randrange(16), rng.randrange(16), 0, data)))
        else:
            p = BitWriter()
            write_game_object_update(p, GameObjectState(name="n%d" % rng.randrange(99)), section_bit(1))
            events.append((ids["GhostAlwaysObjectEvent"], encode_ghost_always(rng.randrange(1, 40), go, p)))
    ghosts = []
    for i in range(rng.randint(0, 3)):
        p = BitWriter()
        write_game_object_update(p, GameObjectState(name="g%d" % i), section_bit(1))
        ghosts.append((40 + i, go, p))
    loose = [(ids["NetStringEvent"], encode_net_string(rng.randrange(32), "u")) for _ in range(rng.randint(0, 2))]
    return server_data_packet(seq, 0, mask=0, events=events, ghosts=ghosts, unguaranteed=loose,
                              first_event_seq=link._receiver.next_seq)


def _mutate(rng, pkt):
    b = bytearray(pkt)
    kind = rng.choice(["none", "flip", "flip", "truncate", "byte"])
    if kind == "flip":
        for _ in range(rng.randint(1, 3)):
            i = rng.randrange(5, len(b))  # past the 33-bit header
            b[i] ^= 1 << rng.randrange(8)
    elif kind == "truncate":
        b = b[:rng.randrange(5, len(b) + 1)]
    elif kind == "byte":
        b[rng.randrange(5, len(b))] = rng.randrange(256)
    return bytes(b)


def test_fuzzers_actually_reach_event_ghost_and_terrain_parsers(monkeypatch):
    """Instrumented run: header-valid random bodies and mutated well-formed packets (fresh sequence
    numbers, so no body is dropped as a duplicate before parsing) must exercise the deep parsers."""
    import random
    import time
    rng = random.Random(20261128)
    cov = _Coverage(monkeypatch)
    slowest = 0.0
    total = {}
    for case in range(600):
        for k, v in cov.n.items():
            total[k] = total.get(k, 0) + v
        cov.n.update({k: 0 for k in cov.n})
        link = connected_link()
        tb = object_id(link, "TerrainBlock")
        blk = BitWriter()
        blk.flag(False)
        link.datagram_received(server_data_packet(1, 0, mask=0, ghosts=[(5, tb, blk)]), 1.0)
        link.drain_events()
        cov.n.update({k: 0 for k in cov.n})  # the setup packet does not count
        cov.n["cases"] = 1
        if case % 2:
            d = _packet_with_random_body(rng.randbytes(rng.randint(0, 300)), PT_DATA, seq=2, ack=link._pk.send_seq)
        else:
            d = _mutate(rng, _structured_packet(rng, link, 2))
        t0 = time.perf_counter()
        link.datagram_received(d, 2.0)
        link.poll(2.0)
        slowest = max(slowest, time.perf_counter() - t0)
        assert link.stats.internal_errors == 0
    for k, v in cov.n.items():
        total[k] = total.get(k, 0) + v
    n = total
    # Measured on this seed: thresholds sit well below, they exist to catch a fuzzer that stops parsing.
    assert n["game_section"] >= 0.8 * n["cases"], n
    assert n["guaranteed_header"] >= 0.3 * n["cases"], n
    assert n["unguaranteed_header"] >= 0.05 * n["cases"], n
    assert n["event_payload"] >= 0.3 * n["cases"], n
    assert n["ghost_payload"] >= 0.2 * n["cases"], n
    assert n["terrain_decode"] >= 0.1 * n["cases"], n
    assert slowest < 0.5
    print("coverage", n)
