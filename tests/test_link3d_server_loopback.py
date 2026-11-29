"""Our client Link3D against ServerLink in memory, with injected time and a seeded lossy channel
(drop, duplicate, reorder): the whole mission, terrain, objects and text, both directions."""
import pytest
from link3d_server_support import Loopback, hills, small_scene

from reborn_protocol.link3d import (CameraSelected, ControlObject, Disconnected, GhostCreated, GhostDeleted,
                                    GhostUpdated, LinkState, LoginStep, RemoteCommand, TerrainChunkReceived,
                                    TextChannelMessage)
from reborn_protocol.link3d.scene import SceneObject
from reborn_protocol.link3d.server_link import (ClientUpdate, LinkClosed, MissionProgress, RemoteCommandReceived,
                                                ServerLinkState, TerrainRequested, TextReceived)

CHANNELS = [(0.0, 0.0, 0.0), (0.10, 0.05, 0.2), (0.30, 0.05, 0.2)]


def _connected(lb: Loopback, limit=120.0):
    lb.run(limit, until=lambda: lb.client.login_step == 6 and lb.client.control_index >= 0
           and lb.server.control_state.name == "DELIVERED")
    assert lb.client.login_step == 6, "no control object by t=%.1f (loss %.2f)" % (lb.now, lb.c2s.loss)


@pytest.mark.parametrize("loss,dup,reorder", CHANNELS)
@pytest.mark.parametrize("seed", [1, 2])
def test_full_sequence_to_the_control_object_with_every_chunk_exactly_once(loss, dup, reorder, seed):
    lb = Loopback(loss, dup, reorder, seed)
    _connected(lb)
    lb.run(5.0)
    ev = lb.client_events
    assert [e.step for e in ev if isinstance(e, LoginStep)] == [2, 3, 4, 5, 6]
    assert [e.name for e in ev if isinstance(e, RemoteCommand)] == ["MissionStartPhase1", "MissionStartPhase2"]
    chunks = [(e.x, e.y) for e in ev if isinstance(e, TerrainChunkReceived)]
    assert len(chunks) == 256 and len(set(chunks)) == 256
    assert not any(e.corrupt for e in ev if isinstance(e, TerrainChunkReceived))
    ctl = [e for e in ev if isinstance(e, ControlObject)]
    assert len(ctl) == 1 and ctl[0].class_name == "GameObject"          # the control object comes once
    assert lb.client.ghosts[lb.client.control_index].state.name == "Player_tester"
    assert [e.index for e in ev if isinstance(e, CameraSelected)][:1] == [lb.client.camera_index]
    assert lb.client.ghosts[lb.client.camera_index].class_name == "Camera"
    classes = sorted(g.class_name for _, g in lb.client.ghosts.items())
    assert classes == sorted(["TerrainBlock", "Sun", "Sky", "Camera", "GameObject"] + ["GameObject"] * 3)
    # The server ghosted everything in the order: terrain first, then the player and camera.
    assert lb.client.ghosts[0].class_name == "TerrainBlock"
    cs, ss = lb.client.stats, lb.server.stats
    assert (cs.malformed, cs.malformed_body, cs.undecodable, cs.internal_errors, cs.bad_events) == (0,) * 5
    assert (ss.malformed, ss.malformed_body, ss.undecodable, ss.internal_errors, ss.bad_events, ss.unexpected_events) == (0,) * 6
    assert lb.server.terrain_pending == 0 and lb.server.state is ServerLinkState.LINKED
    assert not lb.server.mission_hold_expired or loss >= 0.3
    kinds = [e.step for e in lb.server_events if isinstance(e, MissionProgress)]
    assert kinds == ["started", "phase1_acked", "phase2_sent", "phase2_acked", "control_delivered"]
    assert [e.chunks_wanted for e in lb.server_events if isinstance(e, TerrainRequested)] == [256]
    if loss:
        assert lb.s2c.dropped > 0


def test_one_datagram_per_poll_instant_in_every_phase():
    lb = Loopback(0.1, 0.05, 0.2, seed=9)
    for _ in range(3000):
        lb.step()
        if lb.server is not None:
            assert lb.server.poll(lb.now) == []          # a second poll at the same instant is silent
    assert lb.server.stats.internal_errors == 0


@pytest.mark.parametrize("loss,dup,reorder", CHANNELS)
def test_object_create_update_delete_and_index_reuse_reach_the_client(loss, dup, reorder):
    lb = Loopback(loss, dup, reorder, seed=4)
    _connected(lb)
    lb.client_events.clear()
    lamp = SceneObject("lamp", name="Lamp", shape="lamp.dts", position=(5.0, 5.0, 1.0))
    assert lb.server.upsert_object(lamp)
    idx = lb.server.ghost_index("lamp")
    lb.run(30, until=lambda: any(isinstance(e, GhostCreated) and e.index == idx for e in lb.client_events))
    created = [e for e in lb.client_events if isinstance(e, GhostCreated) and e.index == idx]
    assert len(created) == 1 and created[0].state.name == "Lamp" and created[0].state.shape == "lamp.dts"
    lamp.position = (6.0, 7.0, 1.0)
    lamp.chat = "hello"
    lb.server.upsert_object(lamp)
    lb.run(30, until=lambda: lb.client.ghosts[idx].state.position == (6.0, 7.0, 1.0) and lb.client.ghosts[idx].state.chat == "hello")
    assert lb.client.ghosts[idx].state.position == (6.0, 7.0, 1.0)
    lb.server.remove_object("lamp")
    lb.run(30, until=lambda: any(isinstance(e, GhostDeleted) and e.index == idx for e in lb.client_events))
    assert idx not in lb.client.ghosts
    lb.run(5)          # the delete is reported delivered, the index returns to the free list
    other = SceneObject("other", name="Other")
    lb.server.upsert_object(other)
    assert lb.server.ghost_index("other") == idx
    lb.run(30, until=lambda: lb.client.ghosts.get(idx) is not None and lb.client.ghosts[idx].state.name == "Other")
    assert lb.client.ghosts[idx].state.name == "Other"


@pytest.mark.parametrize("loss,dup,reorder", CHANNELS)
def test_text_and_commands_in_both_directions(loss, dup, reorder):
    lb = Loopback(loss, dup, reorder, seed=6)
    _connected(lb)
    lb.client_events.clear()
    big = "\n".join("line %d %s" % (i, "x" * 40) for i in range(60))      # several BigData chunks
    assert lb.server.send_text("", "events", "", big)
    assert lb.server.send_text("weap", "set", "", "flag=1")
    assert lb.server.send_remote_command("Hello", "arg", 42, -7)
    lb.client.send_text_line("w -Move3D")
    lb.client.send_text_line("s a=b")
    assert lb.client.send_remote_command("Ping", "x", 123456)
    lb.run(60, until=lambda: (len([e for e in lb.client_events if isinstance(e, TextChannelMessage)]) == 2
                              and any(isinstance(e, TextReceived) for e in lb.server_events)
                              and any(isinstance(e, RemoteCommandReceived) for e in lb.server_events)
                              and any(isinstance(e, RemoteCommand) and e.name == "Hello" for e in lb.client_events)))
    msgs = [e.message for e in lb.client_events if isinstance(e, TextChannelMessage)]
    assert [(m.s1, m.s2, m.text) for m in msgs] == [("", "events", big), ("weap", "set", "flag=1")]
    cmd = [e for e in lb.client_events if isinstance(e, RemoteCommand) and e.name == "Hello"]
    assert cmd[0].args == ["arg", 42, -7]
    texts = [e for e in lb.server_events if isinstance(e, TextReceived)]
    assert len(texts) == 1 and texts[0].s2 == "events" and texts[0].text == "w -Move3D\ns a=b"
    rc = [e for e in lb.server_events if isinstance(e, RemoteCommandReceived)]
    assert len(rc) == 1 and rc[0].name == "Ping" and rc[0].args == ("x", 123456)


@pytest.mark.parametrize("loss,dup,reorder", CHANNELS)
def test_client_movement_reaches_the_host_and_a_teleport_reaches_the_client(loss, dup, reorder):
    lb = Loopback(loss, dup, reorder, seed=8)
    _connected(lb)
    lb.client_events.clear()
    lb.client.set_position((12.5, 3.25, 41.0))
    lb.run(30, until=lambda: any(isinstance(e, ClientUpdate) and e.position == (12.5, 3.25, 41.0)
                                 for e in lb.server_events))
    ups = [e for e in lb.server_events if isinstance(e, ClientUpdate) and e.position == (12.5, 3.25, 41.0)]
    assert ups and lb.server.player.position == (12.5, 3.25, 41.0)
    lb.server.update_player(position=(50.0, 60.0, 70.0))
    lb.run(30, until=lambda: lb.client.ghosts[lb.client.control_index].state.position == (50.0, 60.0, 70.0))
    assert lb.client.ghosts[lb.client.control_index].state.position == (50.0, 60.0, 70.0)


def test_warm_cache_gets_only_the_chunks_whose_stamp_differs():
    chunks = hills().compile().chunks
    stamps = [chunks[(i % 16, i // 16)].stamp for i in range(256)]
    stale = [5, 77, 200]
    for i in stale:
        stamps[i] ^= 1
    stamps[9] = 0
    lb = Loopback(client_kw=dict(terrain_stamps=stamps), seed=3)
    _connected(lb)
    lb.run(3)
    got = sorted(e.y * 16 + e.x for e in lb.client_events if isinstance(e, TerrainChunkReceived))
    assert got == sorted(stale + [9])
    assert [e.chunks_wanted for e in lb.server_events if isinstance(e, TerrainRequested)] == [4]


def test_scene_without_terrain_does_not_hold_phase2():
    lb = Loopback(scene=small_scene(terrain=False), seed=2)
    _connected(lb)
    assert not [e for e in lb.client_events if isinstance(e, TerrainChunkReceived)]
    assert lb.now < 3.0 and not lb.server.mission_hold_expired


def test_phase2_hold_cap_releases_the_mission_while_chunks_still_stream_exactly_once():
    lb = Loopback(seed=5, server_kw=dict(hold_cap_s=0.4))
    lb.run(60, until=lambda: lb.client.login_step == 6)
    assert lb.client.login_step == 6 and lb.server.mission_hold_expired
    assert lb.server.terrain_pending > 0                         # released before the terrain finished
    lb.run(30, until=lambda: lb.server.terrain_pending == 0)
    chunks = [(e.x, e.y) for e in lb.client_events if isinstance(e, TerrainChunkReceived)]
    assert len(chunks) == 256 and len(set(chunks)) == 256


def test_a_repeated_connect_request_is_answered_with_the_same_accept():
    lb = Loopback(seed=1)
    lb.run(0.5)
    assert lb.server is not None
    req = lb.server.request
    from reborn_protocol.link3d import oob
    from reborn_protocol.link3d.server_handshake import challenge_digest, time_bucket
    from link3d_server_support import ADDRESS, SECRET
    again = oob.encode_connect_request(req.sequence, challenge_digest(SECRET, ADDRESS, time_bucket(lb.now)),
                                       req.game, 24, req.password, req.args)
    first = lb.server
    lb.c2s.send(again, lb.now)
    lb.run(0.2)
    assert lb.server is first and lb.client.state is LinkState.CONNECTED


def test_idle_link_sends_one_keepalive_a_second_and_never_two_per_instant():
    lb = Loopback(seed=1)
    _connected(lb)
    lb.run(8.0)                                                  # let the stream finish and acks settle
    t0 = lb.now
    n0 = len(lb.server_datagrams)
    lb.run(10.0)
    window = [t for t, _ in lb.server_datagrams[n0:] if t > t0]
    assert 9 <= len(window) <= 12, len(window)
    gaps = [b - a for a, b in zip(window, window[1:])]
    assert min(gaps) >= 0.05 - 1e-9
    assert lb.client.state is LinkState.CONNECTED and lb.server.state is ServerLinkState.LINKED


def test_a_silent_client_is_closed_after_30_seconds_with_a_disconnect():
    lb = Loopback(seed=1)
    _connected(lb)
    lb.run(3.0)
    # The client stops talking: drop its datagrams.
    lb.c2s.loss = 1.0
    t0 = lb.now
    lb.run(40.0, until=lambda: lb.server.state is ServerLinkState.CLOSED)
    assert lb.server.state is ServerLinkState.CLOSED and 29.0 < lb.now - t0 < 34.0
    closed = [e for e in lb.server_events if isinstance(e, LinkClosed)]
    assert len(closed) == 1 and closed[0].reason == "timed out"
    lb.run(1.0)
    assert any(isinstance(e, Disconnected) for e in lb.client_events)
    assert lb.server.poll(lb.now) == [] and lb.server.datagram_received(b"\x01\x02\x03", lb.now) is None


def test_a_client_that_never_sends_data_is_closed_after_10_seconds():
    from reborn_protocol.link3d import oob
    from reborn_protocol.link3d.server_link import ServerLink
    req = oob.decode_oob(oob.encode_connect_request(0x400, (0, 0, 0, 0), oob.GAME_STRING, 24, "", ("guest", "")))
    link = ServerLink(req, 100.0, small_scene(False))
    assert link.poll(105.0) == [] and link.state is ServerLinkState.LINKED
    out = link.poll(110.5)
    assert link.state is ServerLinkState.CLOSED and len(out) == 1 and oob.decode_oob(out[0]).sequence == 0x400


def test_client_disconnect_closes_the_server_link():
    lb = Loopback(seed=1)
    _connected(lb)
    lb.client.disconnect("bye")
    lb.run(1.0, until=lambda: lb.server.state is ServerLinkState.CLOSED)
    assert lb.server.state is ServerLinkState.CLOSED
    assert [e.reason for e in lb.server_events if isinstance(e, LinkClosed)] == ["the client disconnected"]


def test_server_close_sends_a_disconnect_the_client_sees():
    lb = Loopback(seed=1)
    _connected(lb)
    lb.server.close("shutting down")
    lb.run(1.0)
    assert lb.client.state is LinkState.CLOSED
    assert [e.reason for e in lb.client_events if isinstance(e, Disconnected)] == ["shutting down"]
