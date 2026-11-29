"""Helpers for the server-role tests: a small scene, a lossy in-memory channel and a loopback of
our client Link3D against ServerLink with injected time (no sockets, no sleeping)."""
import heapq
import math
import random
from typing import Any, Dict, List, Optional, Tuple

from reborn_protocol.link3d import Link3D, oob
from reborn_protocol.link3d.scene import Scene, SceneObject, SkySpec, SunSpec, TerrainSpec
from reborn_protocol.link3d.server_handshake import (accept_packet, challenge_response, parse_connect_request,
                                                     time_bucket)
from reborn_protocol.link3d.server_link import ServerLink

SECRET = b"s" * 32
ADDRESS = ("127.0.0.1", 40001)

_TERRAIN: Optional[TerrainSpec] = None


def hills() -> TerrainSpec:
    """Rolling hills, built once per test session (compiling 256 chunks takes about a second)."""
    global _TERRAIN
    if _TERRAIN is None:
        heights = [[30 + 18 * math.sin((x - 128) / 20.0) * math.cos((y - 128) / 24.0) for x in range(256)]
                   for y in range(256)]
        materials = [[0 if h < 20 else (1 if h < 40 else 2) for h in row] for row in heights]
        _TERRAIN = TerrainSpec(heights, materials, ("g_water.png", "g_grass.png", "g_rock.png"))
    return _TERRAIN


def small_scene(terrain: bool = True) -> Scene:
    objs = [SceneObject("crate%d" % i, name="Crate%d" % i, shape="crate.dts", position=(4.0 * i, 8.0, 1.0))
            for i in range(3)]
    return Scene(terrain=hills() if terrain else None, sun=SunSpec(), sky=SkySpec(), objects=objs,
                 spawn=(10.0, 10.0, 40.0), player_shape="player.dts")


class LossyChannel:
    """One direction: seeded drop / duplicate / reorder with a base latency, delivered by time."""

    def __init__(self, rng: random.Random, loss: float = 0.0, dup: float = 0.0, reorder: float = 0.0,
                 latency: float = 0.02):
        self.rng, self.loss, self.dup, self.reorder, self.latency = rng, loss, dup, reorder, latency
        self._heap: List[Tuple[float, int, bytes]] = []
        self._n = 0
        self.sent = self.dropped = 0
        self.log: List[bytes] = []

    def send(self, data: bytes, now: float) -> None:
        self.sent += 1
        self.log.append(data)
        if self.rng.random() < self.loss:
            self.dropped += 1
            return
        copies = 2 if self.rng.random() < self.dup else 1
        for _ in range(copies):
            delay = self.latency + (self.rng.random() * 0.12 if self.rng.random() < self.reorder else 0.0)
            self._n += 1
            heapq.heappush(self._heap, (now + delay, self._n, data))

    def due(self, now: float) -> List[bytes]:
        out = []
        while self._heap and self._heap[0][0] <= now:
            out.append(heapq.heappop(self._heap)[2])
        return out


class Loopback:
    """Our client against a ServerLink the way an endpoint would drive them."""

    def __init__(self, loss: float = 0.0, dup: float = 0.0, reorder: float = 0.0, seed: int = 1,
                 scene: Optional[Scene] = None, account: str = "tester", client_kw: Optional[Dict[str, Any]] = None,
                 server_kw: Optional[Dict[str, Any]] = None):
        rng = random.Random(seed)
        self.c2s = LossyChannel(rng, loss, dup, reorder)
        self.s2c = LossyChannel(rng, loss, dup, reorder)
        self.scene = scene if scene is not None else small_scene()
        self.client = Link3D(account, nickname="Tess", password="pw", **(client_kw or {}))
        self.server: Optional[ServerLink] = None
        self.now = 0.0
        self.server_events: List[Any] = []
        self.client_events: List[Any] = []
        self.server_datagrams: List[Tuple[float, int]] = []
        self.server_kw = server_kw or {}
        self.client.start(0.0)

    def _server_oob(self, data: bytes) -> None:
        if data[:1] == bytes([oob.DISCONNECT]) and self.server is not None:   # the endpoint routes it to the link
            self.server.datagram_received(data, self.now)
            return
        reply = challenge_response(data, SECRET, ADDRESS, time_bucket(self.now))
        if reply is not None:
            self.s2c.send(reply, self.now)
            return
        decision = parse_connect_request(data, SECRET, ADDRESS, time_bucket(self.now))
        if decision is None:
            return
        if decision.reply is not None:
            self.s2c.send(decision.reply, self.now)
        elif decision.request is not None:
            if self.server is None:
                self.server = ServerLink(decision.request, self.now, self.scene, address=ADDRESS,
                                         **self.server_kw)
            self.s2c.send(self.server.accept, self.now)

    def step(self, dt: float = 0.01) -> None:
        self.now = round(self.now + dt, 6)
        for d in self.c2s.due(self.now):
            if oob.is_oob(d):
                self._server_oob(d)
            elif self.server is not None:
                self.server.datagram_received(d, self.now)
        for d in self.s2c.due(self.now):
            self.client.datagram_received(d, self.now)
        for d in self.client.poll(self.now):
            self.c2s.send(d, self.now)
        if self.server is not None:
            for d in self.server.poll(self.now):
                self.server_datagrams.append((self.now, len(d)))
                self.s2c.send(d, self.now)
            self.server_events += self.server.drain_events()
        self.client_events += self.client.drain_events()

    def run(self, seconds: float, until=None) -> None:
        end = self.now + seconds
        while self.now < end:
            self.step()
            if until is not None and until():
                return
