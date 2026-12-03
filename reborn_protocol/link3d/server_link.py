"""One client's 3D link, server side: the notify layer, mission, ghosts and text channel in one object.

Sans-IO like :class:`~.link.Link3D`: no sockets, clocks or threads. The endpoint creates a
:class:`ServerLink` once a connect request passed :mod:`.server_handshake` and the host paired it
with a logged-in player, answers with :attr:`ServerLink.accept` (again for a repeated request),
then calls::

    link.datagram_received(data, now)     # data-link packets and the client's disconnect
    out = link.poll(now)                  # at most one datagram per call
    events = link.drain_events()          # typed events for the host

and feeds the world in with :meth:`set_scene`, :meth:`upsert_object`, :meth:`remove_object`,
:meth:`send_text` and :meth:`send_remote_command`. The client is untrusted: a datagram that cannot
be decoded is dropped and counted in :attr:`ServerLink.stats`, never raised; events per packet,
held events, BigData transfers and terrain requests are capped (:mod:`.limits`); everything the
server writes stays under 16384 bits per event and per ghost payload. Rate limiting by address
belongs to the endpoint (it can call :func:`~.server_handshake.prevalidate_oob` first).

Pacing: one data packet per 50 ms (400 bytes) when there is something to send, one per second when idle,
never more than 30 data packets unacknowledged. A client that asks for a rate in a data packet (the
update delay and packet size of the engine family's rate-changed block, 10 bits each; the real 5.12
client asks 32 ms / 450 bytes once, as its "max rate") is served at that rate once the first packet of
ours was acknowledged, clamped to :data:`MIN_DELAY_MS`..:data:`MAX_DELAY_MS` and
:data:`MIN_PACKET_BYTES`..:data:`MAX_PACKET_BYTES`. A host that polls more slowly than the negotiated
interval gets up to :data:`MAX_BURST` datagrams per ``poll``, never more than the schedule allows. A
client that asks for nothing, or any client before its first acknowledgement, gets exactly 400 bytes per
50 ms and one datagram per ``poll``.

Modified port of the per-client server logic of ``g3dmini.py`` (Apache-2.0, see NOTICE at the
repository root; upstream file: third-party/Graal_analysis/graal3d/examples/g3dmini/g3dmini.py).
"""
from __future__ import annotations

import enum
import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Deque, Dict, Hashable, List, Optional, Set, Tuple, Union

from . import oob
from .bigdata import BigDataReassembler, InflateBudget, TextMessage, encode_text_message
from .bitstream import BitReader, BitWriter, DecodeError
from .events import (BIGDATA_CHUNK, BIGDATA_START, NET_STRING, REMOTE_COMMAND, TERRAIN_REQUEST, BigDataChunkEvent,
                     BigDataStartEvent, EventFramingError, EventSender, GuaranteedReceiver, NetStringEvent,
                     RemoteCommandEvent, TerrainRequestEvent, UnknownEvent, encode_remote_command,
                     encode_terrain_chunk_event, read_event_list_header, read_event_payload)
from .gamesection import read_client_game_section, write_server_game_section
from .ghostmgr import GhostManager
from .limits import (CLIENT_TEXT_COMPRESSION, MAX_FIELD_OF_VIEW, MAX_CLIENT_EVENTS_PER_PACKET, MAX_CLIENT_INFLATE_BURST,
                     MAX_CLIENT_INFLATE_PER_S, MAX_CLIENT_TEXT_BYTES, MAX_CLIENT_TEXT_INFLATED, MAX_COMMAND_ARGS,
                     MAX_COORDINATE, MAX_DATAGRAM_BYTES, MAX_IN_FLIGHT, MAX_OUT_EVENTS, MAX_PENDING_EVENTS,
                     MAX_SERVER_DATAGRAM_BYTES, MAX_WRITE_BITS, TERRAIN_REQUEST_BITS)
from .mission import PHASE1_ACK, PHASE2_ACK, Control, MissionServer, Phase
from .objects import (CameraState, GameObjectState, SkyState, SunState, TerrainBlockState, Vec3,
                      full_game_object_mask, section_bit, write_camera_update, write_game_object_update,
                      write_sky_update, write_sun_update, write_terrain_block_update, write_water_block_update,
                      REPLICATOR_PART, ReplicatorState, write_replicator_update)
from .packets import PT_ACK, PT_DATA, PT_PING, PacketState, SentPacket, read_header, write_header
from . import textproto
from .scene import (FLAG_PLAYER, CompiledTerrain, Scene, SceneObject, clean_text, clean_vec, facing, finite,
                    PreparedObject, ReplicatorSpec, WaterSpec, object_state, prepare_object, replicator_state, validate_replicator,
                    validate_scene, validate_water, water_state)
from .server_handshake import EVENT_CLASSES, EVENT_IDS, OBJECT_IDS, accept_packet

# Timing, seconds.
SEND_INTERVAL_S = 0.05
KEEPALIVE_S = 1.0
SILENCE_TIMEOUT_S = 30.0
FIRST_DATA_TIMEOUT_S = 10.0
#: The datagram budget the ghost section works to (bytes) and the share events may use of it.
PACKET_BYTES = 400
EVENT_SHARE = 0.6
EVENT_BUDGET_BITS = int(PACKET_BYTES * 8 * EVENT_SHARE)
#: What a client may negotiate. The engine family derives the delay as 1024 / rate with 1..32 packets a
#: second to the client and clamps the packet size to 100..450 (the reference notes
#: third-party/Graal_analysis/torque/stock-tge-reference-mbg-2026-11-25.md:50-52 and
#: third-party/Graal_analysis/graal3d/torque-engine-4x.md:113-117). The wire fields are int10 each
#: (third-party/Graal_analysis/torque/udp-session.md:228-235). Our own ceiling on top is
#: ``MAX_SERVER_DATAGRAM_BYTES`` (1200), not reached because the engine clamp is lower.
MIN_DELAY_MS = 32
MAX_DELAY_MS = 1023
MIN_PACKET_BYTES = 100
MAX_PACKET_BYTES = 450
#: Datagrams one ``poll`` may return when the host polls slower than the negotiated interval.
MAX_BURST = 2
#: Terrain chunk events kept queued ahead of the sender at any time.
TERRAIN_QUEUE_AHEAD = 24
#: Terrain requests answered per link (a repeated request would re-stream 256 chunks).
MAX_TERRAIN_REQUESTS = 1

_TRANSFORM = section_bit(5)
_CHAT = section_bit(9)
_SHAPE = section_bit(3)
_NICK = section_bit(12)
_CLIENT_SECTIONS = _TRANSFORM | _CHAT | _SHAPE | _NICK
_ALLOWED_FROM_CLIENT = frozenset((NET_STRING, REMOTE_COMMAND, BIGDATA_START, BIGDATA_CHUNK, TERRAIN_REQUEST))


# -- typed events for the host -------------------------------------------------------------


@dataclass
class ClientUpdate:
    """The client moved or changed its own object. ``sections`` are the GameObject sections that
    changed (transform 5, shape 3, chat 9, nickname 12; the others are ignored); ``player`` is a
    copy of the link's player object with the sanitised new values."""

    position: Vec3
    sections: int
    player: SceneObject


@dataclass
class ClientCameraUpdate:
    """The client flies its Camera: the control index it reported names the link's camera ghost. ``sections``
    are the sections read that matter here (transform 5); position, axis and angle are the sanitised values.
    The camera ghost itself is left as it is."""

    position: Vec3
    axis: Vec3
    angle: float
    sections: int


@dataclass
class RemoteCommandReceived:
    name: str
    args: Tuple[Union[str, int, None], ...]


@dataclass
class TextReceived:
    s1: str
    s2: str
    s3: str
    data: bytes

    @property
    def text(self) -> str:
        return self.data.decode("latin-1")


@dataclass
class TerrainRequested:
    chunks_wanted: int


@dataclass
class MissionProgress:
    step: str   # "started", "phase1_acked", "phase2_sent", "phase2_acked", "control_delivered"


@dataclass
class LinkClosed:
    reason: str


ServerEvent = Union[ClientUpdate, ClientCameraUpdate, RemoteCommandReceived, TextReceived, TerrainRequested, MissionProgress, LinkClosed]


class ServerLinkState(enum.Enum):
    LINKED = "linked"
    CLOSED = "closed"


@dataclass
class ServerLinkStats:
    malformed: int = 0           # datagrams that could not be decoded
    malformed_body: int = 0      # valid header, malformed body
    undecodable: int = 0         # packets whose game section or event lists could not be framed (not acknowledged)
    dropped: int = 0             # wrong link, outside the window, wrong state
    oversize: int = 0
    duplicates: int = 0
    bad_events: int = 0          # payloads that failed to decode
    unexpected_events: int = 0   # event classes a client never sends, or ones we do not know
    too_many_events: int = 0
    bad_terrain_requests: int = 0
    ignored_terrain_requests: int = 0
    text_refused: int = 0        # client BigData over the size caps, in a refused compression mode, or past the inflate cap
    text_budget_dropped: int = 0  # compressed client text dropped by the per-link inflate budget
    bad_position: int = 0
    bad_control_index: int = 0
    refused_events: int = 0      # events the server could not queue (queue cap, size)
    events_overflowed: int = 0
    internal_errors: int = 0     # an unexpected exception inside datagram_received (a bug)


class _ObjectGhost:
    class_name = "GameObject"

    def __init__(self, state: GameObjectState) -> None:
        self.state = state

    def full_mask(self) -> int:
        return full_game_object_mask(self.state)

    def write(self, w: BitWriter, mask: int) -> None:
        write_game_object_update(w, self.state, mask)


class _CameraGhost(_ObjectGhost):
    class_name = "Camera"

    def write(self, w: BitWriter, mask: int) -> None:
        write_camera_update(w, CameraState(object=self.state), mask)


class _WholeGhost:
    """Terrain block, Sun and Sky: always written whole."""

    def __init__(self, class_name: str, state: Any, writer: Any) -> None:
        self.class_name = class_name
        self.state = state
        self._writer = writer

    def full_mask(self) -> int:
        return 1

    def write(self, w: BitWriter, mask: int) -> None:
        self._writer(w, self.state)


class _ReplicatorGhost:
    """A replicator: a create carries every section and the replicator part; an update carries the
    changed GameObject sections and, when any replicator field changed, the part."""

    def __init__(self, class_name: str, state: ReplicatorState) -> None:
        self.class_name = class_name
        self.state = state

    def full_mask(self) -> int:
        return full_game_object_mask(self.state.object) | REPLICATOR_PART

    def write(self, w: BitWriter, mask: int) -> None:
        write_replicator_update(w, self.state, mask)


def diff_sections(old: GameObjectState, new: GameObjectState) -> int:
    """The GameObject sections whose values differ."""
    m = 0
    if old.name != new.name:
        m |= section_bit(1)
    if old.scale != new.scale:
        m |= section_bit(2)
    if old.shape != new.shape:
        m |= _SHAPE
    if old.skin != new.skin:
        m |= section_bit(4)
    if (old.position, old.axis, old.angle) != (new.position, new.axis, new.angle):
        m |= _TRANSFORM
    if old.chat != new.chat:
        m |= _CHAT
    if (old.nickname, old.nick_color) != (new.nickname, new.nick_color):
        m |= _NICK
    if old.flags != new.flags:
        m |= section_bit(13)
    return m


def without_object(s: ReplicatorState) -> ReplicatorState:
    """``s`` without its GameObject part: what the replicator section of an update would carry."""
    return replace(s, object=GameObjectState())


def _finite_vec(v: Vec3, limit: float = MAX_COORDINATE) -> bool:
    return all(math.isfinite(c) and abs(c) <= limit for c in v)


class ServerLink:
    def __init__(self, request: oob.ConnectRequest, now: float, scene: Optional[Scene] = None, *,
                 address: Any = None, hold_cap_s: float = 15.0, accept_camera_reports: bool = False) -> None:
        """``accept_camera_reports``: a client whose control index names the camera ghost is read as flying a
        Camera and surfaces a :class:`ClientCameraUpdate`. Off by default: the link delivers the player as the
        control object, so a report naming the camera is a wrong control index."""
        self._accept_camera_reports = accept_camera_reports
        self.request = request
        self.address = address
        self.connect_sequence = request.sequence & 0xFFFFFFFF
        self.account = clean_text(request.args[0] if request.args else "", 64)
        nick = request.args[1] if len(request.args) > 1 else ""
        self.nickname = clean_text(nick or self.account, 32)
        #: The bytes to send for this connect request, and again for a repeated one.
        self.accept = accept_packet(self.connect_sequence)
        self.state = ServerLinkState.LINKED
        #: The field of view (degrees, 1..179) the client last reported; 0 until it sends one.
        self.client_field_of_view = 0
        self.stats = ServerLinkStats()
        self.tags: List[str] = [""] * 32

        self._pk = PacketState()
        self._sender = EventSender()
        self._receiver = GuaranteedReceiver()
        self._big = BigDataReassembler(CLIENT_TEXT_COMPRESSION, MAX_CLIENT_TEXT_INFLATED,
                                       InflateBudget(MAX_CLIENT_INFLATE_PER_S, MAX_CLIENT_INFLATE_BURST))
        self._mission = MissionServer(hold_cap_s)
        self._ghosts = GhostManager(OBJECT_IDS, budget_bytes=PACKET_BYTES)
        # Negotiated send rate (see the module docstring): what the client asked in its "current" and
        # "max" rate fields, and the pacing in force.
        self._ask_current: Optional[Tuple[int, int]] = None
        self._ask_max: Optional[Tuple[int, int]] = None
        self._send_interval = SEND_INTERVAL_S
        self._packet_bytes = PACKET_BYTES
        self._acked_once = False
        self._rate_frozen = False
        self._due = now
        self._events: Deque[ServerEvent] = deque()
        self._out: List[bytes] = []
        self._scene: Optional[Scene] = None
        self._terrain: Optional[CompiledTerrain] = None
        self._objects: Dict[Hashable, _ObjectGhost] = {}
        self._player = SceneObject("player", name="Player_" + self.account, nickname=self.nickname, flags=FLAG_PLAYER)
        self._player_ghost: Optional[_ObjectGhost] = None
        self._camera_ghost: Optional[_CameraGhost] = None
        self._sun_ghost: Optional[_WholeGhost] = None
        self._sky_ghost: Optional[_WholeGhost] = None
        self._waters: Dict[Hashable, _WholeGhost] = {}
        self._replicators: Dict[Hashable, _ReplicatorGhost] = {}
        self._terrain_todo: Deque[Tuple[int, int]] = deque()
        self._terrain_seqs: Set[int] = set()
        self._terrain_requests = 0
        self._terrain_requested = False
        self._control_seq = -1
        self._next_transfer = 0
        self._started = self._last_heard = self._last_send = now
        self._first_data = False
        self._ack_due = False
        self._closing: Optional[bytes] = None
        if scene is not None:
            self.set_scene(scene, now)

    # -- public API: output ---------------------------------------------------

    def drain_events(self) -> List[ServerEvent]:
        out = list(self._events)
        self._events.clear()
        return out

    @property
    def player(self) -> SceneObject:
        """The link's own player object (a live reference: read it, change it via :meth:`update_player`)."""
        return self._player

    @property
    def phase(self) -> Phase:
        return self._mission.phase

    @property
    def control_state(self) -> Control:
        return self._mission.control

    @property
    def mission_hold_expired(self) -> bool:
        return self._mission.hold_expired

    @property
    def ghost_count(self) -> int:
        return len(self._ghosts)

    @property
    def ghost_refusals(self) -> int:
        return self._ghosts.refused

    def ghost_index(self, key: Hashable) -> Optional[int]:
        """The ghost index of a host object (for hosts and tests)."""
        return self._ghosts.index_of(("obj", key))

    @property
    def terrain_pending(self) -> int:
        """Terrain chunk events not yet delivered (queued or in flight)."""
        return len(self._terrain_todo) + len(self._terrain_seqs)

    @property
    def ghost_creates_waiting(self) -> int:
        """Ghost creates accepted and not yet written to a datagram."""
        return self._ghosts.creates_waiting

    @property
    def ghost_updates_waiting(self) -> int:
        """Ghost updates (sections changed on a ghost the client has) not yet written."""
        return self._ghosts.updates_waiting

    @property
    def ghost_deletes_waiting(self) -> int:
        return self._ghosts.deletes_waiting

    @property
    def events_pending(self) -> int:
        """Guaranteed events queued or in flight."""
        return len(self._sender.pending)

    @property
    def send_interval_s(self) -> float:
        """Seconds between data packets while busy, as negotiated (0.05 until the client asks)."""
        return self._send_interval

    @property
    def packet_bytes(self) -> int:
        """The datagram budget in force, bytes (400 until the client asks)."""
        return self._packet_bytes

    # -- public API: scene ----------------------------------------------------

    def set_scene(self, scene: Scene, now: float = 0.0) -> None:
        """Give the link its world. The first call creates the ghosts (terrain, the player, its
        camera, sun, sky, then the objects); a later call updates sun, sky and objects, and
        refuses a different terrain (make a new link for that). Raises ``ValueError`` for a spec with
        a wrong tuple length or a non-finite number, before anything changes."""
        validate_scene(scene)
        if self._scene is not None:
            if scene.terrain is not self._scene.terrain:
                raise ValueError("the terrain of a live link cannot change")
            self._scene = scene
            self._sync_sun_sky(scene)
            self._sync_waters(scene.waters)
            self._sync_replicators(scene.replicators)
            keep = {o.key for o in scene.objects}
            for key in [k for k in self._objects if k not in keep]:
                self.remove_object(key)
            for o in scene.objects:
                self.upsert_object(o)
            return
        compiled = scene.terrain.compile() if scene.terrain is not None else None
        self._scene = scene
        if scene.terrain is not None:
            self._terrain = compiled
            t = self._terrain
            self._ghosts.add(("terrain",), _WholeGhost("TerrainBlock", TerrainBlockState(
                init=True, name=t.name, square_size=t.square_size, repeat=t.repeat), write_terrain_block_update))
        spawn = clean_vec(scene.spawn)
        self._player.position = spawn
        self._player.shape = scene.player_shape
        self._player_ghost = _ObjectGhost(object_state(self._player))
        self._ghosts.add(("player",), self._player_ghost)
        cam_at = (spawn[0] + finite(scene.camera_offset[0]), spawn[1] + finite(scene.camera_offset[1]),
                  spawn[2] + finite(scene.camera_offset[2]))
        pos, axis, angle = facing(cam_at, spawn)
        cam = SceneObject("camera", name="Camera_" + self.account, position=pos, axis=axis, angle=angle, flags=0)
        self._camera_ghost = _CameraGhost(object_state(cam))
        self._ghosts.add(("camera",), self._camera_ghost)
        self._sync_sun_sky(scene)
        self._sync_waters(scene.waters)
        self._sync_replicators(scene.replicators)
        for o in scene.objects:
            self.upsert_object(o)

    # -- water (our own client only; the layout is unconfirmed, see write_water_block_update) ----

    def _sync_waters(self, specs: List[WaterSpec]) -> None:
        keep = {k.key for k in specs}
        for key in [k for k in self._waters if k not in keep]:
            self.remove_water(key)
        for k in specs:
            self.upsert_water(k)

    def upsert_water(self, spec: WaterSpec) -> bool:
        """Add a water block, or resend it when its state changed. False when refused (ghost table
        full; counted in :attr:`ghost_refusals`). Raises ``ValueError`` for a malformed spec, before
        anything changes. A block whose writer fails later is counted in ``write_errors`` of the
        ghost manager and dropped, never raised from :meth:`poll`."""
        validate_water(spec)
        st = water_state(spec)
        g = self._waters.get(spec.key)
        if g is not None and self._ghosts.index_of(("water", spec.key)) is None:
            # The ghost manager dropped it (its writer raised, or the entry was oversize): new again.
            del self._waters[spec.key]
            g = None
        if g is None:
            g = _WholeGhost("WaterBlock", st, write_water_block_update)
            if self._ghosts.add(("water", spec.key), g) is None:
                return False
            self._waters[spec.key] = g
            return True
        if g.state != st:
            g.state = st
            self._ghosts.mark(("water", spec.key), 1)
        return True

    def remove_water(self, key: Hashable) -> None:
        if self._waters.pop(key, None) is not None:
            self._ghosts.remove(("water", key))

    def water_created(self, key: Hashable) -> bool:
        """The client acknowledged the create of this water block."""
        return self._ghosts.is_created(("water", key))

    @property
    def water_count(self) -> int:
        """The water blocks actually ghosted (one the ghost manager dropped is not counted)."""
        for key in [k for k in self._waters if self._ghosts.index_of(("water", k)) is None]:
            del self._waters[key]
        return len(self._waters)

    # -- replicators (ground cover; layout from the 5.12 binary notes, see ReplicatorSpec) ----

    def _sync_replicators(self, specs: List[ReplicatorSpec]) -> None:
        keep = {k.key for k in specs}
        for key in [k for k in self._replicators if k not in keep]:
            self.remove_replicator(key)
        for k in specs:
            self.upsert_replicator(k)

    def upsert_replicator(self, spec: ReplicatorSpec) -> bool:
        """Add a replicator (a create), or send an update when its state changed. False when refused
        (ghost table full). Raises ``ValueError`` for a malformed spec, before anything changes. A kind
        change is a new ghost (the class is part of the create)."""
        validate_replicator(spec)
        st = replicator_state(spec)
        key = ("replicator", spec.key)
        g = self._replicators.get(spec.key)
        if g is not None and self._ghosts.index_of(key) is None:
            del self._replicators[spec.key]
            g = None
        if g is not None and g.class_name != spec.kind:
            self.remove_replicator(spec.key)
            g = None
        if g is None:
            g = _ReplicatorGhost(spec.kind, st)
            if self._ghosts.add(key, g) is None:
                return False
            self._replicators[spec.key] = g
            return True
        mask = diff_sections(g.state.object, st.object)
        if without_object(g.state) != without_object(st):
            mask |= REPLICATOR_PART
        g.state = st
        if mask:
            self._ghosts.mark(key, mask)
        return True

    def remove_replicator(self, key: Hashable) -> None:
        if self._replicators.pop(key, None) is not None:
            self._ghosts.remove(("replicator", key))

    def replicator_created(self, key: Hashable) -> bool:
        """The client acknowledged the create of this replicator."""
        return self._ghosts.is_created(("replicator", key))

    @property
    def replicator_count(self) -> int:
        """The replicators actually ghosted (one the ghost manager dropped is not counted)."""
        for key in [k for k in self._replicators if self._ghosts.index_of(("replicator", k)) is None]:
            del self._replicators[key]
        return len(self._replicators)

    @property
    def ghost_write_errors(self) -> int:
        """Ghost payloads whose writer raised (dropped, counted)."""
        return self._ghosts.write_errors

    def _sync_sun_sky(self, scene: Scene) -> None:
        if scene.sun is not None:
            st = SunState(init=True, name=clean_text(scene.sun.name, 64), direction=clean_vec(scene.sun.direction),
                          color=tuple(finite(c, 1e4) for c in scene.sun.color),  # type: ignore[arg-type]
                          ambient=tuple(finite(c, 1e4) for c in scene.sun.ambient))  # type: ignore[arg-type]
            if self._sun_ghost is None:
                self._sun_ghost = _WholeGhost("Sun", st, write_sun_update)
                self._ghosts.add(("sun",), self._sun_ghost)
            elif self._sun_ghost.state != st:
                self._sun_ghost.state = st
                self._ghosts.mark(("sun",), 1)
        if scene.sky is not None:
            from .objects import SkyCloudLayer
            k = scene.sky
            st2 = SkyState(init=True, name=clean_text(k.name, 64), visible_distance=finite(k.visible_distance, 1e6),
                           textures=clean_text(k.textures, 255), fog_color=clean_vec(k.fog_color, 1e4),
                           options=tuple(int(o) & 0xFF for o in k.options),  # type: ignore[arg-type]
                           solid_color=clean_vec(k.solid_color, 1e4),
                           clouds=(SkyCloudLayer(), SkyCloudLayer(), SkyCloudLayer()))
            if self._sky_ghost is None:
                self._sky_ghost = _WholeGhost("Sky", st2, write_sky_update)
                self._ghosts.add(("sky",), self._sky_ghost)
            elif self._sky_ghost.state != st2:
                self._sky_ghost.state = st2
                self._ghosts.mark(("sky",), 1)

    def upsert_object(self, obj: SceneObject) -> bool:
        """Add an object, or update the sections of it that changed. False when refused (table full).
        Raises ``ValueError`` for a malformed object. Same as ``upsert_prepared(prepare_object(obj))``."""
        return self.upsert_prepared(prepare_object(obj))

    def upsert_prepared(self, prepared: PreparedObject) -> bool:
        """:meth:`upsert_object` for an object already built by :func:`~.scene.prepare_object`, so a
        host sending one object to many links validates and cleans it once. False when refused."""
        key, state = prepared.key, prepared.state
        g = self._objects.get(key)
        if g is not None and self._ghosts.index_of(("obj", key)) is None:
            # The ghost manager dropped it (its writer raised, or the entry was oversize): new again.
            del self._objects[key]
            g = None
        if g is None:
            g = _ObjectGhost(state)
            if self._ghosts.add(("obj", key), g) is None:
                return False
            self._objects[key] = g
            return True
        mask = diff_sections(g.state, state)
        g.state = state
        if mask:
            self._ghosts.mark(("obj", key), mask)
        return True

    def remove_object(self, key: Hashable) -> None:
        if self._objects.pop(key, None) is not None:
            self._ghosts.remove(("obj", key))

    def update_player(self, *, position: Optional[Vec3] = None, axis: Optional[Vec3] = None,
                      angle: Optional[float] = None) -> None:
        """The host moves the client's own object (a teleport): the client is told its new transform."""
        if self._player_ghost is None:
            return
        p = self._player
        if position is not None:
            p.position = clean_vec(position)
        if axis is not None:
            p.axis = clean_vec(axis, 1e3)
        if angle is not None:
            p.angle = finite(angle, 1e3)
        new = object_state(p)
        mask = diff_sections(self._player_ghost.state, new)
        self._player_ghost.state = new
        if mask:
            self._ghosts.mark(("player",), mask)

    # -- public API: text and commands ----------------------------------------

    def send_text(self, s1: str, s2: str, s3: str, data: Union[str, bytes]) -> bool:
        """Send a text-channel message (flags, weapons, ...) as BigData. False when it does not fit the queue."""
        raw = data if isinstance(data, bytes) else data.encode("latin-1", "replace")
        events = encode_text_message(self._next_transfer & 0xFFFF, s1, s2, s3, raw)
        if len(self._sender.pending) + len(events) > MAX_OUT_EVENTS - 64 or any(p.pos > MAX_WRITE_BITS for _, p in events):
            self.stats.refused_events += 1
            return False
        self._next_transfer += 1
        for name, payload in events:
            self._sender.queue(name, payload)
        return True

    def send_message(self, msg: "textproto.WireText") -> bool:
        """Send a :class:`textproto.WireText` built by one of its ``build_*`` helpers."""
        return self.send_text(msg.s1, msg.s2, msg.s3, msg.data)

    @staticmethod
    def parse_text_message(event: Any) -> "Union[textproto.ParsedLines, textproto.Refusal]":
        """Typed reading of a :class:`TextReceived` a client sent (``events`` only)."""
        return textproto.parse_client_message(event)

    def send_remote_command(self, name: str, *args: Union[str, int, None]) -> bool:
        try:
            payload = encode_remote_command((name,) + args)
        except ValueError:
            self.stats.refused_events += 1
            return False
        return self._queue_event("RemoteCommandEvent", payload)

    def close(self, reason: str = "") -> None:
        """Send the disconnect and close the link (the datagram goes out at the next ``poll``)."""
        if self.state is ServerLinkState.CLOSED:
            return
        self._closing = oob.encode_disconnect(self.connect_sequence, reason[:64])
        self._finish(reason or "closed by the server")

    # -- receive --------------------------------------------------------------

    def datagram_received(self, data: bytes, now: float) -> None:
        """Process one datagram from the paired address. Never raises: bad input is dropped and counted."""
        try:
            self._receive(bytes(data), now)
        except DecodeError:
            self.stats.malformed += 1
        except Exception:  # pragma: no cover - a bug; counted so tests can assert zero
            self.stats.internal_errors += 1

    def _receive(self, data: bytes, now: float) -> None:
        if not data or self.state is ServerLinkState.CLOSED:
            return
        if len(data) > MAX_DATAGRAM_BYTES:
            self.stats.oversize += 1
            return
        if oob.is_oob(data):
            if data[0] == oob.DISCONNECT and 7 <= len(data) <= 300:
                pkt = oob.decode_oob(data)
                if isinstance(pkt, oob.Disconnect) and pkt.sequence == self.connect_sequence:
                    self._finish("the client disconnected")
                    return
            self.stats.dropped += 1
            return
        self._on_data(data, now)

    def _on_data(self, data: bytes, now: float) -> None:
        r = BitReader(data)
        h = read_header(r)
        if h.connect_bit != (self.connect_sequence & 1):
            self.stats.dropped += 1
            return
        widened = self._pk.widen(h)
        if widened is None:
            self.stats.dropped += 1
            return
        seq, ack = widened
        self._last_heard = now
        self._big.budget.begin_datagram(now)  # type: ignore[union-attr]
        delivered, lost = self._pk.notify(ack, h.mask, 8 * h.ack_bytes)
        self._on_notified(delivered, lost)
        advance = self._pk.note_received(seq)
        if h.ptype == PT_PING:
            self._ack_due = True
            return
        if h.ptype != PT_DATA:
            return
        if advance == 0:
            self.stats.duplicates += 1
            return
        r.reset_strings()
        acknowledge = True
        try:
            self._read_body(r, now)
        except EventFramingError:
            acknowledge = False   # leave it unacknowledged: the client's resend is then taken in full
            self.stats.malformed_body += 1
            self.stats.undecodable += 1
        except DecodeError:
            self.stats.malformed_body += 1
        if acknowledge:
            self._pk.recv_mask |= 1
        self._ack_due = True
        if not self._first_data:
            self._first_data = True
            self._mission.client_started()
            self._emit(MissionProgress("started"))

    def _on_notified(self, delivered: List[SentPacket], lost: List[SentPacket]) -> None:
        if delivered and not self._acked_once:
            self._acked_once = True
            self._apply_rate()
        for p in delivered:
            self._ghosts.notify(p.seq, True)
            for e in p.events:
                self._terrain_seqs.discard(e.seq)
            if p.seq == self._control_seq and self._mission.control_notified(True):
                self._emit(MissionProgress("control_delivered"))
                if self._sky_ghost is not None and self._mission.take_sky_resend():
                    self._ghosts.mark(("sky",), 1)
        for p in lost:
            self._ghosts.notify(p.seq, False)
            if p.seq == self._control_seq:
                self._mission.control_notified(False)
        self._sender.requeue_lost([e for p in lost for e in p.events])

    def _read_body(self, r: BitReader, now: float) -> None:
        # Nothing of the packet is applied unless the game section and both event lists parse.
        try:
            ask_current = (r.bits(10), r.bits(10)) if r.flag() else None  # update delay ms, packet bytes
            ask_max = (r.bits(10), r.bits(10)) if r.flag() else None
            own = (self._player_ghost.state.copy() if self._player_ghost is not None else GameObjectState())
            cam_index = self._ghosts.index_of(("camera",)) if self._camera_ghost is not None and self._accept_camera_reports else None
            cg = read_client_game_section(
                r, own, camera_index=cam_index,
                camera_own=(self._camera_ghost.state.copy()
                            if self._camera_ghost is not None and self._accept_camera_reports else None))
            loose, held = self._read_event_sections(r)
        except DecodeError as e:
            raise EventFramingError(str(e)) from e
        if (ask_current is not None or ask_max is not None) and not self._rate_frozen:
            # Honoured once: the first rate block of an accepted data packet, then frozen for the life of
            # the link (the real client sends it only in its first packet; an off-path forger that lands
            # one packet must not be able to re-pace the link). Later blocks are parsed and ignored.
            self._rate_frozen = True
            self._ask_current, self._ask_max = ask_current, ask_max
            self._apply_rate()
        self._apply_client_state(cg, own, now)
        for ev in loose:
            self._deliver(ev, now)
        for seq, ev in held:
            self._receiver.hold(seq, ev)
        for ev in self._receiver.pop_ready():
            self._deliver(ev, now)

    def _apply_rate(self) -> None:
        """Turn the client's asks into the pacing: the slower delay and the smaller size of the fields it
        sent, clamped. Nothing is honoured before one of our packets was acknowledged (a spoofed address
        gets the default pacing), and a client that asked nothing keeps the default."""
        asks = [a for a in (self._ask_current, self._ask_max) if a is not None]
        if not asks or not self._acked_once:
            return
        delay = max(MIN_DELAY_MS, min(MAX_DELAY_MS, max(a[0] for a in asks)))
        size = max(MIN_PACKET_BYTES, min(MAX_PACKET_BYTES, MAX_SERVER_DATAGRAM_BYTES, min(a[1] for a in asks)))
        self._send_interval = delay / 1000.0
        self._packet_bytes = size
        self._ghosts.set_budget_bytes(size)

    def _read_event_sections(self, r: BitReader) -> Tuple[List[Any], List[Tuple[int, Any]]]:
        count = 0
        loose: List[Any] = []
        held: List[Tuple[int, Any]] = []
        for guaranteed in (False, True):
            prev = -2
            while r.flag():
                count += 1
                if count > MAX_CLIENT_EVENTS_PER_PACKET:
                    self.stats.too_many_events += 1
                    raise DecodeError("too many events in one packet")
                seq, cid, length = read_event_list_header(r, guaranteed, prev, self._receiver)
                sub = r.window(length)
                ev = self._decode_event(sub, cid, length)
                r.adopt(sub)
                if guaranteed:
                    held.append((seq, ev))
                    prev = seq
                else:
                    loose.append(ev)
        return loose, held

    def _decode_event(self, sub: BitReader, class_id: int, length: int) -> Any:
        name = EVENT_CLASSES.get(class_id, "")
        if name not in _ALLOWED_FROM_CLIENT:
            self.stats.unexpected_events += 1
            return UnknownEvent(class_id, name, length)
        if name == TERRAIN_REQUEST and length != TERRAIN_REQUEST_BITS:
            self.stats.bad_terrain_requests += 1
            return UnknownEvent(class_id, name, length, malformed=True)
        start = sub.pos
        try:
            return read_event_payload(sub, class_id, name, length)
        except DecodeError:
            self.stats.bad_events += 1
            sub.seek(start)
            return UnknownEvent(class_id, name, length, malformed=True)

    # -- the client's game section and events ----------------------------------

    def _apply_client_state(self, cg: Any, own: GameObjectState, now: float) -> None:
        if cg.fov is not None and cg.fov > 0:
            self.client_field_of_view = min(cg.fov, MAX_FIELD_OF_VIEW)
        if self._mission.control is not Control.DELIVERED or self._player_ghost is None:
            return  # before the control object the client sends zeros and an echo of its shape
        if cg.camera and cg.control_index == self._ghosts.index_of(("camera",)):
            self._apply_client_camera(cg, cg.state)
            return
        if cg.control_index is not None and cg.control_index != self._ghosts.index_of(("player",)):
            self.stats.bad_control_index += 1
            return
        p = self._player
        changed = 0
        sections = (cg.own_sections or 0) & _CLIENT_SECTIONS
        if sections & _TRANSFORM:
            if _finite_vec(own.position) and _finite_vec(own.axis, 1e3) and math.isfinite(own.angle) \
                    and abs(own.angle) <= 1e3:
                p.position, p.axis, p.angle = own.position, own.axis, own.angle
                changed |= _TRANSFORM
            else:
                self.stats.bad_position += 1
        if sections & _CHAT:
            p.chat = clean_text(own.chat, 200)
            changed |= _CHAT
        if sections & _SHAPE:
            p.shape = clean_text(own.shape, 128)
            changed |= _SHAPE
        if sections & _NICK:
            p.nickname = clean_text(own.nickname, 32)
            p.nick_color = tuple(c & 0xFF for c in own.nick_color)  # type: ignore[assignment]
            changed |= _NICK
        pos = cg.position
        if pos != (0.0, 0.0, 0.0):
            if _finite_vec(pos):
                if pos != p.position:
                    p.position = pos
                    changed |= _TRANSFORM
            else:
                self.stats.bad_position += 1
        if changed:
            # The ghost snapshot follows silently: the client already shows its own object.
            self._player_ghost.state = object_state(p)
            self._emit(ClientUpdate(p.position, changed, replace(p)))

    def _apply_client_camera(self, cg: Any, own: GameObjectState) -> None:
        sections = (cg.own_sections or 0) & _TRANSFORM
        if not sections:
            return
        if _finite_vec(own.position) and _finite_vec(own.axis, 1e3) and math.isfinite(own.angle) \
                and abs(own.angle) <= 1e3:
            self._emit(ClientCameraUpdate(own.position, own.axis, own.angle, sections))
        else:
            self.stats.bad_position += 1

    def _deliver(self, ev: Any, now: float) -> None:
        if isinstance(ev, NetStringEvent):
            self.tags[ev.tag_id & 31] = ev.text
        elif isinstance(ev, RemoteCommandEvent):
            args: List[Union[str, int, None]] = []
            for code, v in ev.args:
                args.append(self.tags[v & 31] if code == 2 and isinstance(v, int) else v)  # type: ignore[operator]
            if not args:
                return
            name = str(args[0])
            was = self._mission.phase
            if self._mission.on_command(name, now):
                if name == PHASE1_ACK and was is Phase.PHASE1_SENT:
                    self._emit(MissionProgress("phase1_acked"))
                elif name == PHASE2_ACK and was is Phase.PHASE2_SENT:
                    self._emit(MissionProgress("phase2_acked"))
                return
            self._emit(RemoteCommandReceived(name, tuple(args[1:])))
        elif isinstance(ev, BigDataStartEvent):
            if ev.total > MAX_CLIENT_TEXT_BYTES:
                self.stats.text_refused += 1
                return
            self._text(self._big_call(self._big.start, ev))
        elif isinstance(ev, BigDataChunkEvent):
            self._text(self._big_call(self._big.chunk, ev))
        elif isinstance(ev, TerrainRequestEvent):
            self._on_terrain_request(ev)

    def _big_call(self, fn: Any, ev: Any) -> Optional[TextMessage]:
        big = self._big
        before = (big.refused_mode + big.overflow, big.budget_dropped)
        msg = fn(ev)
        self.stats.text_refused += big.refused_mode + big.overflow - before[0]
        self.stats.text_budget_dropped += big.budget_dropped - before[1]
        return msg

    def _text(self, msg: Optional[TextMessage]) -> None:
        if msg is None:
            return
        if len(msg.data) > MAX_CLIENT_TEXT_INFLATED:
            self.stats.text_refused += 1
            return
        self._emit(TextReceived(msg.s1, msg.s2, msg.s3, msg.data))

    def _on_terrain_request(self, ev: TerrainRequestEvent) -> None:
        if self._terrain is None or len(ev.stamps) != 256:
            self.stats.bad_terrain_requests += 1
            return
        if self._terrain_requests >= MAX_TERRAIN_REQUESTS:
            self.stats.ignored_terrain_requests += 1
            return
        self._terrain_requests += 1
        self._terrain_requested = True
        for y in range(16):
            for x in range(16):
                c = self._terrain.chunks.get((x, y))
                if c is not None and ev.stamps[y * 16 + x] != c.stamp:
                    self._terrain_todo.append((x, y))
        self._emit(TerrainRequested(len(self._terrain_todo)))

    # -- send -----------------------------------------------------------------

    def poll(self, now: float) -> List[bytes]:
        """Timers, then at most one datagram (a data packet, an ack, or the disconnect)."""
        if self._closing is not None:
            out, self._closing = [self._closing], None
            return out
        if self.state is ServerLinkState.CLOSED:
            return []
        if now - self._last_heard > SILENCE_TIMEOUT_S:
            self.close("timed out")
            return self.poll(now)
        if not self._first_data and now - self._started > FIRST_DATA_TIMEOUT_S:
            self.close("no data from the client")
            return self.poll(now)
        if not self._first_data:
            return []
        self._drive_mission(now)
        busy = self._busy()
        interval = self._send_interval if busy else KEEPALIVE_S
        since = now - self._last_send
        if len(self._pk.in_flight) >= MAX_IN_FLIGHT:
            if self._ack_due and since >= self._send_interval:
                return self._send_ack(now)
            if since >= KEEPALIVE_S:
                return self._send_ack(now)
            return []
        if busy and interval < SEND_INTERVAL_S:
            # A negotiated rate faster than the default: keep a schedule so a host that polls every 50 ms
            # still gets the average rate. Lag is capped, a stalled link restarts at ``now``, and at most
            # MAX_BURST datagrams leave in one poll.
            if since > 2 * SEND_INTERVAL_S:
                self._due = now
            out: List[bytes] = []
            while len(out) < MAX_BURST and now >= self._due and len(self._pk.in_flight) < MAX_IN_FLIGHT:
                out.append(self._data_packet(now))
                self._due = max(self._due + interval, now - (SEND_INTERVAL_S - interval))
            if out:
                return out
        elif since >= interval:
            self._due = now
            return [self._data_packet(now)]
        if self._ack_due and since >= self._send_interval:
            return self._send_ack(now)
        return []

    def _busy(self) -> bool:
        m = self._mission
        return bool(self._sender.pending or self._ghosts.pending() or self._terrain_todo
                    or m.control_due(self._ghosts.is_created(("player",)))
                    or m.phase in (Phase.STARTED, Phase.PHASE1_ACKED))

    def _drive_mission(self, now: float) -> None:
        # Feed the terrain answer into the event queue a few chunks at a time.
        while self._terrain_todo and len(self._sender.pending) < TERRAIN_QUEUE_AHEAD:
            x, y = self._terrain_todo[0]
            c = self._terrain.chunks[(x, y)] if self._terrain is not None else None
            if c is None:
                self._terrain_todo.popleft()
                continue
            ev = self._sender.queue("TerrainChunkEvent", encode_terrain_chunk_event(x, y, c.stamp, c.data))
            if ev is None:
                self.stats.refused_events += 1
                break
            self._terrain_todo.popleft()
            self._terrain_seqs.add(ev.seq)
        m = self._mission
        # Phase 2 waits for the TerrainBlock, Sun, Sky and WaterBlock creates to be acknowledged (design
        # section 1 and the phase-2 hold note; the water create is held like the others, 15 s cap).
        needed = self._terrain is not None
        answered = self._terrain_requested and not self._terrain_todo and not self._terrain_seqs
        cmd = m.next_command(now, scene_ready=self._scene is not None,
                             lit_created=self._ghosts.classes_created(("TerrainBlock", "Sun", "Sky", "WaterBlock")),
                             terrain_needed=needed, terrain_answered=answered)
        if cmd is not None and self._queue_event("RemoteCommandEvent", encode_remote_command((cmd,))):
            m.committed(cmd)
            if cmd.endswith("Phase2"):
                self._emit(MissionProgress("phase2_sent"))

    def _queue_event(self, name: str, payload: BitWriter) -> bool:
        if payload.pos > MAX_WRITE_BITS or self._sender.queue(name, payload) is None:
            self.stats.refused_events += 1
            return False
        return True

    def _oldest_in_flight_event(self) -> Optional[int]:
        seqs = [e.seq for p in self._pk.in_flight for e in p.events]
        return min(seqs) if seqs else None

    def _data_packet(self, now: float) -> bytes:
        pk = self._pk
        pk.send_seq += 1
        seq = pk.send_seq
        w = BitWriter()
        ack, mask, n = pk.ack_fields()
        write_header(w, self.connect_sequence & 1, seq, ack, PT_DATA, mask, n)
        w.flag(False)  # current rate unchanged
        w.flag(False)  # max rate unchanged
        control = None
        player_index = self._ghosts.index_of(("player",))
        if player_index is not None and self._mission.control_due(self._ghosts.is_created(("player",))):
            control = (int((now - self._started) * 1000), player_index)
            self._mission.control_sent()
            self._control_seq = seq
        camera = self._ghosts.index_of(("camera",)) if (self._mission.camera_named
                                                         and self._ghosts.is_created(("camera",))) else None
        write_server_game_section(w, control, camera, None)
        w.flag(False)  # no unguaranteed events
        # Events may use the whole budget when no ghost entry is waiting.
        budget = int(self._packet_bytes * 8 * EVENT_SHARE) if self._ghosts.pending() else self._packet_bytes * 8
        sent = self._sender.pack(w, EVENT_IDS, self._oldest_in_flight_event(), budget)
        w.flag(False)  # end of the guaranteed events
        self._ghosts.write(w, seq)
        pk.in_flight.append(SentPacket(seq, pk.last_recv, sent))
        self._last_send = now
        self._ack_due = False
        return w.to_bytes()

    def _send_ack(self, now: float) -> List[bytes]:
        w = BitWriter()
        ack, mask, n = self._pk.ack_fields()
        write_header(w, self.connect_sequence & 1, self._pk.send_seq, ack, PT_ACK, mask, n)
        self._last_send = now
        self._ack_due = False
        return [w.to_bytes()]

    # -- helpers --------------------------------------------------------------

    def _emit(self, ev: ServerEvent) -> None:
        if len(self._events) >= MAX_PENDING_EVENTS:
            self._events.popleft()
            self.stats.events_overflowed += 1
        self._events.append(ev)

    def _finish(self, reason: str) -> None:
        if self.state is ServerLinkState.CLOSED:
            return
        self.state = ServerLinkState.CLOSED
        self._emit(LinkClosed(reason))
