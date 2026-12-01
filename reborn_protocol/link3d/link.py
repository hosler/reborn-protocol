"""The client side of the 3D game link (protocols 24 and 21), sans-IO.

Feed datagrams in with :meth:`Link3D.datagram_received`, collect datagrams to
send with :meth:`Link3D.poll`, read typed events with
:meth:`Link3D.drain_events`. Time is whatever monotonic seconds the caller
passes; the package has no sockets, threads or clock.

State machine::

    IDLE -start()-> CHALLENGING -0x1E-> CONNECTING -0x24-> CONNECTED -> CLOSED

Everything the server sends is untrusted: a datagram that cannot be decoded
is dropped and counted in :attr:`Link3D.stats` (never raised); tables, queues
and reassembly buffers are capped (see :mod:`.limits`).

Modified port of ``link.cpp`` of the third-party 3D engine reproduction
(Apache-2.0, see NOTICE at the repository root; upstream file:
third-party/graal-client-repro/common/cpp/graal3dengine/src/link.cpp). Left
out: the seihai3d extension, protocol 19, and the control object's
movement-object glide (a policy of the reproduction, not wire behaviour).
"""
from __future__ import annotations

import enum
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

from . import oob
from .bigdata import BigDataReassembler, encode_text_message, join_event_lines
from .bitstream import BitReader, BitWriter, DecodeError
from .events import (CONNECTION_MESSAGE, MSG_GHOST_ALWAYS_DONE, MSG_READY_FOR_NORMAL_GHOSTS, REMOTE_COMMAND, EventFramingError, TERRAIN_CHUNK, TERRAIN_REQUEST, BigDataChunkEvent, BigDataStartEvent, EventSender, GhostAlwaysEvent,
                     GuaranteedReceiver, ConnectionMessageEvent, NetStringEvent, RemoteCommandEvent, TerrainChunkEvent, UnknownEvent,
                     encode_connection_message, encode_remote_command, encode_terrain_request, read_event_list_header,
                     read_event_payload)
from .gamesection import read_server_game_section, write_client_game_section
from .ghosts import GhostChange, GhostTable, read_ghost_section
from .limits import (MAX_CHAT_BYTES, MAX_FIELD_OF_VIEW, MIN_FIELD_OF_VIEW, MAX_NICKNAME_BYTES, MAX_COORDINATE, MAX_DATAGRAM_BYTES, MAX_IN_FLIGHT, MAX_PENDING_EVENTS, MAX_TERRAIN_EVENTS_PER_PACKET,
                     MAX_TEXT_LINES, MAX_UNDECODABLE_RUN)
from .link_events import (CameraSelected, Connected, ConnectionMessage, ControlObject, Disconnected, FieldOfView, GhostCreated,
                          GhostDeleted, GhostUpdated, LinkEvent, LoginStep, Rejected, RemoteCommand,
                          TerrainChunkReceived, TextChannelMessage)
from .objects import GameObjectState, Vec3, section_bit
from .scene import clean_axis_angle
from . import textproto
from .packets import PT_ACK, PT_DATA, PT_PING, PacketState, SentPacket, read_header, write_header
from .terrain import decode_compressed_chunk

# Timing, seconds.
RESEND_S = 0.5
CONNECT_TIMEOUT_S = 15.0
SILENCE_TIMEOUT_S = 30.0
KEEPALIVE_S = 1.0
PING_S = 4.6
MIN_DATA_INTERVAL_S = 0.032
#: ``_own_pending`` key of the field of view: not a GameObject section, above every section bit.
_FOV_KEY = 1 << 40
#: Rate the client asks for in its first data packet: 32 ms, 450 bytes.
RATE_DELAY_MS = 32
PACKET_BYTES = 450

MISSION_PHASE1 = "MissionStartPhase1"
MISSION_PHASE2 = "MissionStartPhase2"


class LinkState(enum.Enum):
    IDLE = "idle"
    CHALLENGING = "challenging"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    CLOSED = "closed"


@dataclass
class LinkStats:
    malformed: int = 0          # datagrams (or handshake packets) that could not be decoded
    malformed_body: int = 0     # valid header, malformed body (rest of the packet lost)
    undecodable: int = 0        # event sections that could not be framed (packet not acknowledged, peer resends)
    dropped: int = 0            # wrong link, outside the window, wrong state
    oversize: int = 0
    duplicates: int = 0
    bad_events: int = 0         # event payloads that failed to decode (skipped by length)
    unknown_events: int = 0
    bad_ghost_payloads: int = 0
    bad_control: int = 0
    terrain_dropped: int = 0
    unsendable: int = 0         # the server's class table lacked the event class
    events_overflowed: int = 0  # typed events discarded because the owner did not drain them
    internal_errors: int = 0    # an unexpected exception inside datagram_received (a bug)


def _is_number(v: object) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _checked_vec(v: object, limit: float) -> Optional[Vec3]:
    """Three finite numbers clamped to +-``limit``, or None for anything else."""
    try:
        parts = tuple(v)  # type: ignore[call-overload]
    except TypeError:
        return None
    if len(parts) != 3 or not all(_is_number(c) for c in parts):
        return None
    return tuple(max(-limit, min(limit, float(c))) for c in parts)  # type: ignore[return-value]


def _clean_line(s: object, limit: int) -> Optional[str]:
    """Latin-1 text with control characters dropped and at most ``limit`` characters; None for non-text."""
    if not isinstance(s, str):
        return None
    kept = (ch if ord(ch) < 256 else "?" for ch in s if ord(ch) >= 32 and ord(ch) != 127 and not 0x80 <= ord(ch) < 0xA0)
    out = []
    for ch in kept:
        if len(out) >= limit:
            break
        out.append(ch)
    return "".join(out)


class Link3D:
    def __init__(self, account: str, game: str = oob.GAME_STRING, nickname: str = "", password: str = "",
                 *, protocol: int = 24, connect_sequence: int = 0x400,
                 extra_connect_args: Sequence[str] = (), terrain_stamps: Optional[Sequence[int]] = None,
                 answer_connection_messages: bool = True) -> None:
        if protocol not in oob.SUPPORTED_PROTOCOLS:
            raise ValueError("protocol must be 21 or 24")
        self.game = game
        self.account = account
        self.nickname = nickname
        self.password = password
        self.protocol = protocol
        self.connect_sequence = connect_sequence & 0xFFFFFFFF
        self._connect_args = (account, nickname) + tuple(extra_connect_args)
        self._terrain_stamps = terrain_stamps
        self._answer_connection_messages = answer_connection_messages
        self._answered_done: Deque[int] = deque(maxlen=64)   # sequences already answered

        self.state = LinkState.IDLE
        self.stats = LinkStats()
        self.object_classes: Dict[int, str] = {}
        self.event_classes: Dict[int, str] = {}
        self.ghosts = GhostTable()
        self.control_index = -1
        self.camera_index = -1
        self._pending_camera = -1
        self.field_of_view = 0
        self.server_time_ms = 0
        self.login_step = 0
        self.tags: List[str] = [""] * 32

        self._pk = PacketState()
        self._sender = EventSender()
        self._receiver = GuaranteedReceiver()
        self._big = BigDataReassembler()
        self._events: Deque[LinkEvent] = deque()
        self._out: List[bytes] = []
        self._digest: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self._event_ids: Dict[str, int] = {}
        self._lines: List[str] = []
        self._next_transfer = 0
        self._first_data_sent = False
        self._terrain_requested = False
        self._send_own_state = False
        self._send_camera_state = False
        self._dirty_transform = False
        # Own-object sections reported until a packet carrying the newest value is acknowledged:
        # section bit -> generation of the newest change. ``_own_written`` is what the data packet
        # being built carries (recorded on its SentPacket).
        self._own_pending: Dict[int, int] = {}
        self._own_gen = 0
        self._own_written: Dict[int, int] = {}
        #: The field of view to report (whole degrees; None: never set) and its pending key above.
        self._fov: Optional[int] = None
        self._own_position: Vec3 = (0.0, 0.0, 0.0)
        self._started = self._last_resend = 0.0
        self._last_heard = self._last_send = self._last_progress = self._last_ping = 0.0
        self._now = 0.0
        self._undecodable_run = 0

    # -- public API -----------------------------------------------------------

    def start(self, now: float) -> None:
        """Begin the handshake: queues the challenge request."""
        if self.state is not LinkState.IDLE:
            return
        self._now = self._started = self._last_resend = now
        self.state = LinkState.CHALLENGING
        self._out.append(oob.encode_challenge_request(self.connect_sequence))

    def datagram_received(self, data: bytes, now: float) -> None:
        """Process one datagram. Never raises: bad input is dropped and counted."""
        self._now = now
        try:
            self._receive(bytes(data), now)
        except DecodeError:
            self.stats.malformed += 1
        except Exception:  # pragma: no cover - a bug; counted so tests can assert zero
            self.stats.internal_errors += 1

    def poll(self, now: float) -> List[bytes]:
        """Timers, then every datagram waiting to be sent (drained)."""
        self._now = now
        if self.state in (LinkState.CHALLENGING, LinkState.CONNECTING):
            if now - self._started > CONNECT_TIMEOUT_S:
                self._close(Rejected("the connection could not be established"))
            elif now - self._last_resend >= RESEND_S:
                self._last_resend = now
                if self.state is LinkState.CHALLENGING:
                    self._out.append(oob.encode_challenge_request(self.connect_sequence))
                else:
                    self._out.append(self._connect_request())
        elif self.state is LinkState.CONNECTED:
            if now - self._last_heard > SILENCE_TIMEOUT_S:
                self._close(Disconnected("the 3D server connection has timed out"))
            else:
                self._tick_connected(now)
        out, self._out = self._out, []
        return out

    def drain_events(self) -> List[LinkEvent]:
        out = list(self._events)
        self._events.clear()
        return out

    def disconnect(self, reason: str = "") -> None:
        if self.state in (LinkState.CONNECTED, LinkState.CONNECTING):
            self._out.append(oob.encode_disconnect(self.connect_sequence, reason))
        if self.state is not LinkState.CLOSED:
            self.state = LinkState.CLOSED

    def _control_ghost(self, class_name: str) -> Any:
        g = self.ghosts.get(self.control_index) if self.control_index >= 0 else None
        return g if g is not None and g.class_name == class_name else None

    def set_field_of_view(self, value: float) -> bool:
        """The field of view the client renders with, in degrees. It is rounded to a whole number,
        clamped to 1..179 and sent in the game section (link-spec 2.5 step 5) until a packet carrying
        it is acknowledged; an unchanged value sends nothing again, a changed one replaces a pending
        one, and a control object change sends it once more. False (nothing changes) for anything
        but a finite number. The stock client sends none; a server that wants it reads it."""
        if not _is_number(value):
            return False
        fov = max(MIN_FIELD_OF_VIEW, min(MAX_FIELD_OF_VIEW, int(round(value))))
        if fov != self._fov:
            self._fov = fov
            self._mark_own(_FOV_KEY)
        return True

    def _mark_own(self, section: int) -> None:
        self._own_gen += 1
        self._own_pending[section] = self._own_gen

    def set_position(self, position: Vec3) -> bool:
        """Move the client's own GameObject control object; sent in the next data packet.

        Non-finite or malformed values are refused (False, nothing changes); magnitudes are clamped
        to +-``MAX_COORDINATE``. The position is remembered even before a control object exists."""
        pos = _checked_vec(position, MAX_COORDINATE)
        if pos is None:
            return False
        self._own_position = pos
        g = self._control_ghost("GameObject")
        if g is not None:
            st = g.state.copy()
            st.position = pos
            st.has_transform = True
            g.state = st
            self._dirty_transform = True
        return True

    def set_transform(self, position: Vec3, axis: Vec3, angle: float) -> bool:
        """Position, rotation axis and angle (radians) of the own GameObject. False when refused.

        Same cleaning as the server applies: axis and angle are bounded to +-1000, a zero axis becomes (0, 0, 1)."""
        pos = _checked_vec(position, MAX_COORDINATE)
        ax = _checked_vec(axis, 1.0e3)
        if pos is None or ax is None or not _is_number(angle):
            return False
        ax, ang = clean_axis_angle(ax, angle)
        self.set_position(pos)
        g = self._control_ghost("GameObject")
        if g is not None:
            st = g.state.copy()
            st.axis = ax
            st.angle = ang
            g.state = st
        return True

    def set_camera_transform(self, position: Vec3, axis: Vec3, angle: float) -> bool:
        """Position and rotation of the control object when it is a Camera (the section-5 transform of its
        GameObject update). Sent until a packet carrying it is acknowledged. False without a Camera control
        object or when refused."""
        g = self._control_ghost("Camera")
        pos = _checked_vec(position, MAX_COORDINATE)
        ax = _checked_vec(axis, 1.0e3)
        if g is None or pos is None or ax is None or not _is_number(angle):
            return False
        ax, ang = clean_axis_angle(ax, angle)
        st = g.state.copy()
        st.object.position = pos
        st.object.axis = ax
        st.object.angle = ang
        st.object.has_transform = True
        g.state = st
        self._mark_own(section_bit(5))
        return True

    def set_chat(self, text: object) -> bool:
        """Set the own GameObject's chat line (section 9). Control characters are dropped and the line is cut
        to ``MAX_CHAT_BYTES``. A changed line is sent in every data packet until one carrying it is acknowledged
        or a newer value replaces it; an unchanged one sends nothing. False without a GameObject or for non-text."""
        g = self._control_ghost("GameObject")
        line = _clean_line(text, MAX_CHAT_BYTES)
        if g is None or line is None:
            return False
        if g.state.chat != line or section_bit(9) in self._own_pending:
            st = g.state.copy()
            st.chat = line
            g.state = st
            self._mark_own(section_bit(9))
        return True

    def set_nickname(self, nickname: object, color: Optional[Sequence[int]] = None) -> bool:
        """Set the own GameObject's nickname (section 12; a server reading it accepts it, the stock client never
        sends it after login). ``color`` is four 0..255 values (R, G, B, A). Resent until acknowledged."""
        g = self._control_ghost("GameObject")
        name = _clean_line(nickname, MAX_NICKNAME_BYTES)
        if g is None or name is None:
            return False
        col = g.state.nick_color
        if color is not None:
            try:
                vals = tuple(color)
                if len(vals) != 4 or any(isinstance(c, bool) or not isinstance(c, int) for c in vals):
                    return False
            except TypeError:
                return False
            col = tuple(max(0, min(255, c)) for c in vals)
        if g.state.nickname != name or col != g.state.nick_color or section_bit(12) in self._own_pending:
            st = g.state.copy()
            st.nickname = name
            st.nick_color = col
            g.state = st
            self._mark_own(section_bit(12))
        return True

    def send_remote_command(self, name: str, *args: Union[str, int, None]) -> bool:
        """Queue a guaranteed RemoteCommandEvent (plain-string name). False when it cannot be sent."""
        return self._queue_event(REMOTE_COMMAND, encode_remote_command((name,) + args))

    def send_text_line(self, line: str) -> None:
        """Queue one line of the client's ``events`` text message (sent on the next poll)."""
        if line and len(self._lines) < MAX_TEXT_LINES:
            self._lines.append(line)

    def send_client_line(self, line: "textproto.ClientLine") -> bool:
        """Queue one typed ``events`` line (see :mod:`.textproto`). False when it cannot be sent."""
        try:
            text = textproto.format_client_line(line)
        except textproto.TextProtoError:
            return False
        self.send_text_line(text)
        return True

    @staticmethod
    def parse_text_message(event: Any) -> "Union[textproto.ServerMessage, textproto.Refusal]":
        """Typed reading of a :class:`TextChannelMessage` the server sent."""
        return textproto.parse_server_message(event)

    # -- receive path ---------------------------------------------------------

    def _receive(self, data: bytes, now: float) -> None:
        if not data or self.state in (LinkState.IDLE, LinkState.CLOSED):
            return
        if len(data) > MAX_DATAGRAM_BYTES:
            self.stats.oversize += 1
            return
        if oob.is_oob(data):
            self._on_oob(oob.decode_oob(data), now)
        elif self.state is LinkState.CONNECTED:
            self._on_data(data, now)

    def _on_oob(self, pkt: oob.OobPacket, now: float) -> None:
        if pkt.sequence != self.connect_sequence:  # another link's packet
            self.stats.dropped += 1
            return
        if isinstance(pkt, oob.ChallengeResponse) and self.state is LinkState.CHALLENGING:
            self._digest = pkt.digest
            self.state = LinkState.CONNECTING
            self._last_resend = now
            self._out.append(self._connect_request())
        elif isinstance(pkt, oob.ConnectAccept) and self.state is LinkState.CONNECTING:
            if pkt.protocol != self.protocol:
                self._close(Rejected("the server runs protocol %d, this client %d" % (pkt.protocol, self.protocol)))
                return
            self.object_classes = pkt.object_classes
            self.event_classes = pkt.event_classes
            self._event_ids = {}
            for cid, name in sorted(pkt.event_classes.items()):
                self._event_ids.setdefault(name, cid)
            self.state = LinkState.CONNECTED
            self._last_heard = self._last_progress = self._last_ping = now
            self._emit(Connected(pkt.protocol, dict(pkt.object_classes), dict(pkt.event_classes)))
            self._queue_data_packet(now)
        elif isinstance(pkt, (oob.ConnectReject, oob.ChallengeReject)) and self.state in (
                LinkState.CHALLENGING, LinkState.CONNECTING):
            reason = pkt.reason if isinstance(pkt, oob.ConnectReject) else "challenge rejected"
            self._close(Rejected(reason))
        elif isinstance(pkt, oob.Disconnect) and self.state is LinkState.CONNECTED:
            self._close(Disconnected(pkt.reason or "disconnected by the 3D server"))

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
        before = self._pk.highest_acked
        delivered, lost = self._pk.notify(ack, h.mask, 8 * h.ack_bytes)
        if self._pk.highest_acked > before:
            self._last_progress = now
        self._sender.requeue_lost([e for p in lost for e in p.events])
        for p in delivered:
            for section, gen in p.own.items():
                if self._own_pending.get(section, gen + 1) <= gen:
                    del self._own_pending[section]
        advance = self._pk.note_received(seq)
        if h.ptype == PT_PING:
            self._queue_ack()
            return
        if h.ptype != PT_DATA:
            return
        if advance == 0:
            self.stats.duplicates += 1
            return
        r.reset_strings()
        control_before = self.control_index
        acknowledge = True
        try:
            self._read_body(r)
            self._undecodable_run = 0
        except EventFramingError:
            # The guaranteed-event list cannot be framed: leave the packet
            # unacknowledged so the peer resends it (events already taken from
            # it are dropped as duplicates by their sequence numbers).
            acknowledge = False
            self.stats.malformed_body += 1
            self.stats.undecodable += 1
            self._undecodable_run += 1
            if self._undecodable_run >= MAX_UNDECODABLE_RUN:
                self._close(Disconnected("%d consecutive undecodable data packets" % self._undecodable_run))
        except DecodeError:
            self.stats.malformed_body += 1
            self._undecodable_run = 0
        if acknowledge:
            self._pk.recv_mask |= 1
        if self.state is not LinkState.CONNECTED:
            return
        self._request_terrain_once()
        # Every server data packet is answered at once: with our data packet
        # when we have something to say, else with an ack.
        if self._sender.pending or self.control_index != control_before:
            self._queue_data_packet(now)
        else:
            self._queue_ack()

    def _read_body(self, r: BitReader) -> None:
        if r.flag():  # current rate
            r.bits(20)
        if r.flag():  # max rate
            r.bits(20)
        # Nothing of the packet reaches the receiver or the application unless the game section and
        # both event lists parse completely: a game section that cannot be parsed (truncated, or a
        # camera update for a ghost of another class) is treated like broken event framing, so the
        # packet stays unacknowledged and the peer's resend has no duplicates.
        try:
            gs = read_server_game_section(r, self.ghosts)
            if gs.aborted:
                raise DecodeError("camera index names a ghost that is not a Camera")
            loose, held = self._read_event_sections(r)
        except DecodeError as e:
            raise EventFramingError(str(e)) from e
        self._apply_game_section(gs)
        for ev in loose:
            self._deliver(ev)
            if self.state is not LinkState.CONNECTED:
                return
        for seq, ev in held:
            self._receiver.hold(seq, ev)
        for ev in self._receiver.pop_ready():
            self._deliver(ev)
            if self.state is not LinkState.CONNECTED:
                return
        changes: List[GhostChange] = []
        try:
            self.stats.bad_ghost_payloads += read_ghost_section(r, self.ghosts, self.object_classes, changes)
        finally:
            self._emit_changes(changes)

    def _read_event_sections(self, r: BitReader) -> Tuple[List[Any], List[Tuple[int, Any]]]:
        """Parse the unguaranteed then guaranteed events without delivering any.

        A framing error raises; a guaranteed event whose framing is intact but
        whose payload fails to decode is still numbered and advances the
        sequence (the reference stalls there; holding the sequence would wedge
        every later event behind one bad payload).
        """
        terrain = 0
        loose: List[Any] = []
        held: List[Tuple[int, Any]] = []
        while r.flag():
            _, cid, length = read_event_list_header(r, False, -2, self._receiver)
            terrain = self._count_terrain(cid, terrain)
            sub = r.window(length)
            loose.append(self._decode_event(sub, cid, length))
            r.adopt(sub)
        prev = -2
        while r.flag():
            seq, cid, length = read_event_list_header(r, True, prev, self._receiver)
            terrain = self._count_terrain(cid, terrain)
            sub = r.window(length)
            held.append((seq, self._decode_event(sub, cid, length)))
            r.adopt(sub)
            prev = seq
        return loose, held

    def _count_terrain(self, class_id: int, count: int) -> int:
        if self.event_classes.get(class_id) != TERRAIN_CHUNK:
            return count
        if count >= MAX_TERRAIN_EVENTS_PER_PACKET:
            raise DecodeError("too many terrain chunks in one packet")
        return count + 1

    def _decode_event(self, sub: BitReader, class_id: int, length: int) -> Any:
        name = self.event_classes.get(class_id, "")
        start = sub.pos
        try:
            return read_event_payload(sub, class_id, name, length, self.object_classes)
        except DecodeError:
            self.stats.bad_events += 1
            sub.seek(start)
            return UnknownEvent(class_id, name, length, malformed=True, payload=sub.raw_bits(length))

    def _apply_game_section(self, gs: Any) -> None:
        cu = gs.control
        if cu is not None:
            g = self.ghosts.get(cu.index)
            if g is None or cu.class_name not in ("GameObject", "Camera"):
                self.stats.bad_control += 1
            else:
                previous = g.state
                g.state = cu.state
                if cu.sections:
                    self._note_server_move(g, previous)
                    self._emit(GhostUpdated(g.index, g.class_id, g.class_name, g.state))
                self.server_time_ms = cu.server_time_ms
                if self.control_index != cu.index:
                    self.control_index = cu.index
                    self._own_pending.clear()
                    if self._fov is not None:
                        self._mark_own(_FOV_KEY)
                    self._send_own_state = cu.class_name == "GameObject"
                    self._send_camera_state = cu.class_name == "Camera"
                    self._emit(ControlObject(cu.index, cu.server_time_ms, cu.class_name))
                    # Step 5 is set by the first control object after the last
                    # mission phase; one that comes earlier leaves step 4 alone.
                    if self.login_step == 4:
                        self._set_step(5)
                        self._set_step(6)
        if gs.camera_index is not None:
            g = self.ghosts.get(gs.camera_index)
            if g is None:
                # Not created yet (a server may create ghosts through events later in this packet
                # or in a later one): remember the index and resolve it when the ghost exists.
                self._pending_camera = gs.camera_index
            elif gs.camera_wrong_class:
                self._pending_camera = -1
                self.stats.bad_control += 1   # same refusal as a pending index that resolves to a non-Camera
            else:
                self._pending_camera = -1
                self._select_camera(gs.camera_index)
                if gs.camera_state is not None and not gs.camera_fresh:
                    g.state = gs.camera_state
                    self._emit(GhostUpdated(g.index, g.class_id, g.class_name, g.state))
        if gs.fov is not None:
            self.field_of_view = gs.fov
            self._emit(FieldOfView(gs.fov))

    def _select_camera(self, index: int) -> None:
        self.camera_index = index
        self._emit(CameraSelected(index))

    def _resolve_pending_camera(self) -> None:
        g = self.ghosts.get(self._pending_camera) if self._pending_camera >= 0 else None
        if g is not None:
            index, self._pending_camera = self._pending_camera, -1
            if g.class_name == "Camera":
                self._select_camera(index)
            else:
                self.stats.bad_control += 1

    def _emit_changes(self, changes: List[GhostChange]) -> None:
        self._emit_change_list(changes)
        self._resolve_pending_camera()

    def _emit_change_list(self, changes: List[GhostChange]) -> None:
        for c in changes:
            if c.kind == "delete":
                if c.index == self.control_index:
                    self.control_index = -1
                self._emit(GhostDeleted(c.index))
                continue
            g = c.ghost
            assert g is not None
            cls = GhostCreated if c.kind == "create" else GhostUpdated
            self._emit(cls(g.index, g.class_id, g.class_name, g.state, g.raw, g.bit_length))
            if c.previous is not None:
                self._note_server_move(g, c.previous.state)

    def _note_server_move(self, g: Any, previous_state: Any) -> None:
        """The server moved our own GameObject (transform, no movetype): report it once."""
        if g.index != self.control_index or g.class_name != "GameObject":
            return
        st, old = g.state, previous_state
        if st.has_movement:
            return
        if (st.position, st.axis, st.angle) != (old.position, old.axis, old.angle):
            self._dirty_transform = True

    def _deliver(self, ev: Any) -> None:
        if isinstance(ev, NetStringEvent):
            self.tags[ev.tag_id & 31] = ev.text
        elif isinstance(ev, RemoteCommandEvent):
            args: List[Union[str, int, None]] = []
            for code, v in ev.args:
                args.append(self.tags[v & 31] if code == 2 and isinstance(v, int) else v)  # type: ignore[operator]
            if args:
                name = str(args[0])
                self._emit(RemoteCommand(name, args[1:]))
                self._on_command(name)
        elif isinstance(ev, BigDataStartEvent):
            self._emit_text(self._big.start(ev))
        elif isinstance(ev, BigDataChunkEvent):
            self._emit_text(self._big.chunk(ev))
        elif isinstance(ev, TerrainChunkEvent):
            # Kept only once a TerrainBlock is there; an empty chunk is ignored.
            if not ev.data or not self.ghosts.has_class("TerrainBlock"):
                self.stats.terrain_dropped += 1
                return
            chunk, corrupt = decode_compressed_chunk(ev.data)
            self._emit(TerrainChunkReceived(ev.x, ev.y, chunk, corrupt))
        elif isinstance(ev, GhostAlwaysEvent):
            if ev.has_object:
                if ev.malformed:
                    self.stats.bad_ghost_payloads += 1
                    return
                # Always a create: the reference replaces the ghost with a fresh state.
                self._emit_changes([self.ghosts.create(ev.index, ev.class_id, ev.class_name, ev.state,
                                                       ev.payload, ev.bit_length)])
        elif isinstance(ev, ConnectionMessageEvent):
            self._emit(ConnectionMessage(ev.raw, ev.kind, ev.value))
            self._answer_connection_message(ev)
        elif isinstance(ev, UnknownEvent):
            self.stats.unknown_events += 1

    def _answer_connection_message(self, ev: ConnectionMessageEvent) -> None:
        """Stock ghosting handshake: "ghost-always done" is answered with "ready for normal ghosts"
        carrying the same sequence, once per sequence, and only when the server's class table has the event."""
        if (not self._answer_connection_messages or ev.message != MSG_GHOST_ALWAYS_DONE
                or CONNECTION_MESSAGE not in self._event_ids or ev.sequence in self._answered_done):
            return
        if self._queue_event(CONNECTION_MESSAGE, encode_connection_message(ev.sequence, MSG_READY_FOR_NORMAL_GHOSTS)):
            self._answered_done.append(ev.sequence)

    def _on_command(self, name: str) -> None:
        # Any other command name is ignored, as the real client does.
        if name == MISSION_PHASE1:
            self._set_step(2)
            self.send_remote_command("MissionStartPhase1Ack")
        elif name == MISSION_PHASE2:
            self._set_step(3)
            self._set_step(4)
            self.send_remote_command("MissionStartPhase2Ack")

    def _set_step(self, step: int) -> None:
        self.login_step = step
        self._emit(LoginStep(step))

    def _request_terrain_once(self) -> None:
        if self._terrain_requested or not self.ghosts.has_class("TerrainBlock"):
            return
        self._terrain_requested = True
        self._queue_event(TERRAIN_REQUEST, encode_terrain_request(self._terrain_stamps))

    # -- send path ------------------------------------------------------------

    def _connect_request(self) -> bytes:
        return oob.encode_connect_request(self.connect_sequence, self._digest, self.game, self.protocol,
                                          self.password, self._connect_args)

    def _queue_event(self, class_name: str, payload: BitWriter) -> bool:
        if class_name not in self._event_ids:
            self.stats.unsendable += 1
            return False
        return self._sender.queue(class_name, payload) is not None

    def _queue_ack(self, ptype: int = PT_ACK) -> None:
        w = BitWriter()
        ack, mask, n = self._pk.ack_fields()
        write_header(w, self.connect_sequence & 1, self._pk.send_seq, ack, ptype, mask, n)
        self._out.append(w.to_bytes())

    def _oldest_in_flight_event(self) -> Optional[int]:
        seqs = [e.seq for p in self._pk.in_flight for e in p.events]
        return min(seqs) if seqs else None

    def _queue_data_packet(self, now: float) -> None:
        if len(self._pk.in_flight) >= MAX_IN_FLIGHT:
            # Window full: an ack only, paced by the send timer like a data
            # packet so poll() frequency never sets the datagram rate.
            self._queue_ack()
            self._last_send = now
            return
        self._pk.send_seq += 1
        w = BitWriter()
        ack, mask, n = self._pk.ack_fields()
        write_header(w, self.connect_sequence & 1, self._pk.send_seq, ack, PT_DATA, mask, n)
        w.flag(False)  # current rate unchanged
        if w.flag(not self._first_data_sent):  # the real client's first packet: 32 ms, 450 bytes
            w.bits(RATE_DELAY_MS, 10)
            w.bits(PACKET_BYTES, 10)
        self._first_data_sent = True
        self._own_written = {}
        self._write_game_section(w)
        own_written, self._own_written = self._own_written, {}
        w.flag(False)  # no unguaranteed events
        sent = self._sender.pack(w, self._event_ids, self._oldest_in_flight_event(), (PACKET_BYTES - 50) * 8)
        w.flag(False)  # end of guaranteed events
        w.flag(False)  # the client ghosts nothing
        self._pk.in_flight.append(SentPacket(self._pk.send_seq, self._pk.last_recv, sent, own_written))
        self._out.append(w.to_bytes())
        self._last_send = now

    def _write_game_section(self, w: BitWriter) -> None:
        g = self.ghosts.get(self.control_index) if self.control_index >= 0 else None
        if g is None or g.class_name not in ("GameObject", "Camera"):
            write_client_game_section(w, self._own_position, None, None, 0, fov=self._take_fov())
            return
        camera = g.class_name == "Camera"
        obj: GameObjectState = (g.state.object if camera else g.state).copy()
        if obj.angle == 0:  # a zero rotation goes back as axis (1, 0, 0), angle 0
            obj.axis = (1.0, 0.0, 0.0)
        if camera:
            obj.flags = 0
            sections = (section_bit(5) | section_bit(13)) if self._send_camera_state else 0
            sections |= self._take_pending(section_bit(5))
            self._send_camera_state = False
        else:
            # The first packet after the control object carries its shape,
            # transform and flags back; later ones an empty update.
            sections = (section_bit(3) | section_bit(5) | section_bit(13)) if self._send_own_state else 0
            if self._dirty_transform:
                sections |= section_bit(5)
            sections |= self._take_pending(section_bit(9) | section_bit(12))
            self._send_own_state = False
            self._dirty_transform = False
        write_client_game_section(w, g.state.object.position if camera else g.state.position, g.index, obj,
                                  sections, camera_control=camera, fov=self._take_fov())

    def _take_fov(self) -> Optional[int]:
        """The field of view for the packet being written while one is unacknowledged, else None."""
        return self._fov if self._take_pending(_FOV_KEY) else None

    def _take_pending(self, allowed: int) -> int:
        """The pending own sections among ``allowed``, recorded as carried by the packet being written."""
        out = 0
        for section, gen in self._own_pending.items():
            if section & allowed:
                out |= section
                self._own_written[section] = gen
        return out

    def _tick_connected(self, now: float) -> None:
        if self._pk.in_flight and now - self._last_progress >= PING_S and now - self._last_ping >= PING_S:
            self._last_ping = now
            self._queue_ack(PT_PING)
            self._last_send = now  # the ping is this instant's datagram: no data packet beside it
        if self._lines:
            text = join_event_lines(self._lines)
            self._lines = []
            transfer = self._next_transfer & 0xFFFF
            self._next_transfer += 1
            for name, payload in encode_text_message(transfer, "", "events", "", text):
                self._queue_event(name, payload)
        due = now - self._last_send
        if (self._sender.pending or self._dirty_transform or self._own_pending) and due >= MIN_DATA_INTERVAL_S:
            self._queue_data_packet(now)
        elif due >= KEEPALIVE_S:
            self._queue_data_packet(now)

    # -- helpers --------------------------------------------------------------

    def _emit(self, ev: LinkEvent) -> None:
        if len(self._events) >= MAX_PENDING_EVENTS:
            self._events.popleft()
            self.stats.events_overflowed += 1
        self._events.append(ev)

    def _emit_text(self, msg: Any) -> None:
        if msg is not None:
            self._emit(TextChannelMessage(msg))

    def _close(self, ev: LinkEvent) -> None:
        if self.state is LinkState.CLOSED:
            return
        self.state = LinkState.CLOSED
        self._emit(ev)
