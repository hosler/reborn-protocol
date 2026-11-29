"""The server's mission start, as a state machine with no I/O.

Order (every step lab-tested on a real 5.12 in the notes; see ``3d-gserver-v2-phase2-hold`` and
``udp-session.md`` section 7)::

    first client data packet -> MissionStartPhase1
    client Phase1Ack         -> hold MissionStartPhase2 until the TerrainBlock, Sun and Sky creates
                                are acknowledged and every chunk event that answers the client's
                                terrain request is delivered; at most 15 s after the Phase1Ack
    client Phase2Ack         -> the control object, once, after an acknowledged create of the
                                player's own object; a lost packet re-sends it, a delivered one
                                ends it (it is never sent twice)
    control delivered        -> the camera is named in every packet, and the Sky is resent once
                                (a client loads Sky textures only when it unpacks the Sky)

The owner feeds readiness in and carries out what :meth:`MissionServer.next_command` returns; the
transition happens in :meth:`MissionServer.committed`, so a command that could not be queued is
simply asked for again.

Modified port of the mission handling of ``g3dmini.py`` (Apache-2.0, see NOTICE at the
repository root; upstream file: third-party/Graal_analysis/graal3d/examples/g3dmini/g3dmini.py).
"""
from __future__ import annotations

import enum
from typing import Optional

PHASE1_COMMAND = "MissionStartPhase1"
PHASE2_COMMAND = "MissionStartPhase2"
PHASE1_ACK = "MissionStartPhase1Ack"
PHASE2_ACK = "MissionStartPhase2Ack"
HOLD_CAP_S = 15.0


class Phase(enum.IntEnum):
    WAITING = 0         # no data packet from the client yet
    STARTED = 1         # the client's first data packet arrived; Phase1 is due
    PHASE1_SENT = 2
    PHASE1_ACKED = 3    # phase 2 held until the scene is lit
    PHASE2_SENT = 4
    PHASE2_ACKED = 5


class Control(enum.IntEnum):
    NONE = 0
    PENDING = 1
    IN_FLIGHT = 2
    DELIVERED = 3


class MissionServer:
    def __init__(self, hold_cap_s: float = HOLD_CAP_S) -> None:
        self.hold_cap_s = hold_cap_s
        self.phase = Phase.WAITING
        self.control = Control.NONE
        self.phase1_acked_at = 0.0
        self.hold_expired = False
        self.stray_acks = 0
        self._sky_resend = False
        self._camera_on = False

    # -- inputs ---------------------------------------------------------------

    def client_started(self) -> None:
        if self.phase is Phase.WAITING:
            self.phase = Phase.STARTED

    def on_command(self, name: str, now: float) -> bool:
        """A client command; True when it was a mission ack in its right place (it is consumed
        either way when it is an ack: a stray or repeated one is only counted)."""
        if name == PHASE1_ACK:
            if self.phase is Phase.PHASE1_SENT:
                self.phase = Phase.PHASE1_ACKED
                self.phase1_acked_at = now
                return True
            self.stray_acks += 1
            return True
        if name == PHASE2_ACK:
            if self.phase is Phase.PHASE2_SENT:
                self.phase = Phase.PHASE2_ACKED
                self.control = Control.PENDING
                return True
            self.stray_acks += 1
            return True
        return False

    # -- what to send ---------------------------------------------------------

    def next_command(self, now: float, *, scene_ready: bool, lit_created: bool, terrain_needed: bool,
                     terrain_answered: bool) -> Optional[str]:
        """The command to send now, if any. ``terrain_answered`` means the client's request came
        and every chunk event of the answer is delivered (ignored when ``terrain_needed`` is false)."""
        if self.phase is Phase.STARTED and scene_ready:
            return PHASE1_COMMAND
        if self.phase is Phase.PHASE1_ACKED:
            ready = lit_created and (terrain_answered or not terrain_needed)
            if ready or now - self.phase1_acked_at > self.hold_cap_s:
                self.hold_expired = not ready
                return PHASE2_COMMAND
        return None

    def committed(self, command: str) -> None:
        """The command was queued."""
        if command == PHASE1_COMMAND and self.phase is Phase.STARTED:
            self.phase = Phase.PHASE1_SENT
        elif command == PHASE2_COMMAND and self.phase is Phase.PHASE1_ACKED:
            self.phase = Phase.PHASE2_SENT

    # -- the control object ---------------------------------------------------

    def control_due(self, player_created: bool) -> bool:
        return self.control is Control.PENDING and player_created

    def control_sent(self) -> None:
        if self.control is Control.PENDING:
            self.control = Control.IN_FLIGHT
            self._camera_on = True

    def control_notified(self, delivered: bool) -> bool:
        """The packet carrying the control object was reported; True when that completed it."""
        if self.control is not Control.IN_FLIGHT:
            return False
        if delivered:
            self.control = Control.DELIVERED
            self._sky_resend = True
            return True
        self.control = Control.PENDING
        return False

    @property
    def camera_named(self) -> bool:
        """The camera goes into every packet from the one that carries the control object on."""
        return self._camera_on

    def take_sky_resend(self) -> bool:
        if self._sky_resend:
            self._sky_resend = False
            return True
        return False
