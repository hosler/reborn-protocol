"""Typed events the link hands to its owner (see ``Link3D.drain_events``)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Union

from .bigdata import TextMessage
from .terrain import TerrainChunk


@dataclass
class Connected:
    protocol: int
    object_classes: Dict[int, str]
    event_classes: Dict[int, str]


@dataclass
class Rejected:
    """The handshake failed: the server rejected it or never answered."""

    reason: str


@dataclass
class Disconnected:
    """An established link ended: server disconnect or silence timeout."""

    reason: str


@dataclass
class LoginStep:
    """Login step 2 to 6 reached (mission start commands, then the control object)."""

    step: int


@dataclass
class GhostCreated:
    index: int
    class_id: int
    class_name: str    # "" for a class id the connect accept did not name
    state: Any         # decoded state, None for classes not decoded here (see raw)
    raw: bytes = b""
    bit_length: int = 0


@dataclass
class GhostUpdated:
    index: int
    class_id: int
    class_name: str
    state: Any
    raw: bytes = b""
    bit_length: int = 0


@dataclass
class GhostDeleted:
    index: int


@dataclass
class ControlObject:
    """The server made ghost ``index`` (a GameObject or Camera) the client's control object."""

    index: int
    server_time_ms: int
    class_name: str


@dataclass
class CameraSelected:
    index: int


@dataclass
class FieldOfView:
    degrees: int


@dataclass
class TerrainChunkReceived:
    x: int
    y: int
    chunk: TerrainChunk
    corrupt: bool = False   # the zlib stream was bad: the chunk is the all-zero one


@dataclass
class RemoteCommand:
    name: str
    args: List[Union[str, int, None]] = field(default_factory=list)


@dataclass
class ConnectionMessage:
    """A ``ConnectionMessageEvent`` from the server: ``raw`` is the u32 sequence, ``kind`` the int3
    message (``events.MSG_*``) and ``value`` the int11 ghost count. The link answers a "ghost-always
    done" message by itself (see ``Link3D(answer_connection_messages=...)``)."""

    raw: int
    kind: int
    value: int

    @property
    def sequence(self) -> int:
        return self.raw

    @property
    def message(self) -> int:
        return self.kind

    @property
    def ghost_count(self) -> int:
        return self.value


@dataclass
class TextChannelMessage:
    message: TextMessage


LinkEvent = Union[Connected, Rejected, Disconnected, LoginStep, GhostCreated, GhostUpdated, GhostDeleted,
                  ControlObject, CameraSelected, FieldOfView, TerrainChunkReceived, RemoteCommand,
                  TextChannelMessage, ConnectionMessage]
