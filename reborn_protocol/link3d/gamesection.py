"""The game section: first thing in a data packet's body, after the rate flags.

Server to client::

    flag A control section present
    if A: flag B control object follows
          if B: u32 server time ms, int12 ghost index, then a GameObject
                update with no length prefix (a Camera ghost: a Camera update)
    flag camera: int12 ghost index, flag -> camera update
    flag fov: int8

Client to server::

    flag first person
    3 x f32 position of the control object (zeros before one exists)
    flag -> int12 ghost index of the control object
    flag -> own update (GameObject sections; a Camera adds flag mode, flag follow)
    flag -> int8 field of view

An unresolvable camera index loses the rest of the packet (``aborted``).

Modified port of ``readServerGameSection``/``writeClientGameSection`` of the
third-party 3D engine reproduction (Apache-2.0, see NOTICE at the repository
root; upstream file: third-party/graal-client-repro/common/cpp/graal3dengine/src/link.cpp).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .bitstream import BitReader, BitWriter
from .ghosts import GhostTable
from .objects import (CameraState, GameObjectState, Vec3, read_camera_update, read_game_object_update,
                      write_game_object_update)


@dataclass
class ControlUpdate:
    server_time_ms: int
    index: int
    class_name: str            # "GameObject", "Camera", or "" when the ghost is unknown / other
    state: object              # updated copy (GameObjectState or CameraState)
    sections: int


@dataclass
class ServerGameSection:
    control: Optional[ControlUpdate] = None
    camera_index: Optional[int] = None
    camera_state: Optional[CameraState] = None
    fov: Optional[int] = None
    aborted: bool = False


def read_server_game_section(r: BitReader, table: GhostTable) -> ServerGameSection:
    out = ServerGameSection()
    if r.flag() and r.flag():
        server_time = r.u32()
        index = r.bits(12)
        ghost = table.get(index)
        if ghost is not None and ghost.class_name == "Camera":
            cam = ghost.state.copy()
            sections = read_camera_update(r, cam)
            out.control = ControlUpdate(server_time, index, "Camera", cam, sections)
        else:
            obj = ghost.state.copy() if ghost is not None and ghost.class_name == "GameObject" else GameObjectState()
            sections = read_game_object_update(r, obj)
            name = ghost.class_name if ghost is not None and ghost.class_name == "GameObject" else ""
            out.control = ControlUpdate(server_time, index, name, obj, sections)
    if r.flag():
        out.camera_index = r.bits(12)
        if r.flag():
            ghost = table.get(out.camera_index)
            if ghost is None or ghost.class_name != "Camera":
                out.aborted = True
                return out
            cam = ghost.state.copy()
            read_camera_update(r, cam)
            out.camera_state = cam
    if r.flag():
        out.fov = r.bits(8)
    return out


def write_client_game_section(w: BitWriter, position: Vec3, control_index: Optional[int],
                              own: Optional[GameObjectState], own_sections: int,
                              camera_control: bool = False, fov: Optional[int] = None) -> None:
    """Write the client's game section. ``own`` None writes no own update."""
    w.flag(True)  # first person
    w.f32(position[0])
    w.f32(position[1])
    w.f32(position[2])
    if w.flag(control_index is not None):
        w.bits(control_index or 0, 12)
    if w.flag(own is not None):
        assert own is not None
        write_game_object_update(w, own, own_sections)
        if camera_control:
            w.flag(False)  # camera mode
            w.flag(False)  # follow ghost
    if w.flag(fov is not None):
        w.bits(fov or 0, 8)


@dataclass
class ClientGameSection:
    first_person: bool
    position: Vec3
    control_index: Optional[int]
    own_sections: Optional[int]    # None when no own update
    fov: Optional[int]


def read_client_game_section(r: BitReader, own: GameObjectState, camera_control: bool = False) -> ClientGameSection:
    """Read what a client wrote (for servers and tests). ``own`` is the server's copy, updated."""
    first_person = r.flag()
    position = (r.f32(), r.f32(), r.f32())
    index = r.bits(12) if r.flag() else None
    sections = None
    if r.flag():
        sections = read_game_object_update(r, own)
        if camera_control:
            if r.flag():
                r.bits(1)
            if r.flag():
                if r.flag():
                    r.bits(12)
    fov = r.bits(8) if r.flag() else None
    return ClientGameSection(first_person, position, index, sections, fov)
