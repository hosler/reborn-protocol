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
    flag -> int8 field of view (1..179 degrees)

Camera data is parsed against the existing ghost's state when there is one: the
GameObject reader's section 7 (movement data) is read only while the state has a
movement object. A camera index naming a ghost that does not exist yet is parsed
on a fresh state (``camera_fresh``), which reads the same bits unless the real
ghost later turns out to carry a movement object; the index is kept and resolved
once the ghost exists. A camera index naming an existing ghost that is not a
Camera is refused (``camera_wrong_class``, counted by the link, never selected),
and when camera data follows it cannot be parsed (``aborted``): the packet is
treated like broken event framing.

Modified port of ``readServerGameSection``/``writeClientGameSection`` of the
third-party 3D engine reproduction (Apache-2.0, see NOTICE at the repository
root; upstream file: third-party/graal-client-repro/common/cpp/graal3dengine/src/link.cpp).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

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
    #: The camera ghost was not known when the section was read; ``camera_state`` (if any) was parsed on a fresh state.
    camera_fresh: bool = False
    #: The camera index names an existing ghost that is not a Camera.
    camera_wrong_class: bool = False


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
        ghost = table.get(out.camera_index)
        out.camera_fresh = ghost is None
        out.camera_wrong_class = ghost is not None and ghost.class_name != "Camera"
        if r.flag():
            if out.camera_wrong_class:
                out.aborted = True
                return out
            cam = CameraState() if ghost is None else ghost.state.copy()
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
    #: The own update was read as a Camera's (the control index named ``camera_index``).
    camera: bool = False
    #: The object the own update was read into (``own``, or ``camera_own`` for a Camera report).
    state: Optional[GameObjectState] = None


def read_client_game_section(r: BitReader, own: GameObjectState, camera_control: bool = False,
                             camera_index: Optional[int] = None,
                             camera_own: Optional[GameObjectState] = None) -> ClientGameSection:
    """Read what a client wrote (for servers and tests). ``own`` is the server's copy, updated.

    ``camera_control`` says the sender's control object is a Camera. A server that does not know that
    beforehand gives ``camera_index`` (the ghost index of its Camera) and ``camera_own`` (its copy of the
    camera's GameObject state): when the client names that index the update is read into ``camera_own``
    with the Camera's two trailing flags, and ``ClientGameSection.camera`` is set."""
    first_person = r.flag()
    position = (r.f32(), r.f32(), r.f32())
    index = r.bits(12) if r.flag() else None
    if camera_index is not None and camera_own is not None and index == camera_index:
        camera_control = True
        own = camera_own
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
    return ClientGameSection(first_person, position, index, sections, fov, camera_control, own)


def write_server_game_section(w: BitWriter, control: Optional[Tuple[int, int]] = None,
                              camera_index: Optional[int] = None, fov: Optional[int] = None) -> None:
    """The server's game section, as the recorded server packets write it.

    ``control`` is ``(server time ms, ghost index)`` of the control object, sent once: the
    section flag is always 1 and the control flag says whether an (empty, 13 flags) GameObject
    update follows. The camera is named by index with no camera data. ``fov`` is degrees.
    """
    w.flag(True)
    if w.flag(control is not None):
        assert control is not None
        w.u32(control[0] & 0xFFFFFFFF)
        w.bits(control[1], 12)
        write_game_object_update(w, GameObjectState(), 0)
    if w.flag(camera_index is not None):
        w.bits(camera_index or 0, 12)
        w.flag(False)
    if w.flag(fov is not None):
        w.bits(fov or 0, 8)
