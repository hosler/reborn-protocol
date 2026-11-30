"""Ghosted object state and the readers/writers of their updates.

All strings are ``pstring``. Every reader works on a state object the caller
owns (copy it first when a failed read must not leave a half update) and
raises :class:`DecodeError` on a truncated stream.

Classes decoded: GameObject (13 guarded sections), Camera, Sun, Sky,
TerrainBlock, WaterBlock. Other classes (fxSunLight, the replicators, ...) are
kept raw by the ghost layer and skipped by their length.

Modified port of ``world.cpp`` of the third-party 3D engine reproduction
(Apache-2.0, see NOTICE at the repository root; upstream file: third-party/graal-client-repro/common/cpp/graal3dengine/src/world.cpp).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import List, Tuple

from .bitstream import BitReader, BitWriter, DecodeError, f32_from_bits, f32_to_bits
from .limits import (MAX_MOVEMENT_LIST, MAX_SKY_FOG_VOLUMES, MAX_SQUARE_SIZE, MAX_TEXTURE_LIST_BYTES, MAX_WRITE_BITS,
                     MIN_SQUARE_SIZE)

Vec3 = Tuple[float, float, float]

MOVETYPES = ("interpolate", "list", "rigid")

# GameObject flag bits (section 13).
FLAG_EDITOR = 0x04
FLAG_SOLID = 0x08
FLAG_SHADOW = 0x10
FLAG_SHOW_TERRAIN = 0x20
FLAG_COLLISION = 0x40


def section_bit(n: int) -> int:
    """Mask bit of GameObject section ``n`` (1 to 13)."""
    return 1 << (n - 1)


def _vec(r: BitReader) -> Vec3:
    return (r.f32(), r.f32(), r.f32())


def _write_vec(w: BitWriter, v: Vec3) -> None:
    w.f32(v[0])
    w.f32(v[1])
    w.f32(v[2])


@dataclass
class MovementData:
    """Section 7. ``interpolate``/``rigid`` carry one target; ``list`` carries entries."""

    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Tuple[int, int, int, int] = (127, 127, 127, 255)
    vectors: Tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)
    flag: bool = False
    #: ``list`` entries, each eight raw u32 (the first three are an f32 position).
    entries: Tuple[Tuple[int, ...], ...] = ()


@dataclass
class GameObjectState:
    """The last value seen of each GameObject section (see section numbers)."""

    name: str = ""                                   # 1
    scale: Vec3 = (0.0, 0.0, 0.0)                    # 2 ((0,0,0) = unset)
    shape: str = ""                                  # 3
    skin: str = ""                                   # 4
    position: Vec3 = (0.0, 0.0, 0.0)                 # 5 (position, axis, angle)
    axis: Vec3 = (0.0, 0.0, 1.0)
    angle: float = 0.0
    has_transform: bool = False
    movetype: str = ""                               # 6
    has_movement: bool = False
    movement: MovementData = field(default_factory=MovementData)   # 7
    has_movement_data: bool = False
    chat: str = ""                                   # 9
    script_classes: str = ""                         # 10
    attr: Tuple[str, ...] = ("",) * 8                # 11
    nickname: str = ""                               # 12
    nick_color: Tuple[int, int, int, int] = (255, 255, 255, 255)
    flags: int = 0                                   # 13

    def copy(self) -> "GameObjectState":
        return replace(self)


def read_game_object_update(r: BitReader, o: GameObjectState) -> int:
    """Read one update into ``o``; returns the mask of the sections it carried."""
    got = 0

    def has(n: int) -> bool:
        nonlocal got
        b = r.flag()
        if b:
            got |= section_bit(n)
        return b

    if has(1):
        o.name = r.pstring()
    if has(2):
        o.scale = _vec(r)
    if has(3):
        o.shape = r.pstring()
    if has(4):
        o.skin = r.pstring()
    if has(5):
        o.position = _vec(r)
        o.axis = _vec(r)
        o.angle = r.f32()
        o.has_transform = True
    if has(6):
        kind = r.pstring()
        if kind != o.movetype:  # a new movetype makes a new movement object
            o.has_movement_data = False
            o.movement = MovementData()
        o.movetype = kind
        o.has_movement = kind in MOVETYPES
    # Section 7's flag is always on the wire; its data only while a movement object exists (so a
    # parse depends on the existing state's ``has_movement``).
    if r.flag() and o.has_movement:
        got |= section_bit(7)
        o.movement = _read_movement(r, o.movetype)
        o.has_movement_data = True
    if has(8):
        r.skip(r.bits(14))  # the shape object's own data (animation threads)
    if has(9):
        o.chat = r.pstring()
    if has(10):
        o.script_classes = r.pstring()
    if has(11):
        attr = list(o.attr)
        for i in range(8):
            if r.flag():
                attr[i] = r.pstring()
        o.attr = tuple(attr)
    if has(12):
        o.nickname = r.pstring()
        o.nick_color = (r.bits(8), r.bits(8), r.bits(8), r.bits(8))
    if has(13):
        o.flags = r.bits(16)
    return got


def _read_movement(r: BitReader, movetype: str) -> MovementData:
    if movetype == "list":
        entries: List[Tuple[int, ...]] = []
        while r.flag():
            if len(entries) >= MAX_MOVEMENT_LIST:
                raise DecodeError("movement list too long")
            entries.append(tuple(r.u32() for _ in range(8)))
        from .bitstream import f32_from_bits
        pos = (0.0, 0.0, 0.0)
        if entries:
            e = entries[-1]
            pos = (f32_from_bits(e[0]), f32_from_bits(e[1]), f32_from_bits(e[2]))
        return MovementData(position=pos, entries=tuple(entries))
    position = _vec(r)
    rotation = (r.bits(8), r.bits(8), r.bits(8), r.bits(8))
    vectors = tuple(r.bits(9) for _ in range(6))
    return MovementData(position=position, rotation=rotation, vectors=vectors,  # type: ignore[arg-type]
                        flag=r.flag())


def write_game_object_update(w: BitWriter, o: GameObjectState, sections: int) -> None:
    """Write the sections of ``o`` named by ``sections`` (bit 0 = section 1).

    Section 7 goes out only while ``o`` has a movement object and its data;
    section 8 (shape-object data) is never written.
    """

    def on(n: int) -> bool:
        return bool(sections & section_bit(n))

    if w.flag(on(1)):
        w.pstring(o.name)
    if w.flag(on(2)):
        _write_vec(w, o.scale)
    if w.flag(on(3)):
        w.pstring(o.shape)
    if w.flag(on(4)):
        w.pstring(o.skin)
    if w.flag(on(5)):
        _write_vec(w, o.position)
        _write_vec(w, o.axis)
        w.f32(o.angle)
    if w.flag(on(6)):
        w.pstring(o.movetype)
    if w.flag(on(7) and o.has_movement and o.has_movement_data):
        _write_movement(w, o.movetype, o.movement)
    w.flag(False)  # no shape data
    if w.flag(on(9)):
        w.pstring(o.chat)
    if w.flag(on(10)):
        w.pstring(o.script_classes)
    if w.flag(on(11)):
        for a in o.attr:
            if w.flag(bool(a)):
                w.pstring(a)
    if w.flag(on(12)):
        w.pstring(o.nickname)
        for c in o.nick_color:
            w.bits(c, 8)
    if w.flag(on(13)):
        w.bits(o.flags, 16)


def _write_movement(w: BitWriter, movetype: str, m: MovementData) -> None:
    if movetype == "list":
        for e in m.entries:
            w.flag(True)
            for v in e:
                w.u32(v)
        w.flag(False)
        return
    _write_vec(w, m.position)
    for q in m.rotation:
        w.bits(q, 8)
    for v in m.vectors:
        w.bits(v, 9)
    w.flag(m.flag)


# -- Camera -------------------------------------------------------------------------


@dataclass
class CameraState:
    """A Camera is a GameObject update, then flag -> int1 mode, flag -> (flag -> int12 followed ghost)."""

    object: GameObjectState = field(default_factory=GameObjectState)
    mode: int = 0
    follow_ghost: int = -1

    def copy(self) -> "CameraState":
        return replace(self, object=self.object.copy())


def read_camera_update(r: BitReader, c: CameraState) -> int:
    got = read_game_object_update(r, c.object)
    if r.flag():
        c.mode = r.bits(1)
    if r.flag():
        c.follow_ghost = r.bits(12) if r.flag() else -1
    return got


def write_camera_update(w: BitWriter, c: CameraState, sections: int) -> None:
    """A Camera update: the GameObject sections, then no mode and no followed ghost.

    The mode and follow flags are written absent: their layout has only a thin lab check, so
    this release leaves them to the client's scripts.
    """
    write_game_object_update(w, c.object, sections)
    w.flag(False)
    w.flag(False)


def full_game_object_mask(o: GameObjectState) -> int:
    """The sections a create carries: name, shape, transform and flags always, the rest when set."""
    m = section_bit(1) | section_bit(3) | section_bit(5) | section_bit(13)
    if o.scale != (0.0, 0.0, 0.0):
        m |= section_bit(2)
    if o.skin:
        m |= section_bit(4)
    if o.chat:
        m |= section_bit(9)
    if any(o.attr):
        m |= section_bit(11)
    if o.nickname:
        m |= section_bit(12)
    return m


def check_write_size(w: BitWriter) -> None:
    """Raise when a payload would wrap the int14 bit length (a real client crashes on that)."""
    if w.pos > MAX_WRITE_BITS:
        raise ValueError("payload of %d bits over the 14-bit length" % w.pos)


# -- Sun ----------------------------------------------------------------------------


@dataclass
class SunState:
    init: bool = False
    name: str = ""
    direction: Vec3 = (0.0, 0.0, 0.0)
    color: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    ambient: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def copy(self) -> "SunState":
        return replace(self)


def read_sun_update(r: BitReader, s: SunState) -> None:
    if not r.flag():
        return
    s.init = True
    s.name = r.pstring()
    s.direction = _vec(r)
    s.color = (r.f32(), r.f32(), r.f32(), r.f32())
    s.ambient = (r.f32(), r.f32(), r.f32(), r.f32())


def write_sun_update(w: BitWriter, s: SunState) -> None:
    """The whole Sun (init 1); layout bit-exact against the 379-bit vector."""
    w.flag(True)
    w.pstring(s.name)
    for v in s.direction:
        w.f32(v)
    for v in s.color:
        w.f32(v)
    for v in s.ambient:
        w.f32(v)


# -- Sky ----------------------------------------------------------------------------


@dataclass
class SkyFogVolume:
    values: Tuple[float, ...] = (0.0,) * 6
    flag: int = 0


@dataclass
class SkyCloudLayer:
    texture: str = ""
    height: float = 0.0
    speed: float = 0.0


@dataclass
class SkyState:
    """Every part after the name is guarded, so a later update carries only what is set."""

    init: bool = False
    name: str = ""
    visible_distance: float = 0.0
    textures: str = ""  # comma separated: front, right, back, left, top, bottom
    fog_color: Vec3 = (0.0, 0.0, 0.0)
    fog_volumes: Tuple[SkyFogVolume, ...] = ()
    options: Tuple[int, int, int] = (0, 0, 0)  # the three 8-bit bools, in wire order
    solid_color: Vec3 = (0.0, 0.0, 0.0)
    clouds: Tuple[SkyCloudLayer, ...] = (SkyCloudLayer(), SkyCloudLayer(), SkyCloudLayer())
    wind_velocity: Vec3 = (0.0, 0.0, 0.0)

    def copy(self) -> "SkyState":
        return replace(self)


def read_sky_update(r: BitReader, s: SkyState) -> None:
    init = r.flag()
    if init:
        s.init = True
        s.name = r.pstring()
    if r.flag():
        s.visible_distance = r.f32()
        s.textures = r.pstring()
    if init:
        s.fog_color = _vec(r)
        volumes = r.u32()
        if volumes > MAX_SKY_FOG_VOLUMES:
            raise DecodeError("too many sky fog volumes")
        o0 = r.u8()
        o1 = r.u8()
        s.solid_color = _vec(r)
        o2 = r.u8()
        s.options = (o0, o1, o2)
        r.flag()  # read and ignored
        vols = []
        for _ in range(volumes):
            values = tuple(r.f32() for _ in range(6))
            vols.append(SkyFogVolume(values, r.u8()))
        s.fog_volumes = tuple(vols)
        s.clouds = tuple(SkyCloudLayer(r.pstring(), r.f32(), r.f32()) for _ in range(3))
        s.wind_velocity = _vec(r)
        r.u32()  # unnamed
        if r.flag():
            for _ in range(5):
                r.u32()  # storm fog
    if r.flag():
        r.u8()  # mask 0x20
    if r.flag():
        r.u8()  # mask 0x40
    r.flag()  # bare flag (the writer repeats the init state)
    for n in (2, 3, 4, 3):  # masks 0x2, 0x4, 0x8, 0x10
        if r.flag():
            for _ in range(n):
                r.u32()


def write_sky_update(w: BitWriter, s: SkyState) -> None:
    """The whole Sky (init 1, material list 1, no storm fog, trailing flags 0,0,1,0,0,0,0).

    Bit-exact against the 956-bit vector. The cloud layers are written as the state carries
    them (three, as the reader requires).
    """
    if len(s.fog_volumes) > MAX_SKY_FOG_VOLUMES:
        raise ValueError("too many sky fog volumes")
    if len(s.clouds) != 3:
        raise ValueError("a Sky has three cloud layers")
    if len(s.textures.encode("latin-1", "replace")) > MAX_TEXTURE_LIST_BYTES:
        raise ValueError("sky texture list too long")
    w.flag(True)
    w.pstring(s.name)
    w.flag(True)
    w.f32(s.visible_distance)
    w.pstring(s.textures)
    _write_vec(w, s.fog_color)
    w.u32(len(s.fog_volumes))
    w.u8(s.options[0])
    w.u8(s.options[1])
    _write_vec(w, s.solid_color)
    w.u8(s.options[2])
    w.flag(False)
    for v in s.fog_volumes:
        for x in v.values:
            w.f32(x)
        w.u8(v.flag)
    for c in s.clouds:
        w.pstring(c.texture)
        w.f32(c.height)
        w.f32(c.speed)
    _write_vec(w, s.wind_velocity)
    w.u32(0)
    w.flag(False)  # no storm fog
    for b in (False, False, True, False, False, False, False):
        w.flag(b)
    check_write_size(w)


# -- TerrainBlock -------------------------------------------------------------------


@dataclass
class TerrainBlockState:
    """Settings only; the heights arrive as terrain chunk events."""

    init: bool = False
    name: str = ""
    square_size: int = 0  # metres per square (servers send 8)
    repeat: bool = False

    def copy(self) -> "TerrainBlockState":
        return replace(self)


def read_terrain_block_update(r: BitReader, t: TerrainBlockState) -> None:
    if not r.flag():
        t.init = True  # a create with init 0 still loads the terrain
        return
    t.init = True
    t.name = r.pstring()
    r.u32()  # stored, then reset to 1 when the block is added
    r.pstring()  # dropped
    r.pstring()  # dropped
    r.u32()  # dropped (1.0)
    r.u32()  # dropped (0.01)
    r.u32()  # dropped (8)
    t.square_size = r.u32()
    t.repeat = r.u8() != 0


def write_terrain_block_update(w: BitWriter, t: TerrainBlockState) -> None:
    """The whole TerrainBlock (init 1). No vector exists: layout from terrain-512.md section 1.

    The square size is bounded before writing (a real client crashed on 2**31 - 1).
    """
    if not MIN_SQUARE_SIZE <= t.square_size <= MAX_SQUARE_SIZE:
        raise ValueError("terrain square size outside %d..%d" % (MIN_SQUARE_SIZE, MAX_SQUARE_SIZE))
    w.flag(True)
    w.pstring(t.name)
    w.u32(0)
    w.pstring("")
    w.pstring("")
    w.f32(1.0)
    w.f32(0.01)
    w.u32(8)
    w.u32(t.square_size)
    w.u8(1 if t.repeat else 0)


# -- WaterBlock ---------------------------------------------------------------------


@dataclass
class WaterBlockState:
    """Only the name is guarded; every update carries the whole block."""

    init: bool = False
    name: str = ""
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # quaternion x, y, z, w
    scale: Vec3 = (0.0, 0.0, 0.0)
    textures: Tuple[str, ...] = ("",) * 5  # surface, specular mask, env over, env under, shore
    submerge_textures: Tuple[str, ...] = ("", "")
    liquid_type: int = 0
    density: float = 0.0
    viscosity: float = 0.0
    wave_magnitude: float = 0.0
    opacity: float = 0.0
    env_map_intensity: float = 0.0
    remove_wet_edges: bool = False
    use_depth_mask: bool = False
    shading: Tuple[float, ...] = (0.0,) * 12
    specular_color: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    specular_power: float = 0.0
    ignore_terrain: bool = False

    def copy(self) -> "WaterBlockState":
        return replace(self)


def _quaternion(r: BitReader) -> Tuple[float, float, float, float]:
    """Torque's compact rotation: x, y, z and a flag "w is negative"."""
    x, y, z = r.f32(), r.f32(), r.f32()
    negative = r.flag()
    ww = 1.0 - x * x - y * y - z * z
    w = math.sqrt(ww) if ww > 0 else 0.0
    return (x, y, z, -w if negative else w)


def read_water_block_update(r: BitReader, wb: WaterBlockState) -> None:
    if r.flag():
        wb.name = r.pstring()
    wb.init = True
    wb.position = _vec(r)
    wb.rotation = _quaternion(r)
    wb.scale = _vec(r)
    wb.textures = tuple(r.pstring() for _ in range(5))
    wb.submerge_textures = tuple(r.pstring() for _ in range(2))
    wb.liquid_type = r.u32()
    wb.density = r.f32()
    wb.viscosity = r.f32()
    wb.wave_magnitude = r.f32()
    wb.opacity = r.f32()
    wb.env_map_intensity = r.f32()
    wb.remove_wet_edges = r.u8() != 0
    wb.use_depth_mask = r.u8() != 0
    wb.shading = tuple(r.f32() for _ in range(12))
    wb.specular_color = tuple(r.u8() / 255.0 for _ in range(4))  # type: ignore[assignment]
    wb.specular_power = r.f32()
    wb.ignore_terrain = r.u8() != 0


#: Bounds the water writer holds its input to (the reader accepts anything; a real client's limits are unknown).
MAX_WATER_FLOAT = 1.0e4
MAX_WATER_LIQUID_TYPE = 255


def f32_round(x: float) -> float:
    """``x`` as the nearest 32-bit float (what a write-then-read gives back)."""
    return f32_from_bits(f32_to_bits(x))


def write_water_block_update(w: BitWriter, wb: WaterBlockState) -> None:
    """The whole WaterBlock (name flag 1), the exact mirror of :func:`read_water_block_update`.

    EVIDENCE CLASS: static read only. The layout is the reader above, itself a port of the
    third-party engine reproduction (terrain-512.md section 199-217 of the notes) with "a thin
    lab check" and no hex vector. A real 5.12 client has never been shown these bytes: the only
    thing proven is that our own reader decodes what this writes, every field, bit for bit
    (``tests/test_link3d_server_water.py``). Treat the layout as unconfirmed until a real
    client draws a pond from it.

    The state must be canonical (see :func:`~.scene.water_state`): floats already 32-bit, the
    rotation a unit quaternion whose ``w`` is the one the reader recomputes, specular colour
    channels multiples of 1/255. A non-canonical state is refused with ``ValueError`` rather than
    written lossily, so the round trip is exact by construction.
    """
    if len(wb.textures) != 5 or len(wb.submerge_textures) != 2 or len(wb.shading) != 12 \
            or len(wb.specular_color) != 4:
        raise ValueError("a water block has 5 textures, 2 submerge textures, 12 shading floats, 4 colour channels")
    if not 0 <= wb.liquid_type <= MAX_WATER_LIQUID_TYPE:
        raise ValueError("water liquid type outside 0..%d" % MAX_WATER_LIQUID_TYPE)
    floats = (*wb.position, *wb.rotation[:3], *wb.scale, wb.density, wb.viscosity, wb.wave_magnitude, wb.opacity,
              wb.env_map_intensity, *wb.shading, wb.specular_power)
    for x in floats:
        if not math.isfinite(x) or abs(x) > 1.0e6 or f32_round(x) != x:
            raise ValueError("a water float is non-finite, out of range or not a 32-bit value")
    x, y, z, qw = wb.rotation
    ww = 1.0 - x * x - y * y - z * z
    expect = math.sqrt(ww) if ww > 0 else 0.0
    if abs(qw) != expect:
        raise ValueError("water rotation is not canonical (w must be sqrt(1-x^2-y^2-z^2) up to sign)")
    channels = []
    for c in wb.specular_color:
        k = round(c * 255.0)
        if not 0 <= k <= 255 or k / 255.0 != c:
            raise ValueError("water specular colour channels must be multiples of 1/255 in 0..1")
        channels.append(k)
    for t in (*wb.textures, *wb.submerge_textures, wb.name):
        if len(t.encode("latin-1", "replace")) > MAX_TEXTURE_LIST_BYTES:
            raise ValueError("a water string is too long")
    w.flag(True)
    w.pstring(wb.name)
    _write_vec(w, wb.position)
    w.f32(x)
    w.f32(y)
    w.f32(z)
    w.flag(qw < 0)
    _write_vec(w, wb.scale)
    for t in wb.textures:
        w.pstring(t)
    for t in wb.submerge_textures:
        w.pstring(t)
    w.u32(wb.liquid_type)
    for v in (wb.density, wb.viscosity, wb.wave_magnitude, wb.opacity, wb.env_map_intensity):
        w.f32(v)
    w.u8(1 if wb.remove_wet_edges else 0)
    w.u8(1 if wb.use_depth_mask else 0)
    for v in wb.shading:
        w.f32(v)
    for k in channels:
        w.u8(k)
    w.f32(wb.specular_power)
    w.u8(1 if wb.ignore_terrain else 0)
    check_write_size(w)


#: Object classes this module decodes, by the name the connect accept gives.
DECODERS = {
    "GameObject": (GameObjectState, lambda r, s: read_game_object_update(r, s)),
    "Camera": (CameraState, lambda r, s: read_camera_update(r, s)),
    "Sun": (SunState, lambda r, s: read_sun_update(r, s)),
    "Sky": (SkyState, lambda r, s: read_sky_update(r, s)),
    "TerrainBlock": (TerrainBlockState, lambda r, s: read_terrain_block_update(r, s)),
    "WaterBlock": (WaterBlockState, lambda r, s: read_water_block_update(r, s)),
}
