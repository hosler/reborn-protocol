"""What a host hands the server link: plain dataclasses, no behaviour that touches the wire.

Everything is sanitised when it is turned into wire state (:func:`object_state`): strings are
cut to the lengths in :mod:`.limits`, floats made finite and bounded, colours and flags masked.
The terrain is compiled once (:meth:`TerrainSpec.compile`, cached on the spec) into the 256
settled, compressed chunks, so one scene can serve many links.

``facing`` is a port of the helper of the same purpose in ``g3dmini.py`` (Apache-2.0, see NOTICE
at the repository root; upstream file: third-party/Graal_analysis/graal3d/examples/g3dmini/g3dmini.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

from .limits import (MAX_CHAT_BYTES, MAX_COORDINATE, MAX_NAME_BYTES, MAX_NICKNAME_BYTES, MAX_SHAPE_BYTES,
                     MAX_SQUARE_SIZE, MIN_SQUARE_SIZE, MAX_TEXTURE_LIST_BYTES)
from .objects import (MAX_WATER_FLOAT, MAX_WATER_LIQUID_TYPE, GameObjectState, Vec3, WaterBlockState, f32_round)
from .terrain import GRID, StreamChunk, TerrainBuildError, heightmap_to_chunks, write_heights_info

FLAG_PLAYER = 0x08 | 0x40  # solid and collision, as a real client's own object


def finite(v: float, limit: float = MAX_COORDINATE) -> float:
    """``v`` as a finite float inside +-``limit`` (NaN becomes 0)."""
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if f != f:
        return 0.0
    return max(-limit, min(limit, f))


def clean_vec(v: Sequence[float], limit: float = MAX_COORDINATE) -> Vec3:
    a, b, c = (finite(x, limit) for x in tuple(v)[:3])
    return (a, b, c)


def clean_text(s: object, limit: int) -> str:
    """Latin-1 text of at most ``limit`` characters with control characters removed."""
    text = str(s)[:limit]
    return "".join(ch if 32 <= ord(ch) < 256 and ord(ch) != 127 else "?" for ch in text)


def clean_axis_angle(axis: Sequence[float], angle: float) -> Tuple[Vec3, float]:
    ax = clean_vec(axis, 1.0e3)
    if not any(ax):
        return (0.0, 0.0, 1.0), 0.0
    return ax, finite(angle, 1.0e3)


@dataclass
class SceneObject:
    """One GameObject the host wants clients to see. ``key`` is the host's id for it."""

    key: Hashable
    name: str = ""
    shape: str = ""
    skin: str = ""
    position: Vec3 = (0.0, 0.0, 0.0)
    axis: Vec3 = (0.0, 0.0, 1.0)
    angle: float = 0.0
    scale: Vec3 = (0.0, 0.0, 0.0)          # (0,0,0): the shape's own size
    chat: str = ""
    nickname: str = ""
    nick_color: Tuple[int, int, int, int] = (255, 255, 255, 255)
    flags: int = FLAG_PLAYER


def object_state(o: SceneObject) -> GameObjectState:
    """The sanitised wire state of ``o``."""
    axis, angle = clean_axis_angle(o.axis, o.angle)
    return GameObjectState(
        name=clean_text(o.name, MAX_NAME_BYTES), scale=clean_vec(o.scale, 1.0e4),
        shape=clean_text(o.shape, MAX_SHAPE_BYTES), skin=clean_text(o.skin, MAX_SHAPE_BYTES),
        position=clean_vec(o.position), axis=axis, angle=angle, has_transform=True,
        chat=clean_text(o.chat, MAX_CHAT_BYTES), nickname=clean_text(o.nickname, MAX_NICKNAME_BYTES),
        nick_color=tuple(int(c) & 0xFF for c in (tuple(o.nick_color) + (255,) * 4)[:4]),  # type: ignore[arg-type]
        flags=int(o.flags) & 0xFFFF)


@dataclass(frozen=True)
class PreparedObject:
    """An object's validated, sanitised wire state, built once by :func:`prepare_object` and applied
    to any number of links with :meth:`~.server_link.ServerLink.upsert_prepared`. The instance is
    immutable and holds no per-link state; ``state`` is shared by every link that applies it and is
    never modified by them (treat it as read-only)."""

    key: Hashable
    state: GameObjectState


def prepare_object(o: SceneObject) -> PreparedObject:
    """Validate ``o`` (``ValueError`` exactly as :func:`validate_object`) and build its wire state."""
    validate_object(o)
    return PreparedObject(o.key, object_state(o))


@dataclass
class CompiledTerrain:
    chunks: Dict[Tuple[int, int], StreamChunk]
    heights_info: bytes
    name: str
    square_size: int
    repeat: bool


@dataclass
class TerrainSpec:
    """A 256 x 256 heightmap in metres (``heights[y][x]``) and optional material ids 0..30."""

    heights: Sequence[Sequence[float]]
    materials: Optional[Sequence[Sequence[int]]] = None
    material_names: Sequence[str] = ("terrain.png",)
    square_size: int = 8
    repeat: bool = False
    name: str = "Terrain"
    _compiled: Optional[CompiledTerrain] = field(default=None, repr=False, compare=False)

    def compile(self) -> CompiledTerrain:
        if self._compiled is None:
            if not MIN_SQUARE_SIZE <= self.square_size <= MAX_SQUARE_SIZE:
                raise TerrainBuildError("square size outside %d..%d" % (MIN_SQUARE_SIZE, MAX_SQUARE_SIZE))
            self._compiled = CompiledTerrain(
                heightmap_to_chunks(self.heights, self.materials), write_heights_info(self.material_names),
                clean_text(self.name, MAX_NAME_BYTES), self.square_size, self.repeat)
        return self._compiled


@dataclass
class SunSpec:
    direction: Vec3 = (0.57735, 0.57735, -0.57735)
    color: Tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)
    ambient: Tuple[float, float, float, float] = (0.3, 0.3, 0.35, 1.0)
    name: str = "Sun"


@dataclass
class SkySpec:
    textures: str = "sky_fr,sky_rt,sky_bk,sky_lf,sky_up,sky_dn"   # front, right, back, left, top, bottom
    visible_distance: float = 500.0
    fog_color: Vec3 = (0.5, 0.6, 0.8)
    options: Tuple[int, int, int] = (1, 0, 0)
    solid_color: Vec3 = (0.4, 0.6, 0.9)
    name: str = "Sky"


#: Water blocks one scene may hold.
MAX_WATERS = 32
#: Largest horizontal or vertical extent of one water block, metres.
MAX_WATER_EXTENT = 1.0e4
#: Longest texture name of a water block; a bare stem or a file name, no path.
MAX_WATER_TEXTURE_BYTES = 64
_TEXTURE_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.")


@dataclass
class WaterSpec:
    """One WaterBlock the host wants clients to see. ``key`` is the host's id for it.

    ``position`` is the corner of the block (x, y, and the z of its bottom), ``extent`` its size
    (x, y, depth); the surface is the top of the box, :attr:`surface_height`
    (see :meth:`pond`). That "top of the box is the surface" rule is the Torque convention as
    remembered, NOT confirmed by any note we hold.

    EVIDENCE CLASS: the wire layout (see :func:`~.objects.write_water_block_update`) is a static
    read plus a thin lab check; no real client has seen it. Texture slots are bare names the client
    fetches over the file channel (surface, specular mask, env over, env under, shore); an empty
    name leaves a slot unused.
    """

    key: Hashable
    name: str = "Water"
    position: Vec3 = (0.0, 0.0, 0.0)
    extent: Vec3 = (16.0, 16.0, 2.0)
    rotation: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)   # unit quaternion x, y, z, w
    textures: Tuple[str, ...] = ("", "", "", "", "")
    submerge_textures: Tuple[str, ...] = ("", "")
    liquid_type: int = 0
    density: float = 1.0
    viscosity: float = 1.0
    wave_magnitude: float = 0.3
    opacity: float = 0.6
    env_map_intensity: float = 0.5
    remove_wet_edges: bool = False
    use_depth_mask: bool = False
    shading: Tuple[float, ...] = (0.0,) * 12
    specular_color: Tuple[int, int, int, int] = (255, 255, 255, 255)   # 0..255 per channel
    specular_power: float = 12.0
    ignore_terrain: bool = False

    @property
    def surface_height(self) -> float:
        return self.position[2] + self.extent[2]

    @classmethod
    def pond(cls, key: Hashable, x: float, y: float, size_x: float, size_y: float, surface: float,
             depth: float = 2.0, **kw: Any) -> "WaterSpec":
        """A block whose corner is (x, y), sized ``size_x`` by ``size_y`` with its surface at ``surface``."""
        return cls(key, position=(x, y, surface - depth), extent=(size_x, size_y, depth), **kw)


@dataclass
class Scene:
    terrain: Optional[TerrainSpec] = None
    sun: Optional[SunSpec] = None
    sky: Optional[SkySpec] = None
    objects: List[SceneObject] = field(default_factory=list)
    waters: List[WaterSpec] = field(default_factory=list)
    spawn: Vec3 = (0.0, 0.0, 1.0)
    camera_offset: Vec3 = (0.0, -5.0, 2.0)
    player_shape: str = ""


def facing(position: Vec3, target: Vec3) -> Tuple[Vec3, Vec3, float]:
    """A transform at ``position`` whose forward axis (+y) looks at ``target``; the angle is
    negated because the clients turn opposite to the right-hand rule (lab, 5.12 and 4.20r6)."""
    d = [t - p for t, p in zip(target, position)]
    flat = math.hypot(d[0], d[1])
    if flat == 0 and d[2] == 0:
        return (position, (0.0, 0.0, 1.0), 0.0)
    yaw = 0.0 if flat == 0 else math.atan2(-d[0], d[1])
    pitch = math.atan2(d[2], flat)
    sz, cz = math.sin(yaw / 2), math.cos(yaw / 2)
    sx, cx = math.sin(pitch / 2), math.cos(pitch / 2)
    qw, v = cz * cx, (cz * sx, sz * sx, sz * cx)
    n = math.sqrt(sum(c * c for c in v))
    if n < 1e-6:
        return (position, (0.0, 0.0, 1.0), 0.0)
    return (position, (v[0] / n, v[1] / n, v[2] / n), -2 * math.atan2(n, qw))


# -- validation at the API boundary ------------------------------------------------------------

def _numbers(what: str, v: object, n: int, integer: bool = False) -> None:
    """Raise ``ValueError`` unless ``v`` is a sequence of exactly ``n`` finite numbers."""
    try:
        items = tuple(v)  # type: ignore[call-overload]
    except TypeError:
        raise ValueError("%s must be a sequence of %d numbers" % (what, n)) from None
    if len(items) != n:
        raise ValueError("%s needs exactly %d numbers, got %d" % (what, n, len(items)))
    for x in items:
        if isinstance(x, bool) or not isinstance(x, (int,) if integer else (int, float)):
            raise ValueError("%s holds a non-%s value %r" % (what, "integer" if integer else "numeric", x))
        if not math.isfinite(x):
            raise ValueError("%s holds a non-finite value" % what)


def _number(what: str, v: object) -> None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError("%s must be a finite number" % what)


def _text(what: str, v: object) -> None:
    if not isinstance(v, str):
        raise ValueError("%s must be a string" % what)


def validate_object(o: SceneObject) -> None:
    try:
        hash(o.key)
    except TypeError:
        raise ValueError("an object key must be hashable") from None
    for n in ("name", "shape", "skin", "chat", "nickname"):
        _text("object " + n, getattr(o, n))
    _numbers("object position", o.position, 3)
    _numbers("object axis", o.axis, 3)
    _numbers("object scale", o.scale, 3)
    _numbers("object nick_color", o.nick_color, 4, integer=True)
    _number("object angle", o.angle)
    if isinstance(o.flags, bool) or not isinstance(o.flags, int):
        raise ValueError("object flags must be an integer")


def _water_text(what: str, v: object, empty_ok: bool) -> None:
    _text(what, v)
    assert isinstance(v, str)
    if not v and not empty_ok:
        raise ValueError("%s must not be empty" % what)
    if len(v) > MAX_WATER_TEXTURE_BYTES or not set(v) <= _TEXTURE_CHARS or ".." in v:
        raise ValueError("%s must be at most %d characters of letters, digits, '_', '-' and '.'"
                         % (what, MAX_WATER_TEXTURE_BYTES))


def validate_water(k: WaterSpec) -> None:
    """Raise ``ValueError`` for a water spec the server would not write: a non-finite or out-of-range
    number, a wrong tuple length, a texture name with a path or odd characters, a non-unit rotation."""
    try:
        hash(k.key)
    except TypeError:
        raise ValueError("a water key must be hashable") from None
    _water_text("water name", k.name, empty_ok=False)
    _numbers("water position", k.position, 3)
    _numbers("water extent", k.extent, 3)
    _numbers("water rotation", k.rotation, 4)
    for what, v, n in (("water textures", k.textures, 5), ("water submerge_textures", k.submerge_textures, 2)):
        try:
            items = tuple(v)
        except TypeError:
            raise ValueError("%s must be a sequence of %d names" % (what, n)) from None
        if len(items) != n:
            raise ValueError("%s needs exactly %d names, got %d" % (what, n, len(items)))
        for t in items:
            _water_text(what, t, empty_ok=True)
    _numbers("water shading", k.shading, 12)
    _numbers("water specular_color", k.specular_color, 4, integer=True)
    for n in ("density", "viscosity", "wave_magnitude", "opacity", "env_map_intensity", "specular_power"):
        _number("water " + n, getattr(k, n))
        if abs(getattr(k, n)) > MAX_WATER_FLOAT:
            raise ValueError("water %s is out of range" % n)
    for n in ("remove_wet_edges", "use_depth_mask", "ignore_terrain"):
        if not isinstance(getattr(k, n), bool):
            raise ValueError("water %s must be a bool" % n)
    if isinstance(k.liquid_type, bool) or not isinstance(k.liquid_type, int) \
            or not 0 <= k.liquid_type <= MAX_WATER_LIQUID_TYPE:
        raise ValueError("water liquid_type must be an integer 0..%d" % MAX_WATER_LIQUID_TYPE)
    if any(abs(c) > MAX_COORDINATE for c in k.position):
        raise ValueError("water position outside +-%g" % MAX_COORDINATE)
    if any(not 0.0 < e <= MAX_WATER_EXTENT for e in k.extent):
        raise ValueError("water extent must be above 0 and at most %g per axis" % MAX_WATER_EXTENT)
    if any(abs(x) > MAX_WATER_FLOAT for x in k.shading):
        raise ValueError("water shading is out of range")
    if any(not 0 <= c <= 255 for c in k.specular_color):
        raise ValueError("water specular_color channels are 0..255")
    if abs(math.sqrt(sum(q * q for q in k.rotation)) - 1.0) > 1.0e-3:
        raise ValueError("water rotation must be a unit quaternion")


def water_state(k: WaterSpec) -> WaterBlockState:
    """The canonical wire state of ``k`` (floats rounded to 32 bit, rotation ``w`` the one the reader
    recomputes, colour channels k/255), so a write-then-read round trip returns it exactly."""
    validate_water(k)
    f = f32_round
    x, y, z = (f(q) for q in k.rotation[:3])
    ww = 1.0 - x * x - y * y - z * z
    w = math.sqrt(ww) if ww > 0 else 0.0
    return WaterBlockState(
        init=True, name=clean_text(k.name, MAX_NAME_BYTES), position=tuple(f(c) for c in k.position),  # type: ignore[arg-type]
        rotation=(x, y, z, -w if k.rotation[3] < 0 else w), scale=tuple(f(c) for c in k.extent),  # type: ignore[arg-type]
        textures=tuple(k.textures), submerge_textures=tuple(k.submerge_textures), liquid_type=k.liquid_type,
        density=f(k.density), viscosity=f(k.viscosity), wave_magnitude=f(k.wave_magnitude), opacity=f(k.opacity),
        env_map_intensity=f(k.env_map_intensity), remove_wet_edges=k.remove_wet_edges,
        use_depth_mask=k.use_depth_mask, shading=tuple(f(c) for c in k.shading),
        specular_color=tuple(int(c) / 255.0 for c in k.specular_color),  # type: ignore[arg-type]
        specular_power=f(k.specular_power), ignore_terrain=k.ignore_terrain)


def validate_sun(k: SunSpec) -> None:
    _text("sun name", k.name)
    _numbers("sun direction", k.direction, 3)
    _numbers("sun color", k.color, 4)
    _numbers("sun ambient", k.ambient, 4)


def validate_sky(k: SkySpec) -> None:
    _text("sky name", k.name)
    _text("sky textures", k.textures)
    _number("sky visible_distance", k.visible_distance)
    _numbers("sky fog_color", k.fog_color, 3)
    _numbers("sky solid_color", k.solid_color, 3)
    _numbers("sky options", k.options, 3, integer=True)


def validate_scene(sc: Scene) -> None:
    """Raise ``ValueError`` for any spec with a wrong tuple length, a non-number or a non-finite
    number. The host gets the error at ``set_scene`` / ``upsert_object``, never inside ``poll``."""
    _numbers("scene spawn", sc.spawn, 3)
    _numbers("scene camera_offset", sc.camera_offset, 3)
    _text("scene player_shape", sc.player_shape)
    if sc.sun is not None:
        validate_sun(sc.sun)
    if sc.sky is not None:
        validate_sky(sc.sky)
    for o in sc.objects:
        validate_object(o)
    if len(sc.waters) > MAX_WATERS:
        raise ValueError("a scene holds at most %d water blocks" % MAX_WATERS)
    keys = set()
    for k in sc.waters:
        validate_water(k)
        if k.key in keys:
            raise ValueError("duplicate water key %r" % (k.key,))
        keys.add(k.key)
    t = sc.terrain
    if t is not None and not MIN_SQUARE_SIZE <= t.square_size <= MAX_SQUARE_SIZE:
        raise ValueError("terrain square size outside %d..%d" % (MIN_SQUARE_SIZE, MAX_SQUARE_SIZE))
