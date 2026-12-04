"""Replicator ground cover as pure data: where the copies of a replicator stand.

Given a :class:`~.objects.ReplicatorState`, the control object's position and a ground callback
this yields the instances (position, scale, turn, picked shape) a renderer draws. No I/O, no
renderer, no clock. Cover grows on 8-unit cells in a ``(2r+1)^2`` block around the control object
(not around the replicator), a cell growing only when its corner lies in the world x/y box; each
cell draws from stock Torque's R250 generator seeded with ``seed + 256*(cy & 255) + (cx & 255)``.

Modified port of ``render/replicate.cpp`` of the third-party 3D engine reproduction (Apache-2.0, see
NOTICE at the repository root; upstream file:
third-party/graal-client-repro/common/cpp/graal3dengine/render/replicate.cpp, with
third-party/graal-client-repro/common/cpp/graal3dengine/render/replicate.hpp), checked against
third-party/Graal_analysis/torque/replicators-512.md.

Where the notes and the port differ, and what this follows:

* The upper bound of the height box: the notes say ``boxmin.z <= z < boxmax.z`` (read from the
  client binary), the port drops only ``z > boxmax.z``. This follows the notes.
* The slope limit: the notes drop a copy when ``sin(90 - slope) > normal.z``; the port treats a
  limit of 0 or less as "no limit". This follows the notes for every limit, including 0 (the two
  agree for limits above 0).
* The block's centre cell: the notes say the position is "snapped to the grid"; the port rounds
  half up (``floor(x / 8 + 0.5)``), the only rule that fit its lab runs. This follows the port.
* The dead origin cell (no cover while the control cell is (0, 0)), the equal min/max rule (no
  count draw) and the larger-minimum-raises-the-maximum rule are in both.
* Not modelled, as in the port: surface type and exclusion, terrain alignment, interiors, statics
  and water as ground (only terrain is tried), animated shapes' extra draw, and the grass classes'
  floor of about 8 cells of radius that the notes saw on the real client (not narrowed there).
* The grass piece's own draws (yaw, the tilt draw) are the port's own choice, not measured.

Hostile input: a non-finite float is replaced (scale by 1, the rest by 0) where the port would pass
it on, and the work is capped (:data:`MAX_REPLICAS` instances in all, and per step a work budget; see
:class:`CoverSet`).
"""
from __future__ import annotations

import math
import struct
from bisect import bisect_right
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Dict, Hashable, Iterator, List, Mapping, NamedTuple, Optional, Tuple

from .objects import MAX_REPLICATOR_FLOAT, ReplicatorState

#: Cell size, world units.
CELL = 8.0
#: Copies and pieces returned by one call at most.
MAX_REPLICAS = 20000
#: Ground tests (and cell draws) one call makes at most, so a block of 129 x 129 cells whose ground never
#: answers still ends quickly.
MAX_ATTEMPTS = 10 * MAX_REPLICAS
MIN_RADIUS = 1
MAX_RADIUS = 64
#: Per-cell count limits: shapes and grass.
MAX_SHAPE_COUNT = 20
MAX_GRASS_COUNT = 100
#: A grass card's side before its x and y scale.
GRASS_CARD = 0.6
#: Lift of a grass card above the ground, against depth fighting (the port's own value).
GRASS_LIFT = 0.02
#: Work units charged to a cell whose stream passed 40 draws and so completed its 250-word table (about 65 us on the
#: development machine, against about 5 us for a ground test): a seeding is cheap for a cell of a few draws and not
#: for a long one, and the budget counts time, not calls.
FILL_WORK = 14
#: Terrain ray height range.
RAY_TOP = 2000.0
RAY_BOTTOM = -2000.0

#: ``ground(x, y)`` -> ``(z, normal_z)`` of the first ground a ray down from z 2000 meets, or ``None``.
Ground = Callable[[float, float], Optional[Tuple[float, float]]]


def _i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


_F32 = struct.Struct("<f")
_PACK_F32, _UNPACK_F32 = _F32.pack, _F32.unpack


def _f32(x: float) -> float:
    return _UNPACK_F32(_PACK_F32(x))[0]


_PM_MOD = 2147483647
_PM_POW = [1]
for _ in range(500):
    _PM_POW.append(_PM_POW[-1] * 16807 % _PM_MOD)

_PM_INV = pow(16807, -1, _PM_MOD)

_PM_LOW = _PM_POW[1:251]
_PM_HIGH = _PM_POW[251:501]
#: The 32 words the seeding forces a top bit onto: (mask, msb) for word 7j + 3.
_FORCE = [(0xFFFFFFFF >> j, 0x80000000 >> j) for j in range(32)]
#: The same by word index: (mask, msb) for the 32 forced words, ``None`` for the rest.
_FORCE_AT: List[Optional[Tuple[int, int]]] = [None] * 250
for _j, _f in enumerate(_FORCE):
    _FORCE_AT[7 * _j + 3] = _f


def _pm_step(s: int) -> int:
    """One step of the port's Park-Miller loop with C int32 arithmetic."""
    hi = -(-s // 127773) if s < 0 else s // 127773          # C division truncates toward zero
    lo = s - hi * 127773
    s = _i32(16807 * lo - 2836 * hi)
    if s <= 0:
        s = _i32(s + 2147483647)
    return s


class R250:
    """Stock Torque's ``MRandomR250``: a 250-word shift register seeded from a Park-Miller stream."""

    def __init__(self, seed: int) -> None:
        s = _i32(seed)
        s = 1 if s == 0 else (-s if s < 0 else s)    # the port's -(seed + 1) + 1 on a negative seed
        s = _i32(s)
        self._i = 0
        self._draws = 0
        self.filled = False                          # the lazy table was completed in one pass (see :meth:`_fill`)
        if 0 < s < _PM_MOD:
            # Park-Miller is s -> 16807 s mod (2^31 - 1); the port's Schrage form gives the same value for
            # every s in 1..2^31-2, so word k of the table is a power times the seed. A cell that draws a
            # few numbers (most do) then costs a few words, not the 500 steps of the eager seeding.
            self._seed: Optional[int] = s
            self._buf: List[Optional[int]] = [None] * 250
            return
        # s == 2^31 - 1 (0 mod the modulus) or the int32 minimum: the first step of the port's loop lands on an
        # ordinary value s1, and every later word is a power times it, so the table form serves from a seed s0
        # with 16807 s0 = s1 (mod 2^31 - 1).
        s1 = _pm_step(s)
        if 0 < s1 < _PM_MOD:
            self._seed = s1 * _PM_INV % _PM_MOD
            self._buf = [None] * 250
            return
        self._seed = None
        if s1 == s:                                  # 2^31 - 1 is a fixed point of the loop: every word is the same
            buf, hi_bit = [s & 0xFFFFFFFF] * 250, [s > 0x40000000] * 250
        else:
            self.filled = True                       # stepwise seeding costs more than a normal one: charged like a fill
            buf, hi_bit = self._seed_stepwise(s)
        for i in range(250):
            if hi_bit[i]:
                buf[i] |= 0x80000000
        for j, (mask, msb) in enumerate(_FORCE):
            k = 7 * j + 3
            buf[k] = (buf[k] & mask) | msb
        self._buf = buf  # type: ignore[assignment]

    def _word(self, k: int) -> int:
        w = self._buf[k]
        if w is None:
            s, m = self._seed, _PM_MOD
            w = _PM_LOW[k] * s % m | (0x80000000 if _PM_HIGH[k] * s % m > 0x40000000 else 0)  # type: ignore[operator]
            if k % 7 == 3 and k < 7 * 32:
                mask, msb = _FORCE[k // 7]
                w = (w & mask) | msb
            self._buf[k] = w
        return w

    def _fill(self) -> None:
        """The words not yet derived, all at once (what :meth:`_word` gives one by one: the same value, the same
        forced top bit on word 7j + 3; a word already drawn from and overwritten keeps its value)."""
        s, m = self._seed, _PM_MOD
        buf, low, high, forced = self._buf, _PM_LOW, _PM_HIGH, _FORCE_AT
        for k in range(250):
            if buf[k] is None:
                w = (low[k] * s % m) | (0x80000000 if high[k] * s % m > 0x40000000 else 0)  # type: ignore[operator]
                f = forced[k]
                buf[k] = w if f is None else (w & f[0]) | f[1]
        self._seed = None
        self.filled = True

    @staticmethod
    def _seed_stepwise(s: int):
        """The port's own Park-Miller loop with C int32 arithmetic (what the table form does not cover: an edge seed whose first step is not an ordinary value)."""

        def pm() -> int:
            nonlocal s
            s = _pm_step(s)
            return s

        buf = [pm() & 0xFFFFFFFF for _ in range(250)]
        return buf, [pm() > 0x40000000 for _ in range(250)]

    def next(self) -> int:
        """The next word shifted right once (31 bits), as stock Torque's ``randI``."""
        i = self._i
        j = i - 147 if i >= 147 else i + 103
        if self._seed is not None:
            n = self._word(i) ^ self._word(j)
            self._draws += 1
            if self._draws == 40:                    # a long draw: materialise the rest in one pass
                self._fill()
        else:
            n = self._buf[i] ^ self._buf[j]          # type: ignore[operator]
        self._buf[i] = n
        self._i = 0 if i == 249 else i + 1
        return n >> 1

    def unit(self) -> float:
        """``next() / 2^31`` in [0, 1), as a 32-bit float."""
        if self._seed is not None:
            return _f32(self.next() / 2147483648.0)
        buf, i = self._buf, self._i                  # the table is complete: next() inlined (the hot path of a long stream)
        n = buf[i] ^ buf[i - 147 if i >= 147 else i + 103]    # type: ignore[operator]
        buf[i] = n
        self._i = 0 if i == 249 else i + 1
        return _UNPACK_F32(_PACK_F32((n >> 1) / 2147483648.0))[0]


def cell_seed(seed: int, cx: int, cy: int) -> int:
    """The R250 seed of cell ``(cx, cy)``: ``seed + 256 * (cy & 255) + (cx & 255)``, wrapped to int32."""
    return _i32(seed + 256 * (cy & 255) + (cx & 255))


def clamp_counts(lo: int, hi: int, limit: int) -> Tuple[int, int]:
    """Counts clamped to 0..limit, a minimum above the maximum raising the maximum."""
    lo = max(0, min(limit, lo))
    hi = max(0, min(limit, hi))
    return lo, (lo if lo > hi else hi)


def cell_count(seed: int, cx: int, cy: int, min_objects: int, max_objects: int, limit: int = MAX_SHAPE_COUNT) -> int:
    """The count a cell grows (``replicatorCellCount`` of the port)."""
    lo, hi = clamp_counts(min_objects, max_objects, limit)
    if lo == hi:
        return lo                                    # no draw
    return lo + R250(cell_seed(seed, cx, cy)).next() % (hi - lo + 1)


@dataclass
class ShapeInstance:
    """One copy of a shape: position at the ground hit plus ``offset_z``, turns in degrees, scale."""

    x: float
    y: float
    z: float
    shape: str
    index: int                                       # position of ``shape`` in the split list
    rotate: Tuple[float, float, float]               # x, y, z degrees (applied z, then y, then x)
    scale: Tuple[float, float, float]                # x, y, z


@dataclass
class GrassInstance:
    """One flat card: its centre (ground plus ``offset_z`` plus :data:`GRASS_LIFT`), material, scale and yaw."""

    x: float
    y: float
    z: float
    material: int                                    # index into the split name list (texture)
    scale_x: float
    scale_y: float
    yaw: float                                       # radians


def split_names(shape_files: str) -> List[str]:
    """The comma separated list, each part trimmed of spaces and tabs, empty parts dropped (the port's rule)."""
    out = []
    for part in shape_files.split(","):
        part = part.strip(" \t")
        if part:
            out.append(part)
    return out


def _num(v: float, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(f):
        return default
    return max(-MAX_REPLICATOR_FLOAT, min(MAX_REPLICATOR_FLOAT, f))


def _vec(v: Tuple[float, float, float], default: float = 0.0) -> Tuple[float, float, float]:
    return (_num(v[0], default), _num(v[1], default), _num(v[2], default))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _ranged(lo: float, hi: float, t: float) -> float:
    return _lerp(lo, hi, t) if lo <= hi else _lerp(hi, lo, t)


# -- the block of cells ---------------------------------------------------------------------------

Rect = Tuple[int, int, int, int]       # x0, x1, y0, y1 in cell units, both ends inclusive


def centre_cell(control: Tuple[float, float, float], origin_dead_spot: bool = True) -> Optional[Tuple[int, int]]:
    """The cell the block centres on (the control position rounded half up, ``floor(x / 8 + 0.5)``), or
    ``None`` while the control object's cell (cut toward zero) is (0, 0): nothing grows then.

    ``origin_dead_spot=False`` drops that dead spot: the rounding rule applies there too, so the block centres on
    (0, 0), (1, 0), ... as the control object moves around the origin. The reference client does NOT do this (it
    grows nothing at all in the origin cell); a renderer may want it where the spawn point is the world origin, so
    that grass neither is missing at the spawn nor vanishes whenever the player crosses the map centre."""
    x, y = _num(control[0]), _num(control[1])
    if origin_dead_spot and int(x / CELL) == 0 and int(y / CELL) == 0:
        return None
    return math.floor(x / CELL + 0.5), math.floor(y / CELL + 0.5)


def block_rect(s: ReplicatorState, centre: Optional[Tuple[int, int]]) -> Optional[Rect]:
    """The cells that may grow: the ``(2r+1)^2`` block (radius clamped to 1..64) cut by the world x/y box.

    A cell grows only when its corner ``(8 cx, 8 cy)`` lies in ``box_min <= corner < box_max``, which for
    whole-number corners is a rectangle of cells, so the block is a rectangle. ``None`` when empty.
    """
    if centre is None:
        return None
    radius = max(MIN_RADIUS, min(MAX_RADIUS, s.radius))
    ccx, ccy = centre
    x0 = max(ccx - radius, -((-s.box_min[0]) // 8))              # ceil(box_min / 8)
    x1 = min(ccx + radius, -((-s.box_max[0]) // 8) - 1)          # cx * 8 < box_max
    y0 = max(ccy - radius, -((-s.box_min[1]) // 8))
    y1 = min(ccy + radius, -((-s.box_max[1]) // 8) - 1)
    return (x0, x1, y0, y1) if x0 <= x1 and y0 <= y1 else None


# -- one cell ---------------------------------------------------------------------------------------

class _Params:
    """Everything a cell needs from a state, computed once per state."""

    def __init__(self, class_name: str, s: ReplicatorState, loaded: Optional[Callable[[str], bool]]) -> None:
        self.shapes = class_name == "DynamicShapeReplicator"
        grass = class_name in ("DynamicGrass", "DynamicGrassReplicator")
        self.s = s
        self.names = split_names(s.shape_files)
        self.have = (lambda n: True) if loaded is None else loaded
        limit = MAX_SHAPE_COUNT if self.shapes else MAX_GRASS_COUNT
        self.lo, self.hi = clamp_counts(s.min_objects, s.max_objects, limit)
        self.active = (self.shapes or grass) and s.init and not s.hide and s.allow_terrain
        if self.shapes:
            self.active = self.active and bool(self.names) and any(self.have(n) for n in self.names)
        elif not self.names:
            self.names = [""]
        self.rmin, self.rmax = _vec(s.rotate_min), _vec(s.rotate_max)
        self.smin, self.smax = _vec(s.scale_min, 1.0), _vec(s.scale_max, 1.0)
        self.offset = _num(s.offset_z)
        #: Most work one cell can cost: its seeding, the table fill of a long stream and one ground test per copy.
        self.max_cell_work = 1 + self.hi + FILL_WORK


def _ground_ok(s: ReplicatorState, ground: Ground, x: float, y: float) -> Optional[float]:
    hit = ground(x, y)
    if hit is None:
        return None
    z, nz = hit
    if not (math.isfinite(z) and math.isfinite(nz)):
        return None
    if z > RAY_TOP or z < RAY_BOTTOM:
        return None
    if not (s.box_min[2] <= z < s.box_max[2]):
        return None
    # The slope may tilt at most allowed_slope degrees: dropped when sin(90 - slope) > normal.z.
    if math.sin(math.radians(90 - s.allowed_slope)) > nz:
        return None
    return z


def _cell(p: _Params, cx: int, cy: int, ground: Ground) -> Tuple[list, int]:
    """The instances of one cell and the work it cost (one unit for the cell, one per ground test, :data:`FILL_WORK` more when its stream completed the table).

    The block and box are the caller's business. A cell with a count of 0 builds no generator."""
    if not p.active or p.hi == 0:
        return [], 1
    s = p.s
    wx, wy = float(cx) * CELL, float(cy) * CELL
    r = R250(cell_seed(s.seed, cx, cy))
    work = 1
    count = p.lo if p.lo == p.hi else p.lo + r.next() % (p.hi - p.lo + 1)
    out: list = []
    names = p.names
    if p.shapes:
        for _ in range(count):
            work += 1
            px = wx + (r.unit() - 0.5) * CELL
            py = wy + (r.unit() - 0.5) * CELL
            z = _ground_ok(s, ground, px, py)
            if z is None:
                continue
            idx = r.next() % len(names)
            tz = _ranged(p.rmin[2], p.rmax[2], r.unit())
            ty = _ranged(p.rmin[1], p.rmax[1], r.unit())
            tx = _ranged(p.rmin[0], p.rmax[0], r.unit())
            sz = _ranged(p.smin[2], p.smax[2], r.unit())
            sy = _ranged(p.smin[1], p.smax[1], r.unit())
            sx = _ranged(p.smin[0], p.smax[0], r.unit())
            if not p.have(names[idx]):
                continue                             # a name we cannot load still takes its draws
            out.append(ShapeInstance(px, py, z + p.offset, names[idx], idx, (tx, ty, tz), (sx, sy, sz)))
        return out, work + (FILL_WORK if r.filled else 0)
    if count <= 0:
        return out, work + (FILL_WORK if r.filled else 0)
    cols = max(1, min(16, int(math.sqrt(count))))
    rows = min(16, count // cols)
    for k in range(cols * rows):
        work += 1
        px = wx + ((k % cols) / cols - 0.5) * CELL
        py = wy + ((k // cols) / rows - 0.5) * CELL
        mat = r.next() % len(names)
        sx = _lerp(p.smin[0], p.smax[0], r.unit())
        sy = _lerp(p.smin[1], p.smax[1], r.unit())
        if not (math.isfinite(sx) and sx > 0):
            sx = 1.0
        if not (math.isfinite(sy) and sy > 0):
            sy = 1.0
        yaw = r.unit() * 2 * math.pi
        z = _ground_ok(s, ground, px, py)
        if z is None:
            continue
        r.unit()                                     # the tilt draw (the port keeps it at zero tilt)
        out.append(GrassInstance(px, py, z + p.offset + GRASS_LIFT, mat, sx, sy, yaw))
    return out, work + (FILL_WORK if r.filled else 0)


def place_cell(class_name: str, s: ReplicatorState, cx: int, cy: int, ground: Ground,
               loaded: Optional[Callable[[str], bool]] = None) -> Tuple[list, int]:
    """The placements of ONE cell ``(cx, cy)`` and the work it cost.

    The result depends only on the arguments (the state's placement fields, the cell, what ``ground``
    answers, what ``loaded`` answers), so a caller may cache it. It does not check that the cell is in the
    block or the box: use :func:`block_rect` for that. A cell whose count is 0 builds no generator.
    """
    return _cell(_Params(class_name, s, loaded), cx, cy, ground)


# -- whole placement (tests and tools; NOT for a frame path) --------------------------------------------

def place(class_name: str, s: ReplicatorState, control: Tuple[float, float, float], ground: Ground,
          loaded: Optional[Callable[[str], bool]] = None, *, origin_dead_spot: bool = True) -> list:
    """Every instance of one replicator around ``control`` in one call: shapes for ``DynamicShapeReplicator``,
    flat grass pieces for the other two, nothing otherwise. Cells are visited row by row.

    NOT FOR A FRAME PATH. One call may do :data:`MAX_ATTEMPTS` units of work (a unit is a cell visit, a cell
    seeding or a ground test), which is milliseconds to a second or more. A client draws through
    :class:`CoverSet` instead, which does a bounded amount per frame. Returns at most :data:`MAX_REPLICAS`.
    """
    p = _Params(class_name, s, loaded)
    out: list = []
    rect = block_rect(s, centre_cell(control, origin_dead_spot))
    if rect is None or not p.active:
        return out
    x0, x1, y0, y1 = rect
    work = 0
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            if work >= MAX_ATTEMPTS or len(out) >= MAX_REPLICAS:
                return out
            inst, w = _cell(p, cx, cy, ground)
            work += w
            out.extend(inst[:MAX_REPLICAS - len(out)])
    return out


def place_shapes(s: ReplicatorState, control: Tuple[float, float, float], ground: Ground,
                 loaded: Optional[Callable[[str], bool]] = None) -> List[ShapeInstance]:
    """:func:`place` for a ``DynamicShapeReplicator``. ``loaded(name)`` says whether the client has the
    shape: no cover while none is, and a copy of a missing shape still takes its draws but is not returned."""
    return place("DynamicShapeReplicator", s, control, ground, loaded)


def place_grass(s: ReplicatorState, control: Tuple[float, float, float], ground: Ground) -> List[GrassInstance]:
    """:func:`place` for the grass classes: flat cards on a regular sub-grid of each cell
    (``cols = min(16, floor(sqrt(n)))``, ``rows = min(16, n // cols)``)."""
    return place("DynamicGrass", s, control, ground)


# -- incremental placement -------------------------------------------------------------------------------

#: A step's budget is raised to this: the most one cell can cost (a seeding, a table fill and 100 grass pieces), so a
#: cell is never started that cannot finish inside the budget.
MIN_STEP_BUDGET = 1 + MAX_GRASS_COUNT + FILL_WORK
#: A unit is about 4 to 6 us on the development machine (a ground test; a long stream's table fill is charged as
#: :data:`FILL_WORK`). A full-budget step, 16 grass replicators with the control object walking 5 m/s at 60 steps/s
#: (garbage collector off): radius 5 with 9-12 pieces per cell 1.3 ms median, 1.6 ms max; radius 4 with 40-60
#: pieces per cell 0.8 ms median, 1.1 ms max (collector on: up to about 3 ms).
DEFAULT_STEP_BUDGET = 250


def _minus(lo: int, hi: int, olo: int, ohi: int) -> List[Tuple[int, int]]:
    """``[lo, hi]`` without ``[olo, ohi]``, as up to two intervals."""
    if lo > hi:
        return []
    if ohi < lo or olo > hi:
        return [(lo, hi)]
    out = []
    if olo > lo:
        out.append((lo, olo - 1))
    if ohi < hi:
        out.append((ohi + 1, hi))
    return out


def _ring_cells(rect: Rect, centre: Tuple[int, int], exclude: Optional[Rect]) -> Iterator[Tuple[int, int]]:
    """The cells of ``rect`` not in ``exclude``, ring by ring outward from ``centre`` (nearest first)."""
    x0, x1, y0, y1 = rect
    ccx, ccy = centre
    kmax = max(ccx - x0, x1 - ccx, ccy - y0, y1 - ccy, 0)
    ex = exclude
    for k in range(kmax + 1):
        rows = [ccy] if k == 0 else [ccy - k, ccy + k]
        for y in rows:
            if y < y0 or y > y1:
                continue
            lo, hi = max(ccx - k, x0), min(ccx + k, x1)
            spans = _minus(lo, hi, ex[0], ex[1]) if ex and ex[2] <= y <= ex[3] else [(lo, hi)]
            for a, b in spans:
                for x in range(a, b + 1):
                    yield x, y
        if k == 0:
            continue
        for x in (ccx - k, ccx + k):
            if x < x0 or x > x1:
                continue
            lo, hi = max(ccy - k + 1, y0), min(ccy + k - 1, y1)
            spans = _minus(lo, hi, ex[2], ex[3]) if ex and ex[0] <= x <= ex[1] else [(lo, hi)]
            for a, b in spans:
                for y in range(a, b + 1):
                    yield x, y


def _rect_diff_cells(a: Rect, b: Optional[Rect]) -> Iterator[Tuple[int, int]]:
    """The cells of ``a`` not in ``b``, row by row."""
    for y in range(a[2], a[3] + 1):
        spans = _minus(a[0], a[1], b[0], b[1]) if b and b[2] <= y <= b[3] else [(a[0], a[1])]
        for lo, hi in spans:
            for x in range(lo, hi + 1):
                yield x, y


def _placement_key(s: ReplicatorState) -> tuple:
    """Every field that changes where copies stand (the GameObject part and the rest do not)."""
    return (s.init, s.seed, s.shape_files, s.radius, s.min_objects, s.max_objects, s.box_min, s.box_max,
            s.scale_min, s.scale_max, s.rotate_min, s.rotate_max, s.offset_z, s.allow_terrain, s.allowed_slope,
            s.hide)


#: Cell changes one placer remembers for a consumer that reads :meth:`ReplicatorPlacer.changed`; past this the oldest
#: half is forgotten and a consumer that far behind is told to rebuild (so a consumer that never reads costs a
#: bounded amount of memory).
CHANGE_LOG_MAX = 4096


class _Clock:
    """The revision counter a cover set shares with its placers."""

    __slots__ = ("n",)

    def __init__(self) -> None:
        self.n = 0


class CellChanges(NamedTuple):
    """What changed in one placer since a revision. ``revision`` is the value to pass next time.

    ``full`` False: ``added`` maps each cell added or replaced to its instances (a tuple, empty for a cell
    without copies) and ``dropped`` lists the cells that left; apply both. ``full`` True (the placer restarted, or
    the consumer fell more than :data:`CHANGE_LOG_MAX` events behind): forget every cell held for this placer, then
    take ``added`` (every cell now held, a snapshot dict made for this call: O(cells), only on a rebuild) and ignore ``dropped`` (empty)."""

    revision: int
    full: bool
    added: Mapping[Tuple[int, int], Tuple]
    dropped: Tuple[Tuple[int, int], ...]


#: The value of every cell without copies: one shared immutable object, so 266,000 empty cells are not 266,000
#: garbage-collector-tracked lists (collector pauses of 10 ms and more landed inside steps).
_NO_CELL: Tuple = ()


class ReplicatorPlacer:
    """The cells currently placed for ONE replicator ghost, kept up to date a little at a time.

    ``step(control, ground, budget, room)`` drops the cells that left the block, then adds the cells that
    entered it, nearest to the control cell first (ring by ring), doing at most ``budget`` units of work:
    a cell visited, a cell seeded and a ground test are one unit each (a cell whose stream is long enough to complete
    its table costs :data:`FILL_WORK` more). Memory is the cells of one block
    (at most 129 x 129) and at most ``room`` instances. A state whose placement fields changed restarts it
    (:meth:`set_state`). ``origin_dead_spot=False`` is as for :class:`CoverSet`: not the reference client's behaviour.
    """

    def __init__(self, class_name: str, state: ReplicatorState,
                 loaded: Optional[Callable[[str], bool]] = None, *, origin_dead_spot: bool = True,
                 _clock: Optional[_Clock] = None) -> None:
        self.class_name = class_name
        self.origin_dead_spot = origin_dead_spot
        self._clock = _clock if _clock is not None else _Clock()
        self._log_revs: List[int] = []     # the change log: revision and cell of each event, oldest first
        self._log_cells: List[Tuple[int, int]] = []
        self._floor = 0                    # a consumer at a revision below this must rebuild
        self._state = state.copy()
        self._loaded = loaded
        self._params = _Params(class_name, self._state, self._have)
        self._sig = self._loaded_answers()
        self.cells: Dict[Tuple[int, int], Tuple] = {}
        self.count = 0                     # instances over all cells
        self.capped = False                # an add waits for room (the shared instance total)
        self._restart()

    def _have(self, name: str) -> bool:
        """The ``loaded`` callback as the placer holds it now (everything is loaded without one)."""
        return True if self._loaded is None else self._loaded(name)

    def _loaded_answers(self) -> Tuple[bool, ...]:
        """What ``loaded`` says of each shape file: the only thing besides the state that cover depends on.
        Empty for the grass classes (they do not ask)."""
        if not self._params.shapes:
            return ()
        return tuple(bool(self._have(n)) for n in self._params.names)

    @property
    def revision(self) -> int:
        """The revision of the latest change (shared with the other placers of one :class:`CoverSet`)."""
        return self._clock.n

    def _note(self, cell: Tuple[int, int]) -> None:
        clock = self._clock
        clock.n += 1
        self._log_revs.append(clock.n)
        self._log_cells.append(cell)
        if len(self._log_revs) > CHANGE_LOG_MAX:
            half = CHANGE_LOG_MAX // 2
            self._floor = self._log_revs[half - 1]
            del self._log_revs[:half]
            del self._log_cells[:half]

    def changed(self, since: int) -> CellChanges:
        """The cells added, replaced or dropped after revision ``since`` (``0`` for the first look). Cost is
        proportional to the changes, not to the cells held."""
        if since < self._floor:
            return CellChanges(self._clock.n, True, dict(self.cells), ())
        start = bisect_right(self._log_revs, since)
        added: Dict[Tuple[int, int], Tuple] = {}
        dropped: Dict[Tuple[int, int], None] = {}
        for cell in self._log_cells[start:]:
            inst = self.cells.get(cell)
            if inst is None:
                added.pop(cell, None)
                dropped[cell] = None
            else:
                dropped.pop(cell, None)
                added[cell] = inst
        return CellChanges(self._clock.n, False, added, tuple(dropped))

    def _restart(self) -> None:
        self._clock.n += 1                 # everything changed: every consumer rebuilds
        self._floor = self._clock.n
        del self._log_revs[:], self._log_cells[:]
        self.cells.clear()
        self.count = 0
        self.capped = False
        self._target: object = False       # nothing aimed at yet (None is a real target: the dead cell)
        self._rect: Optional[Rect] = None
        self._centre: Optional[Tuple[int, int]] = None
        self._drops: Iterator[Tuple[int, int]] = iter(())
        self._adds: Iterator[Tuple[int, int]] = iter(())
        self._drops_done = True
        self._adds_done = True
        self._peek: Optional[Tuple[int, int]] = None
        self._held: Optional[Tuple[Tuple[int, int], Tuple]] = None

    def invalidate(self) -> None:
        """Forget every cell (the ground changed): the next steps rebuild the block."""
        self._restart()

    def set_state(self, state: ReplicatorState, loaded: Optional[Callable[[str], bool]] = None) -> bool:
        """Take a new state; restarts and returns True when a placement field changed.

        ``loaded=None`` keeps the current callback; a different callback is not a state change by itself (a
        change in what it answers restarts the placer in :meth:`step`)."""
        changed = _placement_key(state) != _placement_key(self._state)
        self._state = state.copy()
        if loaded is not None:
            self._loaded = loaded
        if changed:
            self._params = _Params(self.class_name, self._state, self._have)
            self._sig = self._loaded_answers()
            self._restart()
        return changed

    @property
    def finished(self) -> bool:
        return self._target is not False and self._drops_done and self._adds_done and self._held is None

    def instances(self) -> Iterator:
        for inst in self.cells.values():
            yield from inst

    def _retarget(self, centre: Optional[Tuple[int, int]]) -> None:
        old, new = self._rect, block_rect(self._state, centre)
        self._target = centre
        if self._drops_done:
            self._drops = _rect_diff_cells(old, new) if old is not None else iter(())
        else:
            self._drops = iter(list(self.cells))           # a drop pass was cut short: look at every placed cell
        self._drops_done = False
        fast = self._adds_done and old is not None and self._held is None
        self._held = None
        self._peek = None
        if new is None or centre is None:
            self._adds = iter(())
        else:
            self._adds = _ring_cells(new, centre, old if fast else None)
        self._adds_done = False
        self._rect = new

    def step(self, control: Tuple[float, float, float], ground: Ground, budget: int, room: int) -> int:
        """Do at most ``budget`` units of work (raised to :data:`MIN_STEP_BUDGET`); ``room`` is how many more
        instances may be added. Returns the work done. See :attr:`finished` and :attr:`capped`."""
        left = max(budget, MIN_STEP_BUDGET)
        start = left
        sig = self._loaded_answers()
        if sig != self._sig:                              # a shape finished downloading (or went away)
            self._params = _Params(self.class_name, self._state, self._have)
            self._sig = sig
            self._restart()
        centre = centre_cell(control, self.origin_dead_spot)
        if self._target is False or centre != self._target:
            self._retarget(centre)
        rect = self._rect
        while not self._drops_done and left > 0:
            cell = next(self._drops, None)
            if cell is None:
                self._drops_done = True
                break
            left -= 1
            inst = self.cells.get(cell)
            if inst is not None and (rect is None or not (rect[0] <= cell[0] <= rect[1] and rect[2] <= cell[1] <= rect[3])):
                del self.cells[cell]
                self._note(cell)
                self.count -= len(inst)
                self.capped = False
                room += len(inst)
        if not self._drops_done:
            return start - left
        p = self._params
        while not self._adds_done:
            if self._held is not None:
                cell, inst = self._held
            else:
                cell = self._peek if self._peek is not None else next(self._adds, None)
                if cell is None:
                    self._adds_done = True
                    break
                if cell in self.cells:
                    self._peek = None
                    left -= 1
                    if left <= 0:
                        break
                    continue
                if left < p.max_cell_work:
                    self._peek = cell
                    break
                self._peek = cell                         # stays pending until done: a raising ground loses no cell
                made, w = _cell(p, cell[0], cell[1], ground)
                self._peek = None
                inst = tuple(made) if made else _NO_CELL
                left -= w
            if len(inst) > room:                          # no room: wait, keep the work done
                self._held = (cell, inst)
                self.capped = True
                break
            self._held = None
            self.capped = False
            self.cells[cell] = inst                       # an empty cell is still done (all share one ``()``)
            self._note(cell)
            self.count += len(inst)
            room -= len(inst)
            if left <= 0:
                break
        return start - left


@dataclass
class StepReport:
    work: int           # units spent by this step
    finished: bool      # every placer has caught up with the control object
    total: int          # instances held over all placers
    capped: bool        # some placer waits for room under the shared total


class CoverSet:
    """The placers of one scene's replicators, sharing ONE work budget per step and ONE instance total.

    The total is upstream's ``kMaxReplicas`` (:data:`MAX_REPLICAS`, 20000;
    third-party/graal-client-repro/common/cpp/graal3dengine/render/replicate.hpp:44), counted over every
    replicator as upstream's ``added`` in ``scatterReplicators`` is. Unlike upstream, a cell that does not
    fit whole waits for room instead of being cut. Typical frame loop::

        cover.update(key, class_name, state)        # when a replicator ghost is created or changes
        cover.remove(key)                           # when it is deleted
        report = cover.step(control_position, ground, DEFAULT_STEP_BUDGET)
        for key, instances in cover.instances(): ...   # draw

    Call :meth:`invalidate` when the ground changed (terrain chunks arrived).

    ``origin_dead_spot=False`` grows cover while the control object is in the origin cell as well (see
    :func:`centre_cell`). That is NOT what the reference client does; it is for a renderer whose world has its
    spawn point at the origin. Every cell's content is unchanged: cell (0, 0) itself holds what :func:`place_cell`
    gives it (the reference has no rule that empties it when the block centres elsewhere), and a control object
    around the origin shifts the block like anywhere else, so crossing the origin does not drop it.
    """

    def __init__(self, max_instances: int = MAX_REPLICAS, origin_dead_spot: bool = True) -> None:
        self.origin_dead_spot = origin_dead_spot
        self.max_instances = max(0, int(max_instances))
        self._placers: Dict[Hashable, ReplicatorPlacer] = {}
        self._turn = 0
        self._clock = _Clock()

    def __len__(self) -> int:
        return len(self._placers)

    @property
    def total(self) -> int:
        return sum(p.count for p in self._placers.values())

    def update(self, key: Hashable, class_name: str, state: ReplicatorState,
               loaded: Optional[Callable[[str], bool]] = None) -> None:
        """Add a replicator, or give it its new state (a changed placement field restarts its cells)."""
        p = self._placers.get(key)
        if p is None or p.class_name != class_name:
            self._clock.n += 1                       # a consumer of this key sees a restart
            self._placers[key] = ReplicatorPlacer(class_name, state, loaded, origin_dead_spot=self.origin_dead_spot,
                                                  _clock=self._clock)
        else:
            p.set_state(state, loaded)

    def remove(self, key: Hashable) -> None:
        if self._placers.pop(key, None) is not None:
            self._clock.n += 1

    @property
    def revision(self) -> int:
        """Counts every cell added, dropped or restarted, and every placer added or removed, over all placers."""
        return self._clock.n

    def cells(self, key: Hashable) -> Mapping[Tuple[int, int], Tuple]:
        """The cells of one replicator, ``(cx, cy)`` -> tuple of instances (empty for a cell without copies).
        READ ONLY and live (no copy): it changes as :meth:`step` runs. ``KeyError`` for an unknown key."""
        return MappingProxyType(self._placers[key].cells)

    def changed(self, key: Hashable, since_revision: int = 0) -> CellChanges:
        """What changed in one replicator's cells after ``since_revision`` (0 for the first look), as
        :class:`CellChanges`; pass its ``revision`` next time. Compare :attr:`revision` first to skip the call
        when nothing changed anywhere. ``KeyError`` for an unknown key."""
        return self._placers[key].changed(since_revision)

    def invalidate(self) -> None:
        for p in self._placers.values():
            p.invalidate()

    def instances(self) -> Iterator[Tuple[Hashable, str, Iterator]]:
        for key, p in self._placers.items():
            yield key, p.class_name, p.instances()

    def step(self, control: Tuple[float, float, float], ground: Ground,
             budget: int = DEFAULT_STEP_BUDGET) -> StepReport:
        """Spend at most ``budget`` units (raised to :data:`MIN_STEP_BUDGET`) over all placers, the one that
        goes first rotating each call so none starves."""
        keys = list(self._placers)
        left = max(budget, MIN_STEP_BUDGET)
        spent = 0
        total = self.total
        for n in range(len(keys)):
            if left < MIN_STEP_BUDGET and spent > 0:
                break
            p = self._placers[keys[(self._turn + n) % len(keys)]]
            before = p.count
            w = p.step(control, ground, left, max(0, self.max_instances - total))
            total += p.count - before
            left -= w
            spent += w
        if keys:
            self._turn = (self._turn + 1) % len(keys)
        placers = self._placers.values()
        return StepReport(spent, all(p.finished for p in placers), self.total, any(p.capped for p in placers))
