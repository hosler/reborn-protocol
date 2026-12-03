"""The three replicator ghost classes (DynamicShapeReplicator, DynamicGrassReplicator, DynamicGrass).

Wire layout: third-party/Graal_analysis/torque/replicators-512.md (21 fields, read from the 5.12
client binary), cross-checked against ``readReplicatorUpdate`` in
third-party/graal-client-repro/common/cpp/graal3dengine/src/world.cpp:204-250. The fixed vector is
the update that engine's own test builds (render_test.cpp ``testReplicators``), re-run through the
upstream code; the placement vectors are the output of upstream ``replicate.cpp`` (R250,
``replicatorCellCount``, ``scatterReplicators``) on the same inputs. See
tests/fixtures/link3d_replicate_vectors.json (``_provenance``). No real client has seen bytes from
our writer: round trips prove our reader and writer agree, the vector proves the reader agrees with
the third-party reader.
"""
import dataclasses
import json
import math
import pathlib

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from link3d_server_support import Loopback, small_scene

from reborn_protocol.link3d import BitReader, BitWriter, DecodeError
from reborn_protocol.link3d.ghosts import GhostTable
from reborn_protocol.link3d.limits import MAX_WRITE_BITS
from reborn_protocol.link3d.objects import (DECODERS, REPLICATOR_CLASSES, REPLICATOR_PART, GameObjectState,
                                            ReplicatorState, full_game_object_mask, read_replicator_update,
                                            write_replicator_update)
from reborn_protocol.link3d import replicate as rep
from reborn_protocol.link3d.scene import (MAX_REPLICATORS, ReplicatorSpec, Scene, replicator_state,
                                          validate_replicator, validate_scene)
from reborn_protocol.link3d.server_handshake import OBJECT_CLASSES

VEC = json.loads((pathlib.Path(__file__).parent / "fixtures" / "link3d_replicate_vectors.json").read_text())


def f32s(lo=-1000.0, hi=1000.0):
    return st.floats(lo, hi, width=32, allow_nan=False, allow_infinity=False)


def vec3(lo=-1000.0, hi=1000.0):
    return st.tuples(f32s(lo, hi), f32s(lo, hi), f32s(lo, hi))


def ivec3(n=32767):
    return st.tuples(*[st.integers(-n, n)] * 3)


@st.composite
def replicator_states(draw):
    x, y, z = (draw(f32s(-0.5, 0.5)) for _ in range(3))
    ww = 1.0 - x * x - y * y - z * z
    w = math.sqrt(ww)
    return ReplicatorState(
        object=GameObjectState(name=draw(st.text("abcXYZ_ 09", max_size=20))),
        init=True, position=draw(vec3()), rotation=(x, y, z, -w if draw(st.booleans()) else w),
        seed=draw(st.integers(-(1 << 31), (1 << 31) - 1)),
        shape_files=draw(st.text(st.characters(min_codepoint=0, max_codepoint=255), max_size=255)),
        radius=draw(st.integers(0, 255)), min_objects=draw(st.integers(0, 255)), max_objects=draw(st.integers(0, 255)),
        box_min=draw(ivec3()), box_max=draw(ivec3()), scale_min=draw(vec3()), scale_max=draw(vec3()),
        rotate_min=draw(vec3()), rotate_max=draw(vec3()), offset_z=draw(f32s()),
        allow_terrain=draw(st.booleans()), allow_interiors=draw(st.booleans()), allow_statics=draw(st.booleans()),
        allow_water=draw(st.booleans()), allow_water_surface=draw(st.booleans()),
        allowed_slope=draw(st.integers(-127, 127)), align_to_terrain=draw(st.booleans()),
        terrain_alignment=draw(vec3()), surface_exclusion=draw(st.booleans()),
        surface_type=draw(st.integers(-127, 127)), hide=draw(st.booleans()))


def roundtrip(s, mask=None):
    w = BitWriter()
    write_replicator_update(w, s, full_game_object_mask(s.object) | REPLICATOR_PART if mask is None else mask)
    got = ReplicatorState()
    read_replicator_update(BitReader(w.to_bytes(), w.pos), got)
    return got, w


# -- wire: fixed vector -------------------------------------------------------------------

def _cpp_vector_stream():
    """A GameObject update with no section (13 clear flags), then the bits of the engine test's update."""
    raw = bytes.fromhex(VEC["wire"]["cpp_test_update_hex"])
    nbits = VEC["wire"]["cpp_test_update_bits"]
    w = BitWriter()
    for _ in range(13):
        w.flag(False)
    w.bits(int.from_bytes(raw, "little"), nbits)
    return w, nbits


def test_the_engine_test_update_decodes_to_the_values_its_test_asserts():
    w, _ = _cpp_vector_stream()
    s = ReplicatorState()
    read_replicator_update(BitReader(w.to_bytes(), w.pos), s)
    assert s.init and s.position == (10.0, 20.0, 30.0) and s.rotation == (0.0, 0.0, 0.0, 1.0)
    assert s.seed == -2 and s.shape_files == "rock.3ds,bush.dts"           # int32 0xFFFFFFFE
    assert (s.radius, s.min_objects, s.max_objects) == (3, 1, 4)
    assert s.box_min == (-100, -200, 0) and s.box_max == (100, 200, 50)
    assert s.scale_min == (0.0, 1.0, 2.0) and s.scale_max == (3.0, 4.0, 5.0)
    assert s.rotate_min == (6.0, 7.0, 8.0) and s.rotate_max == (9.0, 10.0, 11.0)
    assert s.offset_z == -0.5
    assert (s.allow_terrain, s.allow_interiors, s.allow_statics, s.allow_water, s.allow_water_surface) == \
        (True, False, False, True, False)
    assert s.allowed_slope == 30 and s.align_to_terrain and s.terrain_alignment == (0.0, 0.0, 1.0)
    assert not s.surface_exclusion and s.surface_type == -2 and s.hide
    # and the reader consumed exactly the bits (990 plus the 13 GameObject flags)
    r = BitReader(w.to_bytes(), w.pos)
    read_replicator_update(r, ReplicatorState())
    assert r.left() == 0


def test_the_engine_test_update_is_reproduced_bit_for_bit_by_our_writer():
    w, nbits = _cpp_vector_stream()
    s = ReplicatorState()
    read_replicator_update(BitReader(w.to_bytes(), w.pos), s)
    out = BitWriter()
    write_replicator_update(out, s, REPLICATOR_PART)
    assert out.pos == w.pos == nbits + 13 and out.to_bytes() == w.to_bytes()


def test_an_update_without_the_replicator_part_ends_after_the_game_object_part():
    w = BitWriter()
    for _ in range(13):
        w.flag(False)
    w.flag(False)
    s = ReplicatorState()
    s.seed = 7
    read_replicator_update(BitReader(w.to_bytes(), w.pos), s)
    assert not s.init and s.seed == 7


# -- wire: round trips -----------------------------------------------------------------------

@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(replicator_states())
def test_every_field_round_trips(s):
    got, w = roundtrip(s)
    assert got.object.name == s.object.name
    assert got == dataclasses.replace(s, object=got.object)
    assert w.pos <= MAX_WRITE_BITS


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(replicator_states(), replicator_states())
def test_an_update_without_the_part_leaves_the_replicator_fields_alone(a, b):
    got, _ = roundtrip(a)
    w = BitWriter()
    write_replicator_update(w, b, 0)             # only the (empty) GameObject part and a clear flag
    read_replicator_update(BitReader(w.to_bytes(), w.pos), got)
    assert got.seed == a.seed and got.shape_files == a.shape_files and got.box_min == a.box_min


def test_negative_zero_and_signed_extremes():
    s = replicator_state(ReplicatorSpec("k", box_min=(-32767, -1, 0), box_max=(32767, 0, 1), allowed_slope=-127,
                                        surface_type=127, seed=-(1 << 31)))
    got, _ = roundtrip(s)
    assert got.box_min == (-32767, -1, 0) and got.allowed_slope == -127 and got.surface_type == 127
    assert got.seed == -(1 << 31)


def test_radius_and_counts_are_plain_bytes_with_no_sign_flag():
    s = replicator_state(ReplicatorSpec("k", radius=4, min_objects=1, max_objects=2))
    got, _ = roundtrip(s)
    assert (got.radius, got.min_objects, got.max_objects) == (4, 1, 2)
    big = dataclasses.replace(s, radius=255, min_objects=200, max_objects=129)     # high bit set: not a sign
    got, _ = roundtrip(big)
    assert (got.radius, got.min_objects, got.max_objects) == (255, 200, 129)


# -- the writer refuses what the reader could not return ------------------------------------------

@pytest.mark.parametrize("change", [
    dict(radius=256), dict(radius=-1), dict(min_objects=256), dict(max_objects=-1),
    dict(box_min=(32768, 0, 0)), dict(box_max=(0, -32768, 0)), dict(box_min=(0.5, 0, 0)),
    dict(allowed_slope=128), dict(surface_type=-128), dict(seed=1 << 31), dict(seed=-(1 << 31) - 1),
    dict(offset_z=float("nan")), dict(offset_z=float("inf")), dict(scale_min=(2.0e6, 0.0, 0.0)),
    dict(position=(float("nan"), 0.0, 0.0)), dict(rotation=(0.0, 0.0, 0.0, 0.5)),
    dict(shape_files="x" * 256), dict(radius=True),
])
def test_the_writer_refuses_a_bad_state(change):
    s = replicator_state(ReplicatorSpec("k"))
    with pytest.raises(ValueError):
        write_replicator_update(BitWriter(), dataclasses.replace(s, **change), -1)


# -- truncation and garbage never escape the ghost layer ---------------------------------------------

@pytest.mark.parametrize("cls", REPLICATOR_CLASSES)
def test_every_truncation_of_a_replicator_payload_is_a_decode_error(cls):
    s = replicator_state(ReplicatorSpec("k", kind=cls, shape_files="rock.3ds,bush.3ds"))
    w = BitWriter()
    write_replicator_update(w, s, full_game_object_mask(s.object) | REPLICATOR_PART)
    data = w.to_bytes()
    for cut in range(0, w.pos):
        with pytest.raises(DecodeError):
            read_replicator_update(BitReader(data, cut), ReplicatorState())
    read_replicator_update(BitReader(data, w.pos), ReplicatorState())      # the whole thing reads


@pytest.mark.parametrize("cls", REPLICATOR_CLASSES)
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.binary(max_size=400))
def test_garbage_only_ever_raises_decode_error_through_the_ghost_table(cls, data):
    table = GhostTable()
    try:
        table.apply_payload(3, 1, cls, BitReader(data))
    except DecodeError:
        assert 3 not in table
    else:
        assert table[3].state is not None


@pytest.mark.parametrize("cls", REPLICATOR_CLASSES)
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.binary(min_size=1, max_size=400))
def test_garbage_then_placement_never_raises(cls, data):
    """Whatever the reader accepts, placement on it stays bounded and finite."""
    s = ReplicatorState()
    try:
        read_replicator_update(BitReader(b"\x00\x20" + data), s)
    except DecodeError:
        return
    out = rep.place(cls, s, (40.0, 40.0, 0.0), lambda x, y: (0.0, 1.0))
    assert len(out) <= rep.MAX_REPLICAS
    for i in out:
        assert all(math.isfinite(v) for v in (i.x, i.y, i.z))


def test_a_float_that_is_not_finite_is_decoded_and_placement_survives_it():
    s = replicator_state(ReplicatorSpec("k", shape_files="a.3ds", min_objects=2, max_objects=2))
    s = dataclasses.replace(s, scale_min=(float("nan"), float("inf"), -float("inf")), rotate_max=(float("nan"),) * 3,
                            offset_z=float("nan"))
    out = rep.place_shapes(s, (40.0, 40.0, 0.0), lambda x, y: (0.0, 1.0))
    assert out and all(math.isfinite(v) for i in out for v in (*i.scale, *i.rotate, i.z))


# -- dispatch -----------------------------------------------------------------------------------

def test_the_three_classes_have_decoders_and_the_class_table_names_them():
    assert set(REPLICATOR_CLASSES) == {"DynamicShapeReplicator", "DynamicGrassReplicator", "DynamicGrass"}
    for n in REPLICATOR_CLASSES:
        assert DECODERS[n][0] is ReplicatorState
        assert n in OBJECT_CLASSES.values()


@pytest.mark.parametrize("cls", REPLICATOR_CLASSES)
def test_the_ghost_table_creates_then_updates_without_losing_state(cls):
    s = replicator_state(ReplicatorSpec("k", kind=cls, name="Rep", shape_files="a.png", seed=9, radius=5))
    w = BitWriter()
    write_replicator_update(w, s, full_game_object_mask(s.object) | REPLICATOR_PART)
    table = GhostTable()
    c = table.apply_payload(7, 2, cls, BitReader(w.to_bytes(), w.pos))
    assert c.kind == "create" and table[7].state.seed == 9 and table[7].state.object.name == "Rep"
    # an update that carries only a GameObject name change keeps every replicator field
    s2 = dataclasses.replace(s, object=dataclasses.replace(s.object, name="Renamed"))
    w = BitWriter()
    write_replicator_update(w, s2, 1)            # section 1 only, no replicator part
    c = table.apply_payload(7, 2, cls, BitReader(w.to_bytes(), w.pos))
    assert c.kind == "update" and table[7].state.object.name == "Renamed" and table[7].state.radius == 5
    assert c.previous.state.object.name == "Rep"               # the old ghost is not mutated
    # an update with the part replaces the replicator fields
    s3 = dataclasses.replace(s2, seed=-4, radius=6)
    w = BitWriter()
    write_replicator_update(w, s3, REPLICATOR_PART)
    table.apply_payload(7, 2, cls, BitReader(w.to_bytes(), w.pos))
    assert table[7].state.seed == -4 and table[7].state.radius == 6 and table[7].updates == 3


# -- server role: ghost create, update, delete over the loopback ------------------------------------------

def _scene(*specs):
    sc = small_scene(terrain=False)
    sc.replicators = list(specs)
    return sc


def _client_reps(lb):
    return {i: g for i, g in lb.client.ghosts.items() if g.class_name in REPLICATOR_CLASSES}


def _ready(lb, n):
    return lambda: lb.client.login_step == 6 and lb.client.control_index >= 0 and len(_client_reps(lb)) == n


@pytest.mark.parametrize("loss,dup,reorder", [(0.0, 0.0, 0.0), (0.3, 0.05, 0.2)])
def test_loopback_create_update_delete_for_all_three_classes(loss, dup, reorder):
    specs = [ReplicatorSpec(("r", c), kind=c, name="R%d" % i, shape_files="rock.3ds" if i == 0 else "grass.png",
                            seed=i, radius=4 + i, min_objects=1, max_objects=3, box_min=(-64, -64, -10),
                            box_max=(64, 64, 10), rotate_max=(0.0, 0.0, 180.0), offset_z=0.5)
             for i, c in enumerate(REPLICATOR_CLASSES)]
    lb = Loopback(loss, dup, reorder, 3, scene=_scene(*specs))
    lb.run(150.0, until=_ready(lb, 3))
    got = {g.class_name: g for g in _client_reps(lb).values()}
    assert set(got) == set(REPLICATOR_CLASSES)
    for sp in specs:
        assert dataclasses.asdict(got[sp.kind].state) == dataclasses.asdict(replicator_state(sp))
    # an update: only the changed replicator is resent, its fields arrive
    sp2 = dataclasses.replace(specs[0], seed=77, radius=9, hide=True)
    assert lb.server.upsert_replicator(sp2) is True
    lb.run(60.0, until=lambda: {g.class_name: g for g in _client_reps(lb).values()}["DynamicShapeReplicator"].state.seed == 77)
    now = {g.class_name: g for g in _client_reps(lb).values()}
    assert dataclasses.asdict(now["DynamicShapeReplicator"].state) == dataclasses.asdict(replicator_state(sp2))
    assert now["DynamicShapeReplicator"].updates >= 2 and lb.server.replicator_count == 3
    # a rename alone is a GameObject-section update that leaves the replicator part alone
    lb.server.upsert_replicator(dataclasses.replace(sp2, name="Renamed"))
    lb.run(60.0, until=lambda: {g.class_name: g for g in _client_reps(lb).values()}["DynamicShapeReplicator"].state.object.name == "Renamed")
    st2 = {g.class_name: g for g in _client_reps(lb).values()}["DynamicShapeReplicator"].state
    assert st2.seed == 77 and st2.radius == 9
    lb.server.remove_replicator(("r", "DynamicGrass"))
    lb.run(60.0, until=lambda: len(_client_reps(lb)) == 2)
    assert len(_client_reps(lb)) == 2 and lb.server.replicator_count == 2
    assert lb.server.ghost_write_errors == 0 and lb.server.stats.internal_errors == 0
    assert lb.client.stats.internal_errors == 0 and lb.client.stats.malformed_body == 0


def test_a_kind_change_is_a_new_ghost():
    lb = Loopback(scene=_scene(ReplicatorSpec("k", kind="DynamicShapeReplicator")))
    lb.run(150.0, until=_ready(lb, 1))
    assert lb.server.upsert_replicator(ReplicatorSpec("k", kind="DynamicGrass", shape_files="g.png")) is True
    lb.run(60.0, until=lambda: any(g.class_name == "DynamicGrass" for g in _client_reps(lb).values()))
    assert {g.class_name for g in _client_reps(lb).values()} == {"DynamicGrass"} and lb.server.replicator_count == 1


def test_set_scene_syncs_the_replicator_list():
    lb = Loopback(scene=_scene(ReplicatorSpec("a"), ReplicatorSpec("b")))
    lb.run(1.0)
    assert lb.server.replicator_count == 2
    lb.server.set_scene(_scene(ReplicatorSpec("b", seed=5), ReplicatorSpec("c")))
    assert lb.server.replicator_count == 2 and not lb.server.replicator_created("a")


def test_a_replicator_whose_write_fails_is_dropped_and_not_counted():
    lb = Loopback(scene=_scene())
    lb.run(150.0, until=lambda: lb.client.login_step == 6 and lb.client.control_index >= 0)
    assert lb.server.upsert_replicator(ReplicatorSpec("x")) is True
    ghost = lb.server._replicators["x"]
    ghost.write = lambda w, m: (_ for _ in ()).throw(RuntimeError("writer bug"))
    lb.run(5.0, until=lambda: lb.server.ghost_write_errors)
    assert lb.server.ghost_write_errors == 1 and lb.server.replicator_count == 0
    assert lb.server.upsert_replicator(ReplicatorSpec("x")) is True and lb.server.replicator_count == 1


def test_a_full_ghost_table_refuses_a_replicator():
    from reborn_protocol.link3d.scene import SceneObject
    lb = Loopback(scene=_scene())
    lb.run(1.0)
    srv = lb.server
    n = 0
    while srv.upsert_object(SceneObject("o%d" % n, shape="crate.dts")):
        n += 1
        assert n < 5000
    assert srv.upsert_replicator(ReplicatorSpec("late")) is False and srv.replicator_count == 0


HOSTILE_SPECS = [
    dict(kind="Sun"), dict(kind=""), dict(radius=0), dict(radius=65), dict(radius=2.5), dict(radius=True),
    dict(min_objects=21), dict(max_objects=-1), dict(kind="DynamicGrass", max_objects=101),
    dict(box_min=(1, 2)), dict(box_max=(0.5, 0, 0)), dict(box_min=(40000, 0, 0)),
    dict(position=(1.0, 2.0)), dict(position=(float("nan"), 0.0, 0.0)), dict(position=(2.0e6, 0, 0)),
    dict(scale_max=(float("inf"), 1.0, 1.0)), dict(rotate_min=("a", 0, 0)), dict(offset_z=float("nan")),
    dict(shape_files="a/b.3ds"), dict(shape_files="..x"), dict(shape_files="x" * 256), dict(shape_files=5),
    dict(name="n" * 65), dict(seed=1 << 31), dict(seed=True), dict(allowed_slope=128), dict(surface_type=200),
    dict(hide=1), dict(allow_terrain="yes"), dict(key=["unhashable"]),
]


@pytest.mark.parametrize("change", HOSTILE_SPECS)
def test_a_bad_spec_is_refused_before_anything_changes(change):
    with pytest.raises(ValueError):
        validate_replicator(dataclasses.replace(ReplicatorSpec("k"), **change))
    lb = Loopback(scene=_scene())
    lb.run(1.0)
    with pytest.raises(ValueError):
        lb.server.upsert_replicator(dataclasses.replace(ReplicatorSpec("k"), **change))
    assert lb.server.replicator_count == 0


def test_scene_validation_caps_and_duplicates():
    validate_scene(_scene(ReplicatorSpec("a")))
    with pytest.raises(ValueError):
        validate_scene(_scene(*[ReplicatorSpec(i) for i in range(MAX_REPLICATORS + 1)]))
    with pytest.raises(ValueError):
        validate_scene(_scene(ReplicatorSpec("a"), ReplicatorSpec("a")))
    validate_scene(_scene(*[ReplicatorSpec(i) for i in range(MAX_REPLICATORS)]))


def test_the_biggest_create_fits_the_14_bit_payload_length():
    """A create with the longest shape list and every string at its cap stays under the ghost length field."""
    s = replicator_state(ReplicatorSpec("k", name="n" * 64, shape_files=",".join(["abcdefghij"] * 23)[:255]))
    s = dataclasses.replace(s, object=dataclasses.replace(s.object, chat="c" * 200, nickname="x" * 32, skin="s" * 128))
    w = BitWriter()
    write_replicator_update(w, s, full_game_object_mask(s.object) | REPLICATOR_PART)
    assert w.pos <= MAX_WRITE_BITS


# -- placement: vectors from the upstream C++ ----------------------------------------------------------

@pytest.mark.parametrize("entry", VEC["r250"], ids=lambda e: "seed%d" % e["seed"])
def test_r250_matches_the_upstream_stream(entry):
    r = rep.R250(entry["seed"])
    assert [r.next() for _ in range(len(entry["out"]))] == entry["out"]


def test_r250_survives_every_seed_edge():
    for seed in (0, 1, -1, 2147483647, -2147483648, -2147483647, 127773, -127773):
        r = rep.R250(seed)
        out = [r.next() for _ in range(30)]
        assert all(0 <= v < 1 << 31 for v in out)
    assert -(1 << 31) <= rep.cell_seed(2147483647, 255, 255) < 1 << 31


def test_cell_counts_match_the_upstream_function():
    for seed, cx, cy, lo, hi, _, limit, n in VEC["counts"]:
        assert rep.cell_count(seed, cx, cy, lo, hi, limit) == n


def test_count_rules_from_the_engine_test():
    assert rep.cell_count(77, 3, 3, 2, 2) == 2
    assert rep.cell_count(77, 3, 3, 5, 1) == 5                                  # a larger minimum raises the maximum
    assert rep.cell_count(9, 4, 7, 0, 20) == rep.cell_count(9, 260, 7, 0, 20)    # cells 256 apart share a seed
    assert rep.cell_count(77, 3, 3, 150, 150, rep.MAX_GRASS_COUNT) == 100
    assert rep.cell_count(77, 3, 3, 150, 150) == 20


def _flat(x, y):
    return (2.0, 1.0)


def _sloped(x, y):
    return (x / 8 + 128, 8 / math.sqrt(65))


def _state(d):
    return ReplicatorState(
        init=True, seed=d["seed"], shape_files=d["shape_files"], radius=d["radius"], min_objects=d["min_objects"],
        max_objects=d["max_objects"], box_min=tuple(d["box_min"]), box_max=tuple(d["box_max"]),
        scale_min=tuple(d["scale_min"]), scale_max=tuple(d["scale_max"]), rotate_min=tuple(d["rotate_min"]),
        rotate_max=tuple(d["rotate_max"]), offset_z=d["offset_z"], allow_terrain=bool(d["allow_terrain"]),
        allowed_slope=d["allowed_slope"], hide=bool(d["hide"]))


def _mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    return [[[1, 0, 0], [0, c, -s], [0, s, c]], [[c, 0, s], [0, 1, 0], [-s, 0, c]], [[c, -s, 0], [s, c, 0], [0, 0, 1]]][axis]


@pytest.mark.parametrize("entry", VEC["scatter"], ids=lambda e: e["label"])
def test_placement_matches_the_upstream_scatter(entry):
    got = rep.place(entry["class"], _state(entry["state"]), tuple(entry["control"]),
                    _sloped if entry["sloped"] else _flat, loaded=lambda n: n in ("rock.3ds", "bush.3ds"))
    assert len(got) == entry["count"] == entry["total"]
    head = entry["head"]
    tail = len(entry["inst"]) - head
    pairs = list(zip(got[:head], entry["inst"][:head])) + (list(zip(got[-tail:], entry["inst"][head:])) if tail else [])
    assert len(pairs) == len(entry["inst"])
    for a, b in pairs:
        if "m" in b:
            m = b["m"]
            assert a.shape == b["shape"]
            assert (a.x, a.y, a.z) == pytest.approx((m[3], m[7], m[11]), abs=1e-3)
            # the transform is R * S with R = Rz(-tz) Ry(-ty) Rx(-tx): the clients turn opposite to the right-hand rule
            t = [-math.radians(v) for v in a.rotate]
            r = _mul(_mul(_rot(2, t[2]), _rot(1, t[1])), _rot(0, t[0]))
            for i in range(3):
                for j in range(3):
                    assert r[i][j] * a.scale[j] == pytest.approx(m[i * 4 + j], abs=1e-3)
        else:
            assert (a.x, a.y, a.z) == pytest.approx((b["x"], b["y"], b["z"]), abs=1e-3)
            assert a.material == b["mat"]
            assert a.scale_x == pytest.approx(b["w"] / rep.GRASS_CARD, abs=1e-3)
            assert a.scale_y == pytest.approx(b["h"] / rep.GRASS_CARD, abs=1e-3)
            assert math.remainder(a.yaw - b["yaw"], 2 * math.pi) == pytest.approx(0.0, abs=1e-3)


def _base(**kw):
    d = dict(init=True, seed=42, shape_files="rock.3ds", radius=1, min_objects=2, max_objects=2,
             box_min=(-100, -100, -10), box_max=(100, 100, 10), scale_min=(1.0,) * 3, scale_max=(1.0,) * 3,
             offset_z=0.5, allow_terrain=True)
    d.update(kw)
    return ReplicatorState(**d)


def test_the_engine_test_cases():
    c = (3.0, 11.0, 0.0)
    assert len(rep.place_shapes(_base(), c, _flat)) == 18                       # 3 x 3 cells, 2 each
    assert rep.place_shapes(_base(), (-4.0, -4.0, 0.0), _flat) == []            # origin cell: nothing grows
    assert rep.place_shapes(_base(), (7.0, 7.0, 0.0), _flat) == []
    assert len(rep.place_shapes(_base(), (9.0, 4.0, 0.0), _flat)) == 18
    assert len(rep.place_shapes(_base(box_min=(0, -100, -10)), c, _flat)) == 12  # the cell at x -8 is outside
    assert len(rep.place_shapes(_base(radius=0, box_min=(0, -100, -10)), c, _flat)) == 12   # radius clamps to 1
    assert rep.place_shapes(_base(box_max=(100, 100, 1)), c, _flat) == []       # the ground at z 2 is above the box
    assert rep.place_shapes(_base(hide=True), c, _flat) == []
    assert rep.place_shapes(_base(allow_terrain=False), c, _flat) == []
    assert rep.place_shapes(_base(shape_files="missing.dts"), c, _flat, loaded=lambda n: n != "missing.dts") == []
    assert rep.place_shapes(_base(), c, lambda x, y: None) == []
    assert rep.place_shapes(ReplicatorState(), c, _flat) == []                   # no replicator part read yet
    for i in rep.place_shapes(_base(), c, _flat):
        assert i.z == pytest.approx(2.5) and -12 <= i.x < 12


def test_the_height_box_top_is_half_open_and_the_slope_rule_is_the_notes_formula():
    c = (3.0, 11.0, 0.0)
    assert rep.place_shapes(_base(box_max=(100, 100, 2)), c, _flat) == []        # z == boxmax.z is outside
    assert len(rep.place_shapes(_base(box_min=(-100, -100, 2)), c, _flat)) == 18  # z == boxmin.z is inside
    tilt = lambda x, y: (2.0, math.cos(math.radians(40)))
    assert rep.place_shapes(_base(allowed_slope=30), c, tilt) == []
    assert len(rep.place_shapes(_base(allowed_slope=41), c, tilt)) == 18
    assert rep.place_shapes(_base(allowed_slope=0), c, tilt) == []               # notes: a limit of 0 allows only flat
    assert len(rep.place_shapes(_base(allowed_slope=0), c, _flat)) == 18


def test_grass_sub_grid_and_count_clamp():
    g = _base(shape_files="grass.png", min_objects=5, max_objects=5)
    out = rep.place("DynamicGrass", g, (3.0, 11.0, 0.0), _flat)
    assert len(out) == 36                                                         # 5 draws 2 x 2 pieces in each of 9 cells
    assert len(rep.place("DynamicGrassReplicator", _base(shape_files="g.png", min_objects=250, max_objects=250),
                         (3.0, 11.0, 0.0), _flat)) == 900                         # clamped to 100: 10 x 10
    assert rep.place("DynamicGrass", _base(min_objects=0, max_objects=0), (3.0, 11.0, 0.0), _flat) == []
    assert rep.place("Sun", _base(), (3.0, 11.0, 0.0), _flat) == []


def test_placement_work_is_capped_for_hostile_states():
    big = _base(radius=255, min_objects=255, max_objects=255, box_min=(-32767,) * 3, box_max=(32767,) * 3, allowed_slope=127)
    out = rep.place_shapes(big, (10000.0, -10000.0, 0.0), _flat)
    assert len(out) == rep.MAX_REPLICAS
    grass = rep.place_grass(dataclasses.replace(big, shape_files="a.png"), (10000.0, -10000.0, 0.0), _flat)
    assert len(grass) == rep.MAX_REPLICAS
    calls = []
    assert rep.place_shapes(big, (10000.0, -10000.0, 0.0), lambda x, y: calls.append(1)) == []      # ground never answers
    assert len(calls) <= rep.MAX_ATTEMPTS
    for ctl in ((float("nan"), 0.0, 0.0), (float("inf"), 5.0, 0.0), (1e300, -1e300, 0.0)):
        assert isinstance(rep.place_shapes(big, ctl, lambda x, y: None), list)


def test_split_names_trims_and_drops_empty_parts():
    assert rep.split_names(" a.3ds ,, b.3ds\t,") == ["a.3ds", "b.3ds"]
    assert rep.split_names("") == []
