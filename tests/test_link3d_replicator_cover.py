"""Incremental replicator cover: the per-cell primitive, the placer, the shared budget and total.

Oracle for the values is the third-party engine's ``replicate.cpp``
(third-party/graal-client-repro/common/cpp/graal3dengine/render/replicate.cpp:50-263); its vectors are
tests/fixtures/link3d_replicate_vectors.json, used here through :func:`place` and :func:`place_cell`.
The shared total is upstream's ``kMaxReplicas`` (render/replicate.hpp:44). Work is asserted on the work
counter, never on wall time.
"""
import dataclasses
import json
import math
import pathlib
import random

import pytest
from link3d_support import connected_link, object_id, server_data_packet
from hypothesis import HealthCheck, given, settings, strategies as st

from reborn_protocol.link3d import BitReader, BitWriter
from reborn_protocol.link3d import replicate as rep
from reborn_protocol.link3d.ghosts import GhostTable, read_ghost_section
from reborn_protocol.link3d.objects import (GameObjectState, ReplicatorState, full_game_object_mask,
                                            write_game_object_update)

VEC = json.loads((pathlib.Path(__file__).parent / "fixtures" / "link3d_replicate_vectors.json").read_text())
LOADED = lambda n: n in ("rock.3ds", "bush.3ds")    # noqa: E731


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


def _key(i):
    return tuple(round(v, 6) if isinstance(v, float) else v for v in dataclasses.astuple(i))


ENTRIES = [e for e in VEC["scatter"] if e["label"] != "radius70"]
IDS = [e["label"] for e in ENTRIES]


def _ground(e):
    return _sloped if e["sloped"] else _flat


# -- R250 -----------------------------------------------------------------------------------

def _eager_r250(seed):
    """The port's seeding step by step (the code the table form replaced): the reference for every draw."""
    s = rep._i32(seed)
    s = rep._i32(1 if s == 0 else (-s if s < 0 else s))
    buf, hi = rep.R250._seed_stepwise(s)
    for i in range(250):
        if hi[i]:
            buf[i] |= 0x80000000
    for j in range(32):
        k = 7 * j + 3
        buf[k] = (buf[k] & (0xFFFFFFFF >> j)) | (0x80000000 >> j)
    i = 0
    while True:
        k = i - 147 if i >= 147 else i + 103
        buf[i] ^= buf[k]
        yield buf[i] >> 1
        i = (i + 1) % 250


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(-(1 << 31), (1 << 31) - 1))
def test_the_lazy_generator_gives_the_eager_streams_draw_for_draw(seed):
    r, ref = rep.R250(seed), _eager_r250(seed)
    for _ in range(600):                                  # crosses the lazy fill (40 draws) and the register wrap
        assert r.next() == next(ref)


def test_the_table_fill_matches_the_eager_streams_over_ten_thousand_seeds():
    """Seeds from the whole int32 range and the edges, streams from 1 to 300 draws (across the fill at draw 40
    and the register wrap), drawn through ``next`` and through the inlined ``unit`` alike."""
    rng = random.Random(250)
    seeds = [0, 1, -1, 2147483647, -2147483648, 2147483646, 16807] + [rng.randint(-(1 << 31), (1 << 31) - 1) for _ in range(9993)]
    for n, seed in enumerate(seeds):
        r, ref = rep.R250(seed), _eager_r250(seed)
        for k in range(rng.choice((39, 40, 41, 60, 120, 250, 251, 300)) if n % 3 == 0 else rng.randint(1, 100)):
            want = next(ref)
            if (n + k) % 2:
                assert r.next() == want, (seed, k)
            else:
                assert r.unit() == rep._f32(want / 2147483648.0), (seed, k)


def test_a_cell_whose_stream_fills_the_table_is_charged_for_it():
    s = dataclasses.replace(_LATE, min_objects=30, max_objects=30)
    cheap = dataclasses.replace(_LATE, min_objects=2, max_objects=2)
    _, big = rep.place_cell("DynamicGrass", s, 4, 4, _flat)
    _, small = rep.place_cell("DynamicGrass", cheap, 4, 4, _flat)
    assert big >= rep.FILL_WORK + 30 and small < rep.FILL_WORK
    assert rep.MIN_STEP_BUDGET >= 1 + rep.MAX_GRASS_COUNT + rep.FILL_WORK


# -- the per-cell primitive ----------------------------------------------------------------------

@pytest.mark.parametrize("e", ENTRIES, ids=IDS)
def test_cells_concatenate_to_the_whole_placement_and_the_upstream_count(e):
    s, g = _state(e["state"]), _ground(e)
    ctl = tuple(e["control"])
    whole = rep.place(e["class"], s, ctl, g, LOADED)
    rect = rep.block_rect(s, rep.centre_cell(ctl))
    got, work = [], 0
    if rect is not None:
        for cy in range(rect[2], rect[3] + 1):
            for cx in range(rect[0], rect[1] + 1):
                inst, w = rep.place_cell(e["class"], s, cx, cy, g, LOADED)
                got += inst
                work += w
                assert w >= 1
    assert len(got) == e["count"] and [_key(i) for i in got] == [_key(i) for i in whole]


def test_a_cell_depends_only_on_its_inputs():
    s = _state(ENTRIES[0]["state"])
    a = rep.place_cell("DynamicShapeReplicator", s, 3, 4, _flat)
    rep.place_cell("DynamicShapeReplicator", s, 9, 9, _flat)
    assert [_key(i) for i in rep.place_cell("DynamicShapeReplicator", s, 3, 4, _flat)[0]] == [_key(i) for i in a[0]]


def test_a_cell_with_a_zero_count_builds_no_generator(monkeypatch):
    built = []
    real = rep.R250.__init__

    def spy(self, seed):
        built.append(seed)
        real(self, seed)
    monkeypatch.setattr(rep.R250, "__init__", spy)
    s = _state(ENTRIES[0]["state"])
    s = dataclasses.replace(s, min_objects=0, max_objects=0)
    inst, work = rep.place_cell("DynamicShapeReplicator", s, 3, 4, _flat)
    assert inst == [] and work == 1 and built == []
    inst, work = rep.place_cell("DynamicShapeReplicator", dataclasses.replace(s, max_objects=3), 3, 4, _flat)
    assert built and work >= 1


def test_the_block_is_a_rectangle_cut_by_the_box():
    s = ReplicatorState(init=True, radius=3, box_min=(-1000, -17, 0), box_max=(1000, 24, 0))
    # centre (20, 30): block x 17..23, y 27..33; box y cells: ceil(-17/8) = -2 .. (24/8 - 1) = 2 -> nothing
    assert rep.block_rect(s, (20, 30)) is None
    assert rep.block_rect(s, (0, 1)) == (-3, 3, -2, 2)
    assert rep.block_rect(s, None) is None
    wide = ReplicatorState(init=True, radius=255, box_min=(-32767,) * 3, box_max=(32767,) * 3)
    assert rep.block_rect(wide, (0, 1)) == (-64, 64, -63, 65)
    # a corner exactly on the box edge: cell corner 8 cx < box_max
    edge = ReplicatorState(init=True, radius=2, box_min=(0, 0, 0), box_max=(16, 16, 0))
    assert rep.block_rect(edge, (1, 1)) == (0, 1, 0, 1)


# -- the placer ---------------------------------------------------------------------------------

def _run(placer, ctl, ground, budget, limit=100000, room=rep.MAX_REPLICAS):
    steps = 0
    while steps < limit:                                  # at least one step: the control object may have moved
        w = placer.step(ctl, ground, budget, room - placer.count)
        assert w <= max(budget, rep.MIN_STEP_BUDGET)
        steps += 1
        if placer.finished or placer.capped:
            break
    return steps


@pytest.mark.parametrize("budget", [1, 150, 400, 5000])
@pytest.mark.parametrize("e", ENTRIES, ids=IDS)
def test_stepping_to_completion_gives_the_full_placement_whatever_the_budget(e, budget):
    s, g = _state(e["state"]), _ground(e)
    ctl = tuple(e["control"])
    placer = rep.ReplicatorPlacer(e["class"], s, LOADED)
    _run(placer, ctl, g, budget)
    assert placer.finished
    assert sorted(_key(i) for i in placer.instances()) == sorted(_key(i) for i in rep.place(e["class"], s, ctl, g, LOADED))


def test_a_cell_nearer_the_control_cell_is_placed_first():
    s = _state(ENTRIES[0]["state"])
    s = dataclasses.replace(s, radius=6, box_min=(-1000, -1000, -10), box_max=(1000, 1000, 10))
    placer = rep.ReplicatorPlacer("DynamicShapeReplicator", s)
    placer.step((100.0, 100.0, 0.0), _flat, 130, 100000)
    assert placer.cells
    centre = (math.floor(100 / 8 + 0.5),) * 2
    ring = max(max(abs(cx - centre[0]), abs(cy - centre[1])) for cx, cy in placer.cells)
    assert ring <= 3 and centre in placer.cells


def test_moving_one_cell_adds_and_drops_exactly_the_edge_cells():
    s = ReplicatorState(init=True, seed=5, shape_files="rock.3ds", radius=4, min_objects=2, max_objects=2,
                        box_min=(-2000, -2000, -10), box_max=(2000, 2000, 10), scale_min=(1.0,) * 3,
                        scale_max=(1.0,) * 3, allow_terrain=True)
    placer = rep.ReplicatorPlacer("DynamicShapeReplicator", s)
    _run(placer, (100.0, 100.0, 0.0), _flat, 400)
    before = set(placer.cells)
    cx = math.floor(100 / 8 + 0.5)
    assert before == {(x, y) for x in range(cx - 4, cx + 5) for y in range(cx - 4, cx + 5)}
    seen = []

    def spy(x, y):
        seen.append((x, y))
        return (2.0, 1.0)
    work = 0
    steps = 0
    while True:
        work += placer.step((108.0, 100.0, 0.0), spy, 400, 10 ** 6)
        steps += 1
        if placer.finished:
            break
    after = set(placer.cells)
    assert after - before == {(cx + 5, y) for y in range(cx - 4, cx + 5)}
    assert before - after == {(cx - 4, y) for y in range(cx - 4, cx + 5)}
    assert all(x >= (cx + 5) * 8 - 4 for x, _ in seen)    # only the new column was tested
    assert work < 9 * 4 * 3 + 40 and steps == 1


def test_a_state_change_restarts_only_when_a_placement_field_changed():
    s = _state(ENTRIES[0]["state"])
    placer = rep.ReplicatorPlacer("DynamicShapeReplicator", s)
    ctl = (3.0, 11.0, 0.0)
    _run(placer, ctl, _flat, 400)
    n = len(placer.cells)
    assert n and placer.finished
    obj = dataclasses.replace(s, object=dataclasses.replace(s.object, name="renamed"))
    assert placer.set_state(obj) is False and len(placer.cells) == n
    assert placer.set_state(dataclasses.replace(s, seed=s.seed + 1)) is True and not placer.cells
    _run(placer, ctl, _flat, 400)
    assert placer.set_state(dataclasses.replace(s, seed=s.seed + 1)) is False
    assert sorted(_key(i) for i in placer.instances()) == sorted(
        _key(i) for i in rep.place("DynamicShapeReplicator", dataclasses.replace(s, seed=s.seed + 1), ctl, _flat))


def test_entering_the_origin_cell_drops_everything_and_leaving_it_regrows():
    s = _state(ENTRIES[0]["state"])
    placer = rep.ReplicatorPlacer("DynamicShapeReplicator", s)
    _run(placer, (30.0, 30.0, 0.0), _flat, 400)
    assert placer.cells
    _run(placer, (3.0, 3.0, 0.0), _flat, 400)
    assert placer.finished and not placer.cells and placer.count == 0
    _run(placer, (30.0, 30.0, 0.0), _flat, 400)
    assert placer.cells


def test_a_move_in_the_middle_of_a_pass_still_converges_to_the_full_placement():
    s = ReplicatorState(init=True, seed=11, shape_files="rock.3ds", radius=8, min_objects=1, max_objects=4,
                        box_min=(-4000, -4000, -10), box_max=(4000, 4000, 10), scale_min=(1.0,) * 3,
                        scale_max=(1.0,) * 3, allow_terrain=True)
    rng = random.Random(4)
    placer = rep.ReplicatorPlacer("DynamicShapeReplicator", s)
    ctl = (200.0, 200.0, 0.0)
    for _ in range(40):
        ctl = (ctl[0] + rng.choice([-16, -8, 0, 8, 24, 64]), ctl[1] + rng.choice([-8, 0, 8, 40]), 0.0)
        placer.step(ctl, _flat, 150, 10 ** 6)
    _run(placer, ctl, _flat, 400)
    assert sorted(_key(i) for i in placer.instances()) == sorted(
        _key(i) for i in rep.place("DynamicShapeReplicator", s, ctl, _flat))


# -- the shared budget and total --------------------------------------------------------------------

def _worst(kind, count):
    return ReplicatorState(init=True, seed=3, shape_files="rock.3ds" if kind == "DynamicShapeReplicator" else "g.png",
                           radius=255, min_objects=count, max_objects=count, box_min=(-32767,) * 3,
                           box_max=(32767,) * 3, scale_min=(1.0,) * 3, scale_max=(1.0,) * 3, allow_terrain=True,
                           allowed_slope=127)


@pytest.mark.parametrize("ground", [lambda x, y: None, _flat], ids=["no-ground", "ground"])
@pytest.mark.parametrize("budget", [50, 400, 2000])
def test_a_worst_case_scene_never_exceeds_the_budget_in_a_step(ground, budget):
    cover = rep.CoverSet()
    kinds = ["DynamicShapeReplicator", "DynamicGrass", "DynamicGrassReplicator"]
    for i in range(16):
        k = kinds[i % 3]
        cover.update(i, k, dataclasses.replace(_worst(k, 20 if k == "DynamicShapeReplicator" else 100), seed=i))
    limit = max(budget, rep.MIN_STEP_BUDGET)
    for n in range(120):
        calls = []
        rep_ground = (lambda x, y: (calls.append(1), ground(x, y))[1])
        r = cover.step((100.0 + 8 * n, 100.0, 0.0), rep_ground, budget)
        assert r.work <= limit
        assert len(calls) <= r.work                      # a ground test is a unit of work
        assert r.total <= rep.MAX_REPLICAS == 20000


def test_the_instance_total_is_shared_and_enforced_across_replicators():
    cover = rep.CoverSet(max_instances=300)
    for i in range(4):
        cover.update(i, "DynamicShapeReplicator", dataclasses.replace(_worst("DynamicShapeReplicator", 5), seed=i))
    for _ in range(400):
        r = cover.step((100.0, 100.0, 0.0), _flat, 400)
        assert r.total <= 300
        if r.capped:
            break
    assert r.capped and not r.finished and 0 < r.total <= 300
    assert sum(len(list(it)) for _, _, it in cover.instances()) == r.total
    cover.remove(0)                                       # room is freed: the others resume
    for _ in range(50):
        cover.step((100.0, 100.0, 0.0), _flat, 400)
    assert cover.total == 300                             # the placers that were starved took the freed room


def test_the_first_placer_rotates_so_none_starves():
    cover = rep.CoverSet()
    for i in range(3):
        cover.update(i, "DynamicShapeReplicator", dataclasses.replace(_worst("DynamicShapeReplicator", 1), seed=i))
    for _ in range(9):
        cover.step((100.0, 100.0, 0.0), _flat, rep.MIN_STEP_BUDGET)
    assert all(p.cells for p in cover._placers.values())


def test_invalidate_rebuilds_after_the_ground_changes():
    cover = rep.CoverSet()
    cover.update("a", "DynamicShapeReplicator", _state(ENTRIES[0]["state"]))
    ctl = (3.0, 11.0, 0.0)
    while not cover.step(ctl, _flat, 400).finished:
        pass
    n = cover.total
    cover.invalidate()
    assert cover.total == 0
    while not cover.step(ctl, _flat, 400).finished:
        pass
    assert cover.total == n
    cover.remove("a")
    assert cover.total == 0 and len(cover) == 0
    assert cover.step(ctl, _flat, 400).finished


def test_place_stays_bounded_and_counts_cell_seedings(monkeypatch):
    seeded = []
    real = rep.R250.__init__
    monkeypatch.setattr(rep.R250, "__init__", lambda self, seed: (seeded.append(1), real(self, seed))[1])
    out = rep.place("DynamicShapeReplicator", _worst("DynamicShapeReplicator", 1), (100.0, 100.0, 0.0), lambda x, y: None)
    assert out == [] and len(seeded) <= rep.MAX_ATTEMPTS


# -- decode desync: a garbage replicator payload does not take the next ghost with it --------------------

@pytest.mark.parametrize("garbage_bits", [1, 7, 40, 300])
def test_a_garbage_replicator_payload_leaves_the_next_ghost_readable(garbage_bits):
    classes = {5: "DynamicShapeReplicator", 6: "GameObject"}
    go = GameObjectState(name="after", position=(1.0, 2.0, 3.0), has_transform=True)
    body = BitWriter()
    write_game_object_update(body, go, full_game_object_mask(go))
    w = BitWriter()
    w.flag(True)
    w.bits(4, 4)
    w.flag(True); w.bits(1, 4); w.flag(False); w.bits(5, 12); w.bits(garbage_bits, 14)
    for i in range(garbage_bits):
        w.flag(i % 3 == 0)
    w.flag(True); w.bits(2, 4); w.flag(False); w.bits(6, 12); w.bits(body.pos, 14); w.append(body)
    w.flag(False)
    w.flag(True)                                        # a sentinel after the section
    r = BitReader(w.to_bytes(), w.pos)
    table, changes = GhostTable(), []
    bad = read_ghost_section(r, table, classes, changes)       # the link adds this to stats.bad_ghost_payloads
    assert bad == 1 and 1 not in table
    assert table[2].state.name == "after" and table[2].state.position == (1.0, 2.0, 3.0)
    assert r.flag() is True


# -- review round: late shapes, callback identity, shared empties, a failing ground ---------------------------

_LATE = ReplicatorState(init=True, seed=5, shape_files="a.3ds,b.3ds", radius=3, min_objects=2, max_objects=2,
                        box_min=(-999, -999, -99), box_max=(999, 999, 99), allow_terrain=True,
                        allowed_slope=45)


def test_shapes_that_load_after_the_ghost_create_start_the_cover_without_an_invalidate():
    """Upstream re-checks the shape resource every frame (replicate.cpp scatterReplicators), so cover appears
    when the download lands; the placer notices the change in the loaded answers and restarts."""
    have = set()
    placer = rep.ReplicatorPlacer("DynamicShapeReplicator", _LATE, lambda n: n in have)
    ctl = (100.0, 100.0, 0.0)
    _run(placer, ctl, _flat, 400)
    assert placer.finished and placer.count == 0
    have.update(("a.3ds", "b.3ds"))
    _run(placer, ctl, _flat, 400)
    assert placer.finished and placer.count > 0
    assert sorted(_key(i) for i in placer.instances()) == sorted(
        _key(i) for i in rep.place("DynamicShapeReplicator", _LATE, ctl, _flat, lambda n: True))
    have.discard("a.3ds")                                    # one of two goes away again: cover follows
    _run(placer, ctl, _flat, 400)
    assert {i.shape for i in placer.instances()} == {"b.3ds"}


def test_unchanged_loaded_answers_do_not_restart_the_placer():
    have = {"a.3ds"}
    placer = rep.ReplicatorPlacer("DynamicShapeReplicator", _LATE, lambda n: n in have)
    _run(placer, (100.0, 100.0, 0.0), _flat, 400)
    cells = placer.cells
    seen = []
    assert placer.step((100.0, 100.0, 0.0), lambda x, y: seen.append(1), 400, 20000) == 0
    assert placer.cells is cells and not seen and placer.finished


def test_set_state_without_loaded_keeps_the_callback_and_a_new_callback_alone_is_no_restart():
    have = {"a.3ds"}
    cb = lambda n: n in have                                 # noqa: E731
    placer = rep.ReplicatorPlacer("DynamicShapeReplicator", _LATE, cb)
    ctl = (100.0, 100.0, 0.0)
    _run(placer, ctl, _flat, 400)
    n = len(placer.cells)
    assert placer.set_state(_LATE) is False and placer.cells and len(placer.cells) == n
    assert {i.shape for i in placer.instances()} == {"a.3ds"}   # the missing b.3ds is still not drawn
    assert placer.set_state(_LATE, lambda n: n in have) is False and len(placer.cells) == n
    assert placer.set_state(dataclasses.replace(_LATE, seed=6)) is True    # a state change keeps the callback
    _run(placer, ctl, _flat, 400)
    assert {i.shape for i in placer.instances()} == {"a.3ds"}


def test_a_cover_set_update_with_an_identical_state_every_frame_lets_placement_finish():
    have = {"a.3ds", "b.3ds"}
    cover = rep.CoverSet()
    report = None
    for _ in range(2000):
        cover.update("k", "DynamicShapeReplicator", _LATE, lambda n: n in have)    # a fresh lambda every frame
        report = cover.step((100.0, 100.0, 0.0), _flat, 150)
        if report.finished:
            break
    assert report.finished and report.total > 0
    cover.update("k", "DynamicShapeReplicator", _LATE, lambda n: n in have)
    assert cover.step((100.0, 100.0, 0.0), _flat, 150).work == 0


def test_empty_cells_share_one_immutable_value_and_instances_are_tuples():
    placer = rep.ReplicatorPlacer("DynamicShapeReplicator", _LATE, lambda n: True)
    _run(placer, (100.0, 100.0, 0.0), lambda x, y: None, 400)       # no ground: every cell empty
    assert len(placer.cells) == 49 and placer.count == 0
    assert len({id(v) for v in placer.cells.values()}) == 1 and all(v == () for v in placer.cells.values())
    placer.invalidate()
    _run(placer, (100.0, 100.0, 0.0), _flat, 400)
    assert placer.count > 0 and all(isinstance(v, tuple) for v in placer.cells.values())


def test_a_ground_that_raises_loses_no_cell():
    ctl = (100.0, 100.0, 0.0)
    calls = [0]

    def flaky(x, y):
        calls[0] += 1
        if calls[0] == 5:
            raise RuntimeError("ground failed")
        return _flat(x, y)

    placer = rep.ReplicatorPlacer("DynamicShapeReplicator", _LATE, lambda n: True)
    with pytest.raises(RuntimeError):
        placer.step(ctl, flaky, 1000, 20000)
    _run(placer, ctl, flaky, 1000)
    assert placer.finished and len(placer.cells) == 49
    assert sorted(_key(i) for i in placer.instances()) == sorted(
        _key(i) for i in rep.place("DynamicShapeReplicator", _LATE, ctl, _flat, lambda n: True))


def test_a_garbage_replicator_payload_through_the_link_is_counted_once_and_the_next_ghost_lands():
    link = connected_link()
    rep_cls, obj = object_id(link, "DynamicShapeReplicator"), object_id(link, "GameObject")
    garbage = BitWriter()
    for i in range(40):
        garbage.flag(i % 3 == 0)
    good = BitWriter()
    go = GameObjectState(name="after", position=(1.0, 2.0, 3.0), has_transform=True)
    write_game_object_update(good, go, full_game_object_mask(go))
    link.datagram_received(server_data_packet(1, 0, ghosts=[(1, rep_cls, garbage), (2, obj, good)]), 1.0)
    assert link.stats.bad_ghost_payloads == 1
    assert 1 not in link.ghosts and link.ghosts[2].state.name == "after"


# -- per-cell reads and change tracking for a renderer -----------------------------------------------------

def _settled(budget=400, **kw):
    cover = rep.CoverSet()
    cover.update("k", "DynamicShapeReplicator", dataclasses.replace(_LATE, **kw), lambda n: True)
    ctl = (100.0, 100.0, 0.0)
    while not cover.step(ctl, _flat, budget).finished:
        pass
    return cover, ctl


def _apply(held, ch):
    if ch.full:
        held.clear()
    held.update(ch.added)
    for cell in ch.dropped:
        held.pop(cell, None)


def test_cover_set_cells_is_a_live_read_only_view_of_the_placers_cells():
    cover, _ = _settled()
    view = cover.cells("k")
    assert len(view) == 49 and all(isinstance(v, tuple) for v in view.values())
    with pytest.raises(TypeError):
        view[(0, 0)] = ()
    with pytest.raises(KeyError):
        cover.cells("nope")
    cover.step((100.0 + 8, 100.0, 0.0), _flat, 400)
    assert len(view) == 49 and set(view) == set(cover.cells("k"))   # the same live mapping, now moved on


def test_walking_one_cell_reports_exactly_the_edge_cells():
    cover, ctl = _settled()
    r0 = cover.revision
    ch = cover.changed("k", 0)
    assert ch.full and len(ch.added) == 49 and ch.revision == r0
    assert cover.changed("k", r0) == rep.CellChanges(r0, False, {}, ())
    while not cover.step((ctl[0] + 8, ctl[1], 0.0), _flat, 400).finished:
        pass
    ch = cover.changed("k", r0)
    assert not ch.full and ch.revision == cover.revision > r0
    cx = int(ctl[0] / 8 + 0.5)
    cy = int(ctl[1] / 8 + 0.5)
    assert set(ch.added) == {(cx + 4, y) for y in range(cy - 3, cy + 4)}
    assert set(ch.dropped) == {(cx - 3, y) for y in range(cy - 3, cy + 4)}
    assert all(ch.added[c] == cover.cells("k")[c] for c in ch.added)


def test_applying_the_changes_keeps_a_consumers_copy_equal_to_the_placers_cells():
    cover, ctl = _settled()
    held, seen = {}, 0
    rng = random.Random(4)
    x, y = ctl[0], ctl[1]
    for n in range(300):
        x += rng.choice((-8, 0, 8, 100))
        y += rng.choice((-8, 0, 8))
        cover.step((x, y, 0.0), _flat, rng.choice((101, 400)))
        if n % 3 == 0:
            ch = cover.changed("k", seen)
            seen = ch.revision
            _apply(held, ch)
            assert held == dict(cover.cells("k"))


def test_a_restart_reports_everything():
    cover, ctl = _settled()
    seen = cover.revision
    cover.update("k", "DynamicShapeReplicator", dataclasses.replace(_LATE, seed=9), lambda n: True)
    cover.step(ctl, _flat, 400)
    ch = cover.changed("k", seen)
    assert ch.full and ch.dropped == ()
    cover.invalidate()
    ch = cover.changed("k", ch.revision)
    assert ch.full and len(ch.added) == 0
    cover.update("k", "DynamicGrass", _LATE)                        # another class: a new placer
    assert cover.changed("k", ch.revision).full


def test_an_undrained_consumer_does_not_grow_memory_and_is_told_to_rebuild():
    cover, ctl = _settled(radius=3, min_objects=0, max_objects=0, box_min=(-32767,) * 3, box_max=(32767,) * 3)
    placer = cover._placers["k"]
    x = ctl[0]
    for _ in range(3000):                                          # 3000 cell moves, 14 cell events each
        x += 8
        cover.step((x, ctl[1], 0.0), _flat, 400)
        assert len(placer._log_revs) <= rep.CHANGE_LOG_MAX and len(placer._log_cells) == len(placer._log_revs)
    ch = cover.changed("k", 0)
    assert ch.full and len(ch.added) == 49 and cover.revision > 10 * rep.CHANGE_LOG_MAX
    near = cover.revision - 10                                     # a consumer only a few events behind is not
    assert not cover.changed("k", near).full


# -- edge seeds and the full-rebuild snapshot ------------------------------------------------------------

EDGE = 2 ** 31 - 1 - (256 * 13 + 13)       # cell (13, 13) of this state seeds R250 with 2^31 - 1


def test_the_edge_seeds_still_match_the_stepwise_streams_and_neither_seeds_slowly():
    """2^31 - 1 is a fixed point of the loop (built directly); the int32 minimum's first step is an ordinary value
    (table form). Neither runs the 500 steps, so neither is marked filled."""
    for seed in (2 ** 31 - 1, -2 ** 31):
        r, ref = rep.R250(seed), _eager_r250(seed)
        assert not r.filled
        assert [r.next() for _ in range(300)] == [next(ref) for _ in range(300)]


def test_a_cell_seeded_by_an_edge_value_is_charged_like_any_other_long_cell():
    s = dataclasses.replace(_LATE, seed=EDGE, min_objects=12, max_objects=12, box_min=(-999,) * 3, box_max=(999,) * 3)
    _, work = rep.place_cell("DynamicGrass", s, 13, 13, _flat)
    assert 1 + 12 <= work <= 1 + 12 + rep.FILL_WORK          # a table fill is charged if the stream long enough made one


def test_sixteen_edge_seeded_placers_stay_within_the_budget_plus_one_cell():
    cover = rep.CoverSet()
    s = dataclasses.replace(_LATE, seed=EDGE, radius=1, min_objects=12, max_objects=12, allow_terrain=True)
    for k in range(16):
        cover.update(k, "DynamicGrass", s)
    r = cover.step((100.0, 100.0, 0.0), _flat, rep.DEFAULT_STEP_BUDGET)
    assert r.work <= rep.DEFAULT_STEP_BUDGET


def test_a_full_rebuild_result_is_a_snapshot_not_a_live_view():
    cover, ctl = _settled()
    ch = cover.changed("k", 0)
    assert ch.full and isinstance(ch.added, dict)
    held = set(ch.added)
    for cell in ch.added:                                   # iterate across a step that adds and drops cells
        cover.step((ctl[0] + 8, ctl[1], 0.0), _flat, 400)
    assert set(ch.added) == held and set(cover.cells("k")) != held


# -- the origin dead spot switch ---------------------------------------------------------------------------

_ORIGIN = dataclasses.replace(_LATE, radius=3, min_objects=3, max_objects=3, box_min=(-999,) * 3, box_max=(999,) * 3)


def _cells_at(ctl, dead):
    p = rep.ReplicatorPlacer("DynamicShapeReplicator", _ORIGIN, lambda n: True, origin_dead_spot=dead)
    _run(p, ctl, _flat, 400)
    return p


def test_the_default_keeps_the_dead_spot_and_the_helpers_agree():
    assert rep.centre_cell((-0.5, -0.5)) is None and rep.centre_cell((-0.5, -0.5), False) == (0, 0)
    assert not _cells_at((-0.5, -0.5), True).cells
    assert rep.place("DynamicShapeReplicator", _ORIGIN, (-0.5, -0.5, 0.0), _flat, lambda n: True) == []
    assert rep.CoverSet().origin_dead_spot is True


def test_without_the_dead_spot_the_origin_cell_grows_like_any_other_centre():
    p = _cells_at((-0.5, -0.5, 0.0), False)
    q = _cells_at((8.0, 0.0, 0.0), False)                  # centre cell (1, 0)
    assert p.finished and len(p.cells) == 49 and p.count > 0
    shared = set(p.cells) & set(q.cells)
    assert len(shared) == 42 and all(p.cells[c] == q.cells[c] for c in shared)
    for c in shared:                                       # per cell exactly what place_cell gives
        assert list(p.cells[c]) == rep.place_cell("DynamicShapeReplicator", _ORIGIN, c[0], c[1], _flat, lambda n: True)[0]
    assert (0, 0) in p.cells
    whole = rep.place("DynamicShapeReplicator", _ORIGIN, (-0.5, -0.5, 0.0), _flat, lambda n: True, origin_dead_spot=False)
    assert sorted(_key(i) for i in p.instances()) == sorted(_key(i) for i in whole)


def test_stepping_across_the_origin_does_not_drop_the_block():
    p = _cells_at((-20.0, 0.0, 0.0), False)
    for x in (-12.0, -4.0, -0.5, 0.5, 4.0, 12.0, 20.0):
        _run(p, (x, 0.0, 0.0), _flat, 400)
        assert p.finished and len(p.cells) == 49, x


def test_the_change_reports_stay_consistent_across_the_origin_with_the_switch_off():
    cover = rep.CoverSet(origin_dead_spot=False)
    cover.update("k", "DynamicShapeReplicator", _ORIGIN, lambda n: True)
    held, seen = {}, 0
    rng = random.Random(8)
    x, y = 0.0, 0.0
    for n in range(300):
        x += rng.choice((-8, -3, 0, 3, 8, 90))
        y += rng.choice((-8, 0, 8))
        if n % 50 == 49:
            x, y = 0.0, 0.0
        cover.step((x, y, 0.0), _flat, rng.choice((101, 400)))
        if n % 3 == 0:
            ch = cover.changed("k", seen)
            seen = ch.revision
            _apply(held, ch)
            assert held == dict(cover.cells("k"))
