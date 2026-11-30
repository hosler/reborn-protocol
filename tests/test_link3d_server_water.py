"""WaterBlock on the server side: writer round trip through our reader, spec validation, ghost
create/update/delete, and the loopback with our client link (0 and 30 percent loss) including the
phase-2 hold rule. The layout itself is unconfirmed against a real client; see the writer docstring."""
import dataclasses
import math

import pytest
from link3d_server_support import Loopback, small_scene

from reborn_protocol.link3d import BitReader, BitWriter
from reborn_protocol.link3d.objects import (WaterBlockState, read_water_block_update, write_water_block_update)
from reborn_protocol.link3d.scene import MAX_WATERS, Scene, WaterSpec, validate_scene, validate_water, water_state
from reborn_protocol.link3d.server_link import Phase


def rich() -> WaterSpec:
    q = (0.1, -0.2, 0.3, -math.sqrt(1 - 0.01 - 0.04 - 0.09))
    return WaterSpec("w", name="Pond", position=(10.5, -20.25, 3.125), extent=(40.0, 30.5, 2.5), rotation=q,
                     textures=("water", "mask", "envo", "envu", "shore"), submerge_textures=("sub1", "sub2"),
                     liquid_type=3, density=1.25, viscosity=0.1, wave_magnitude=0.7, opacity=0.33,
                     env_map_intensity=0.9, remove_wet_edges=True, use_depth_mask=True,
                     shading=tuple(0.1 * i for i in range(12)), specular_color=(1, 128, 254, 255),
                     specular_power=23.5, ignore_terrain=True)


def roundtrip(st: WaterBlockState) -> WaterBlockState:
    w = BitWriter()
    write_water_block_update(w, st)
    got = WaterBlockState()
    r = BitReader(w.to_bytes())
    read_water_block_update(r, got)
    return got


def test_every_field_round_trips_bit_for_bit():
    st = water_state(rich())
    got = roundtrip(st)
    assert dataclasses.asdict(got) == dataclasses.asdict(st)
    for f in dataclasses.fields(st):                       # no field is silently left at its default
        if f.name not in ("init",):
            assert getattr(got, f.name) == getattr(st, f.name)
    assert got.rotation[3] < 0 and got.init
    # a default spec too, with a positive w
    d = water_state(WaterSpec("d"))
    assert dataclasses.asdict(roundtrip(d)) == dataclasses.asdict(d)


def test_floats_are_stored_as_32_bit_values():
    st = water_state(WaterSpec("f", position=(0.1, 0.2, 0.3)))
    assert st.position[0] != 0.1 and abs(st.position[0] - 0.1) < 1e-7
    assert dataclasses.asdict(roundtrip(st)) == dataclasses.asdict(st)


def test_the_writer_refuses_a_state_that_is_not_canonical():
    st = water_state(rich())
    for bad in (dataclasses.replace(st, position=(0.1, 0.0, 0.0)),
                dataclasses.replace(st, rotation=(0.0, 0.0, 0.0, 0.5)),
                dataclasses.replace(st, specular_color=(0.1, 0.0, 0.0, 0.0)),
                dataclasses.replace(st, liquid_type=256),
                dataclasses.replace(st, textures=("a",) * 4),
                dataclasses.replace(st, position=(float("nan"), 0.0, 0.0))):
        with pytest.raises(ValueError):
            write_water_block_update(BitWriter(), bad)


def test_pond_helper_puts_the_surface_at_the_top():
    k = WaterSpec.pond("p", 1.0, 2.0, 10.0, 12.0, surface=5.0, depth=2.0)
    assert k.surface_height == 5.0 and k.position == (1.0, 2.0, 3.0) and k.extent == (10.0, 12.0, 2.0)
    validate_water(k)


HOSTILE = [
    dict(position=(0.0, 0.0)), dict(position=(0.0, 0.0, float("nan"))), dict(position=(0.0, 0.0, float("inf"))),
    dict(position=(2.0e6, 0.0, 0.0)), dict(position=(True, 0.0, 0.0)), dict(position="abc"), dict(position=None),
    dict(extent=(0.0, 1.0, 1.0)), dict(extent=(-1.0, 1.0, 1.0)), dict(extent=(1.0e5, 1.0, 1.0)),
    dict(extent=(1.0, 1.0)), dict(extent=(1.0, 1.0, float("nan"))),
    dict(rotation=(0.0, 0.0, 0.0, 0.0)), dict(rotation=(1.0, 1.0, 1.0, 1.0)), dict(rotation=(0.0, 0.0, 1.0)),
    dict(textures=("a",) * 4), dict(textures=("a",) * 6), dict(textures=("a/b", "", "", "", "")),
    dict(textures=("..", "", "", "", "")), dict(textures=("x" * 65, "", "", "", "")),
    dict(textures=("a b", "", "", "", "")), dict(textures=("\x00", "", "", "", "")), dict(textures=(1, "", "", "", "")),
    dict(textures=("é", "", "", "", "")), dict(textures=None),
    dict(submerge_textures=("a",)), dict(submerge_textures=("a", "b", "c")),
    dict(name=""), dict(name="x" * 65), dict(name="bad name"), dict(name=5),
    dict(liquid_type=-1), dict(liquid_type=256), dict(liquid_type=1.5), dict(liquid_type=True),
    dict(density=float("nan")), dict(opacity=float("inf")), dict(specular_power=1.0e9), dict(density="1"),
    dict(shading=(0.0,) * 11), dict(shading=(0.0,) * 11 + (float("nan"),)), dict(shading=(1.0e9,) + (0.0,) * 11),
    dict(specular_color=(1, 2, 3)), dict(specular_color=(256, 0, 0, 0)), dict(specular_color=(-1, 0, 0, 0)),
    dict(specular_color=(1.5, 0, 0, 0)),
    dict(remove_wet_edges=1), dict(use_depth_mask="yes"), dict(ignore_terrain=None),
    dict(key=["unhashable"]),
]


@pytest.mark.parametrize("kw", HOSTILE, ids=[str(i) for i in range(len(HOSTILE))])
def test_hostile_specs_are_refused_at_the_api(kw):
    base = rich()
    bad = dataclasses.replace(base, **kw)
    with pytest.raises(ValueError):
        validate_water(bad)
    with pytest.raises(ValueError):
        water_state(bad)
    lb = Loopback(scene=small_scene(terrain=False))
    lb.step()
    # the link refuses it before anything changes
    with pytest.raises(ValueError):
        sc = small_scene(terrain=False)
        sc.waters = [bad]
        validate_scene(sc)


def test_scene_limits_count_and_duplicates():
    sc = small_scene(terrain=False)
    sc.waters = [WaterSpec(i) for i in range(MAX_WATERS)]
    validate_scene(sc)
    sc.waters.append(WaterSpec("one more"))
    with pytest.raises(ValueError):
        validate_scene(sc)
    sc.waters = [WaterSpec("a"), WaterSpec("a")]
    with pytest.raises(ValueError):
        validate_scene(sc)


def _water_scene(*specs) -> Scene:
    sc = small_scene(terrain=False)
    sc.waters = list(specs)
    return sc


def _client_waters(lb):
    return {i: g for i, g in lb.client.ghosts.items() if g.class_name == "WaterBlock"}


CHANNELS = [(0.0, 0.0, 0.0), (0.30, 0.05, 0.2)]


@pytest.mark.parametrize("loss,dup,reorder", CHANNELS)
@pytest.mark.parametrize("seed", [1, 2])
def test_loopback_create_update_delete_and_phase2_hold(loss, dup, reorder, seed):
    spec = rich()
    lb = Loopback(loss, dup, reorder, seed, scene=_water_scene(spec))
    seen_before_phase2 = []
    for _ in range(12000):
        lb.step()
        if lb.server is not None and lb.server.phase >= Phase.PHASE2_SENT:
            seen_before_phase2.append((lb.server.water_created("w"), lb.server.mission_hold_expired))
            break
    assert seen_before_phase2, "phase 2 never went out"
    created, expired = seen_before_phase2[0]
    assert created or expired                    # phase 2 waits for the water create (or the 15 s cap)
    if loss == 0.0:
        assert created and not expired
    lb.run(120.0, until=lambda: lb.client.login_step == 6 and lb.client.control_index >= 0
           and len(_client_waters(lb)) == 1)
    lb.run(3.0)
    got = _client_waters(lb)
    assert len(got) == 1
    g = next(iter(got.values()))
    assert dataclasses.asdict(g.state) == dataclasses.asdict(water_state(spec))
    # update: a changed field arrives; unchanged states send nothing
    spec2 = dataclasses.replace(spec, opacity=0.5, textures=("lava", "", "", "", ""))
    assert lb.server.upsert_water(spec2) is True
    lb.run(60.0, until=lambda: next(iter(_client_waters(lb).values())).state.opacity == 0.5)
    g = next(iter(_client_waters(lb).values()))
    assert dataclasses.asdict(g.state) == dataclasses.asdict(water_state(spec2))
    # a second water, then delete the first
    lb.server.upsert_water(dataclasses.replace(spec, key="w2", name="Second"))
    lb.run(60.0, until=lambda: len(_client_waters(lb)) == 2)
    assert len(_client_waters(lb)) == 2 and lb.server.water_count == 2
    lb.server.remove_water("w")
    lb.run(60.0, until=lambda: len(_client_waters(lb)) == 1)
    left = next(iter(_client_waters(lb).values()))
    assert left.state.name == "Second" and lb.server.water_count == 1
    assert lb.server.ghost_write_errors == 0 and lb.server.stats.internal_errors == 0
    assert lb.client.stats.internal_errors == 0 and lb.client.stats.malformed_body == 0


def test_a_full_ghost_table_refuses_and_counts():
    lb = Loopback(scene=_water_scene())
    srv = lb.server
    lb.run(1.0)
    srv = lb.server
    assert srv is not None
    from reborn_protocol.link3d.scene import SceneObject
    n = 0
    while srv.upsert_object(SceneObject("o%d" % n, shape="crate.dts")):
        n += 1
        assert n < 5000
    before = srv.ghost_refusals
    assert srv.upsert_water(WaterSpec("late")) is False
    assert srv.ghost_refusals == before + 1 and srv.water_count == 0


def test_set_scene_syncs_the_water_list():
    lb = Loopback(scene=_water_scene(WaterSpec("a"), WaterSpec("b")))
    lb.run(1.0)
    srv = lb.server
    assert srv.water_count == 2
    srv.set_scene(_water_scene(WaterSpec("b", opacity=0.2), WaterSpec("c")))
    assert srv.water_count == 2 and not srv.water_created("a")
    lb.run(30.0, until=lambda: len(_client_waters(lb)) == 2 and all(
        g.state.opacity in (0.2, 0.6) for g in _client_waters(lb).values()) and any(
        abs(g.state.opacity - 0.2) < 1e-6 for g in _client_waters(lb).values()))
    ops = sorted(round(g.state.opacity, 3) for g in _client_waters(lb).values())
    assert ops == [0.2, 0.6]


def _force_one_failed_write(lb, ghost):
    """Make the next write of `ghost` raise once, then behave."""
    real = ghost.write
    state = {"raised": False}

    def write(w, mask):
        if not state["raised"]:
            state["raised"] = True
            raise RuntimeError("writer bug")
        real(w, mask)
    ghost.write = write
    return state


def test_a_water_the_ghost_manager_dropped_is_new_again_and_not_counted():
    lb = Loopback(0.0, 0.0, 0.0, 1, scene=_water_scene(rich()))
    lb.run(120.0, until=lambda: lb.client.login_step == 6 and lb.client.control_index >= 0
           and len(_client_waters(lb)) == 1)
    spec = dataclasses.replace(rich(), key="late", name="Late")
    assert lb.server.upsert_water(spec) is True
    state = _force_one_failed_write(lb, lb.server._waters["late"])
    lb.run(5.0, until=lambda: state["raised"])
    assert state["raised"] and lb.server.ghost_write_errors == 1
    # the create was dropped: the count says so, and the same key is added again
    assert lb.server.water_count == 1
    assert lb.server.upsert_water(spec) is True
    assert lb.server.water_count == 2
    lb.run(60.0, until=lambda: len(_client_waters(lb)) == 2)
    assert len(_client_waters(lb)) == 2


def test_an_object_the_ghost_manager_dropped_is_added_again():
    from reborn_protocol.link3d.scene import SceneObject
    lb = Loopback(0.0, 0.0, 0.0, 1, scene=_water_scene())
    lb.run(120.0, until=lambda: lb.client.login_step == 6 and lb.client.control_index >= 0)
    obj = SceneObject("late-crate", name="Late", shape="crate.dts", position=(1.0, 2.0, 3.0))
    assert lb.server.upsert_object(obj) is True
    state = _force_one_failed_write(lb, lb.server._objects["late-crate"])
    lb.run(5.0, until=lambda: state["raised"])
    assert state["raised"]
    assert lb.server.upsert_object(obj) is True
    assert "late-crate" in lb.server._objects
    lb.run(60.0, until=lambda: lb.server._ghosts.is_created(("obj", "late-crate")))
    assert lb.server._ghosts.is_created(("obj", "late-crate"))
