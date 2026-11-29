"""prepare_object / ServerLink.upsert_prepared: the same wire bytes as upsert_object, one build shared by many links."""
import dataclasses

import pytest
from link3d_server_support import Loopback, small_scene

from reborn_protocol.link3d.scene import PreparedObject, SceneObject, prepare_object, validate_object


def _capture(lb: Loopback):
    sent = []
    orig = lb.s2c.send

    def send(data, now):
        sent.append((now, bytes(data)))
        orig(data, now)

    lb.s2c.send = send
    return sent


def _connected(lb: Loopback):
    lb.run(60.0, until=lambda: lb.client.login_step == 6 and lb.server is not None
           and lb.server.control_state.name == "DELIVERED")
    assert lb.client.login_step == 6
    lb.run(3.0)


# create, then one update per kind of section, then several at once, then no change
STEPS = [
    SceneObject("p", name="Bob", shape="a.dts", position=(1.0, 2.0, 3.0)),
    SceneObject("p", name="Bob2", shape="a.dts", position=(1.0, 2.0, 3.0)),                       # name
    SceneObject("p", name="Bob2", shape="a.dts", position=(1.0, 2.0, 3.0), scale=(2.0, 2.0, 2.0)),  # scale
    SceneObject("p", name="Bob2", shape="b.dts", position=(1.0, 2.0, 3.0), scale=(2.0, 2.0, 2.0)),  # shape
    SceneObject("p", name="Bob2", shape="b.dts", skin="red", position=(1.0, 2.0, 3.0), scale=(2.0, 2.0, 2.0)),
    SceneObject("p", name="Bob2", shape="b.dts", skin="red", position=(4.0, 2.0, 3.0), scale=(2.0, 2.0, 2.0)),
    SceneObject("p", name="Bob2", shape="b.dts", skin="red", position=(4.0, 2.0, 3.0), angle=1.0, axis=(0.0, 1.0, 0.0),
                scale=(2.0, 2.0, 2.0)),
    SceneObject("p", name="Bob2", shape="b.dts", skin="red", position=(4.0, 2.0, 3.0), angle=1.0, axis=(0.0, 1.0, 0.0),
                scale=(2.0, 2.0, 2.0), chat="hi"),
    SceneObject("p", name="Bob2", shape="b.dts", skin="red", position=(4.0, 2.0, 3.0), angle=1.0, axis=(0.0, 1.0, 0.0),
                scale=(2.0, 2.0, 2.0), chat="hi", nickname="Bobby", nick_color=(1, 2, 3, 4)),
    SceneObject("p", name="Bob2", shape="b.dts", skin="red", position=(4.0, 2.0, 3.0), angle=1.0, axis=(0.0, 1.0, 0.0),
                scale=(2.0, 2.0, 2.0), chat="hi", nickname="Bobby", nick_color=(1, 2, 3, 4), flags=0),
    SceneObject("p", name="Bob2", shape="b.dts", skin="red", position=(4.0, 2.0, 3.0), angle=1.0, axis=(0.0, 1.0, 0.0),
                scale=(2.0, 2.0, 2.0), chat="hi", nickname="Bobby", nick_color=(1, 2, 3, 4), flags=0),
    SceneObject("p", name="Z" * 40, shape="c.dts", position=(9.0, 9.0, 9.0), chat="x", nickname="N", flags=3),
]


def _run(apply):
    lb = Loopback(scene=small_scene())
    sent = _capture(lb)
    _connected(lb)
    for o in STEPS:
        apply(lb.server, o)
        lb.run(0.5)
    return sent, lb


def test_prepared_path_is_bit_identical_on_the_wire_for_create_and_every_update():
    a, lba = _run(lambda link, o: link.upsert_object(o))
    b, lbb = _run(lambda link, o: link.upsert_prepared(prepare_object(o)))
    assert len(a) > 20 and a == b
    ia, ib = lba.server.ghost_index("p"), lbb.server.ghost_index("p")
    assert ia == ib is not None
    assert lba.client.ghosts[ia].state == lbb.client.ghosts[ib].state
    assert lba.client.ghosts[ia].state.name and lba.client.ghosts[ia].state.name.startswith("Z")


def test_one_prepared_object_shared_by_three_links():
    lbs = [Loopback(scene=small_scene()) for _ in range(3)]
    for lb in lbs:
        _connected(lb)
    for o in STEPS:
        p = prepare_object(o)
        for lb in lbs:
            assert lb.server.upsert_prepared(p) is True
            lb.run(0.5)
    for lb in lbs:
        i = lb.server.ghost_index("p")
        assert lb.client.ghosts[i].state == lbs[0].client.ghosts[lbs[0].server.ghost_index("p")].state
    assert lbs[0].client.ghosts[lbs[0].server.ghost_index("p")].state.name == STEPS[-1].name[:len(
        lbs[0].client.ghosts[lbs[0].server.ghost_index("p")].state.name)]
    assert lbs[1].server.ghost_count == lbs[2].server.ghost_count == lbs[0].server.ghost_count


def test_prepared_object_is_immutable():
    p = prepare_object(SceneObject("k", name="n"))
    assert isinstance(p, PreparedObject)
    for attr, val in (("key", "x"), ("state", None)):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(p, attr, val)
    with pytest.raises((AttributeError, TypeError)):
        p.extra = 1  # type: ignore[attr-defined]
    with pytest.raises(dataclasses.FrozenInstanceError):
        del p.key
    # applying it to links never alters it
    snap = dataclasses.replace(p.state)
    lb = Loopback(scene=small_scene())
    _connected(lb)
    lb.server.upsert_prepared(p)
    lb.server.upsert_prepared(prepare_object(SceneObject("k", name="other")))
    assert p.state == snap


def test_prepare_object_raises_like_validate_object():
    for bad in (SceneObject([], name="x"), SceneObject("k", position=(1.0, 2.0)),
                SceneObject("k", position=(float("nan"), 0.0, 0.0)), SceneObject("k", flags=True),
                SceneObject("k", name=5)):  # type: ignore[arg-type]
        with pytest.raises(ValueError) as e1:
            validate_object(bad)
        with pytest.raises(ValueError) as e2:
            prepare_object(bad)
        assert str(e1.value) == str(e2.value)
