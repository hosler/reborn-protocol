"""GS1 untyped-name lookup order and strict-mode client scoping (GServer-v2 dbc4f5cb).

Oracle: GServer-v2 server/src/scripting/gs1/GS1Visitor.cpp, commit dbc4f5cb
("The variables i and this.i link to the same variable").

* getGameVariableFromStorage, GS1Visitor.cpp:497-541: an untyped identifier is
  resolved server store -> property on the current source -> property on the
  original source -> property on the event initiator -> built-in variable
  store (the built-in store used to be searched first, so a script variable
  shadowed a property of the same name; now the property wins).
* visitIdentifierValue, GS1Visitor.cpp:1612-1637: with strictMode set or
  alwaysScopeVariables false (defaults false / true, ScriptEngineGS1.h:167-168)
  `client.`/`cliento.`/`clientr.`/`clientro.` map to LOCAL storage and the
  prefix is not stripped.
"""
from reborn_protocol.gs1 import parse
from reborn_protocol.gs1.interp import Interpreter
from reborn_protocol.gs1.runtime import Context, MemoryHost


def run_with(src, attrs=None, local_clients=False, player_flags=None):
    host = MemoryHost(attrs or {})
    ctx = Context(host)
    if player_flags:
        ctx.vars.player_flags.update(player_flags)
    it = Interpreter(ctx)
    it.client_names_are_local = local_clients
    it.run(parse(src))
    return ctx, host


def test_untyped_name_reads_property_before_variable_store():
    # GS1Visitor.cpp:520-523 (step 2) precedes :541 (step 5).
    ctx, _ = run_with("this.r = deaths;", {"deaths": 33.0},
                      player_flags={"deaths": 5.0})
    assert ctx.vars.get("this", "r") == 33.0


def test_untyped_name_falls_back_to_variable_store():
    # GS1Visitor.cpp:541: no property -> built-in variable store.
    ctx, _ = run_with("this.r = fake;", {}, player_flags={"fake": 7.0})
    assert ctx.vars.get("this", "r") == 7.0


def test_untyped_write_goes_to_property_not_store():
    # Reference test (Catch_tests/GS1/GS1_tests.cpp, dbc4f5cb): `y = 10;` sets
    # the source's property, not a variable.
    ctx, host = run_with("y = 10;", {"y": 1.0})
    assert host.attrs["y"] == 10.0
    assert "y" not in ctx.vars.player_flags


def test_this_and_untyped_do_not_alias():
    # An untyped name is never resolved against the `this` store any more
    # (GS1Visitor.cpp removed checkStore: only properties are consulted).
    ctx, _ = run_with("this.i = 4; this.r = i;")
    assert ctx.vars.get("this", "r") != 4.0


def test_client_prefix_stays_client_scope_by_default():
    ctx, _ = run_with("client.fakevar = 3;")
    assert ctx.vars.get("client", "fakevar") == 3.0
    assert ctx.vars.get("local", "client.fakevar") != 3.0


def test_strict_mode_client_prefix_maps_to_local_unstripped():
    # GS1Visitor.cpp:1612-1637; Catch test CHECK(scriptStore "client.fakevar"
    # == 42) and CHECK_FALSE(playerstore->contains("client.fakevar")).
    ctx, _ = run_with("client.fakevar = 42; cliento.fakevar = 6;",
                      local_clients=True)
    assert ctx.vars.get("local", "client.fakevar") == 42.0
    assert ctx.vars.get("local", "cliento.fakevar") == 6.0
    assert "fakevar" not in ctx.vars.scopes["client"]
    assert "client.fakevar" not in ctx.vars.player_flags


def test_strict_mode_client_read_comes_from_local():
    ctx, _ = run_with("client.v = 9; this.r = client.v;", local_clients=True)
    assert ctx.vars.get("this", "r") == 9.0
