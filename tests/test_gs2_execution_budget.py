"""The optional shared execution budget (ExecutionBudget).

Off by default: with no active budget every VM keeps its own per-event max_ops cap, exactly as
before. A host that runs untrusted scripts activates one budget for a whole pass; every VM that
runs inside it, cross-VM callees included, charges it, and a callee's own per-call counter reset
does not reset it.
"""
from __future__ import annotations

import pytest

from reborn_protocol.gs2 import GS2VM, GS2Host, ExecutionBudget, active_budget
from reborn_protocol.gs2.compiler import Gs2Compiler, find_compiler
from reborn_protocol.gs2.vm import NOT_HANDLED

_BINARY = find_compiler()
pytestmark = pytest.mark.skipif(_BINARY is None, reason="gs2test compiler not built")


def _compile(source: str) -> bytes:
    compiler = Gs2Compiler(_BINARY)
    blob = compiler.compile(source)
    assert blob is not None, compiler.last_error
    return blob


class _Host(GS2Host):
    """One globals dict for every VM, as in the real client."""

    def __init__(self):
        self.globals = {}

    def get_globals(self):
        return self.globals

    def get_object(self, name):
        return None

    def create_object(self, classname, arg):
        return None

    def sleep(self, vm, seconds):
        pass

    def call_builtin(self, vm, name, args, obj=None):
        return NOT_HANDLED


PROVIDER = """
function onCreated() { prov = this; }
public function work() {
  for (temp.k = 0; temp.k < 20000; temp.k++) this.c++;
  return 1;
}
"""

CALLER = """
function run() {
  for (temp.i = 0; temp.i < 40; temp.i++) { prov.work(); this.n = temp.i; }
}
"""

SPIN = """
function run() { while (true) { this.n++; } }
"""


def _pair():
    host = _Host()
    provider = GS2VM(_compile(PROVIDER), name="provider", host=host)
    provider.call("onCreated")
    caller = GS2VM(_compile(CALLER), name="caller", host=host)
    return provider, caller


def test_no_budget_by_default_keeps_the_per_event_cap():
    assert active_budget() is None
    provider, caller = _pair()
    caller.call("run")
    # Each cross-VM call starts a fresh per-call count, so 40 calls of 20000 increments all run:
    # the unchanged default behaviour the 2D client relies on.
    assert provider.this.get("c") == 800000
    assert caller.this.get("n") == 39
    spin = GS2VM(_compile(SPIN), name="spin")
    spin.call("run")
    assert spin.this.get("n") <= GS2VM.max_ops


def test_cross_vm_calls_charge_the_callers_budget():
    provider, caller = _pair()
    budget = ExecutionBudget(100_000)
    with budget.active():
        caller.call("run")
    assert budget.exhausted
    assert provider.this.get("c") < 100_000
    assert (caller.this.get("n") or 0) < 39
    assert active_budget() is None


def test_one_budget_spans_several_vms():
    spins = [GS2VM(_compile(SPIN), name="spin%d" % i) for i in range(4)]
    budget = ExecutionBudget(50_000)
    with budget.active():
        for vm in spins:
            vm.call("run")
    total = sum(vm.this.get("n") or 0 for vm in spins)
    assert total < 50_000
    assert spins[-1].this.get("n") is None              # nothing left for the last one


def test_deadline_ends_the_event():
    now = [0.0]

    def clock():
        now[0] += 0.001                                 # every read is 1 ms later
        return now[0]
    spin = GS2VM(_compile(SPIN), name="spin")
    budget = ExecutionBudget(10_000_000, seconds=0.010, clock=clock)
    with budget.active():
        spin.call("run")
    assert budget.exhausted
    assert budget.used <= 11 * ExecutionBudget.CHECK_EVERY


def test_child_budget_charges_its_parent():
    parent = ExecutionBudget(1_000_000)
    child = ExecutionBudget(5_000, parent=parent)
    spin = GS2VM(_compile(SPIN), name="spin")
    with child.active():
        spin.call("run")
    assert child.exhausted and not parent.exhausted
    assert parent.used == child.used - 1                # the refused instruction is not passed up
    assert parent.ops_left == 1_000_000 - parent.used


def test_charge_bills_host_work():
    budget = ExecutionBudget(100)
    assert budget.charge(60)
    assert not budget.charge(60)
    assert budget.exhausted and not budget.charge(1)


def test_coroutine_resumes_under_the_budget_active_at_resume():
    vm = GS2VM(_compile("function run() { this.a = 1; sleep(0.5); this.b = 1; }"), name="sleeper")
    first = ExecutionBudget(1_000)
    with first.active():
        gen = vm.iter_call("run")
        assert next(gen) == 0.5
    first.exhausted = True                              # the first pass is over and spent
    second = ExecutionBudget(1_000)
    with second.active():
        with pytest.raises(StopIteration):
            next(gen)
    assert vm.this.get("b") == 1
    assert second.used > 0


LONG = """
function run() { for (temp.i = 0; temp.i < 3000; temp.i++) this.n++; this.done = 1; }
"""


def test_preempting_budget_suspends_and_resumes_a_coroutine():
    from reborn_protocol.gs2 import Preempted
    vm = GS2VM(_compile(LONG), name="long")
    gen = vm.iter_call("run")
    slices = 0
    while True:
        budget = ExecutionBudget(1_000, preempt=True)
        with budget.active():
            try:
                value = next(gen)
            except StopIteration:
                break
        slices += 1
        assert isinstance(value, Preempted) and value == 0.0
        assert budget.exhausted and not budget.hard_exhausted
    assert vm.this.get("n") == 3000 and vm.this.get("done") == 1   # nothing lost across slices
    assert slices >= 5


def test_preempting_budget_gives_synchronous_frames_a_bounded_grace():
    vm = GS2VM(_compile(LONG), name="long")
    budget = ExecutionBudget(1_000, preempt=True, grace_ops=2_000)
    with budget.active():
        vm.call("run")                                    # a plain call cannot yield
    assert budget.hard_exhausted
    assert 1_000 < budget.used + budget.overrun <= 3_100
    assert vm.this.get("done") is None
    spin = GS2VM(_compile(SPIN), name="spin")
    budget = ExecutionBudget(1_000, preempt=True, grace_ops=5_000)
    with budget.active():
        spin.call("run")
    assert budget.hard_exhausted and spin.this.get("n") < 6_000
