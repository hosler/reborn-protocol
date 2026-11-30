"""ExecutionBudget's credit fast path against the budget as it was before it (3b9bada).

charge() hands out instructions from a credit taken after a successful charge, billed to the
whole chain only when something reads or changes a counter. These tests drive the current class
and a copy of the original one-charge-at-a-time algorithm (_Reference, below) through the same
random sequences of charges (single and bulk, on any level of a child/parent chain), counter
reads, expired() calls and deadline changes, on a fake clock, and require the same return value,
the same counters and the same clock reads after every step.
"""
from __future__ import annotations

from typing import Callable, Optional

from hypothesis import given, settings, strategies as st

from reborn_protocol.gs2 import ExecutionBudget


class _Reference:
    """The original ExecutionBudget accounting (reborn_protocol/gs2/vm.py at 3b9bada)."""

    CHECK_EVERY = 64

    def __init__(self, ops: int, seconds: Optional[float] = None,
                 clock: Callable[[], float] = lambda: 0.0,
                 parent: Optional["_Reference"] = None, *, preempt: bool = False,
                 grace_ops: int = 0, grace_seconds: float = 0.0) -> None:
        self.ops_left = int(ops)
        self.clock = clock
        self.deadline = None if seconds is None else clock() + float(seconds)
        self.parent = parent
        self.preempt = bool(preempt)
        self.grace_ops = int(grace_ops)
        self.grace_seconds = float(grace_seconds)
        self.used = 0
        self.overrun = 0
        self.exhausted = False
        self.hard_exhausted = False
        self._until_check = self.CHECK_EVERY

    def charge(self, n: int = 1) -> bool:
        if self.exhausted:
            self._charge_overrun(n)
            return False
        self.used += n
        self.ops_left -= n
        if self.ops_left < 0:
            self._exhaust()
            return False
        self._until_check -= n
        if self._until_check <= 0:
            self._until_check = self.CHECK_EVERY
            if self.deadline is not None and self.clock() >= self.deadline:
                self._exhaust()
                return False
        parent = self.parent
        if parent is not None and not parent.charge(n):
            self._exhaust()
            return False
        return True

    def _exhaust(self) -> None:
        self.exhausted = True
        if not self.preempt:
            self.hard_exhausted = True

    def _charge_overrun(self, n: int) -> None:
        if self.hard_exhausted:
            return
        self.overrun += n
        if self.overrun > self.grace_ops:
            self.hard_exhausted = True
            return
        self._until_check -= n
        if self._until_check <= 0:
            self._until_check = self.CHECK_EVERY
            if (self.deadline is not None
                    and self.clock() >= self.deadline + self.grace_seconds):
                self.hard_exhausted = True

    def expired(self) -> bool:
        if not self.exhausted and self.deadline is not None and self.clock() >= self.deadline:
            self._exhaust()
        if not self.exhausted and self.parent is not None and self.parent.expired():
            self._exhaust()
        return self.exhausted


class _Clock:
    def __init__(self, step: float) -> None:
        self.now = 0.0
        self.step = step
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        self.now += self.step
        return self.now


def _state(budget):
    return (budget.used, budget.ops_left, budget.exhausted, budget.hard_exhausted,
            budget.overrun)


_LEVEL = st.integers(0, 2)
_ACTION = st.one_of(
    st.tuples(st.just("charge1"), _LEVEL, st.integers(1, 200)),     # a run of single charges
    st.tuples(st.just("charge"), _LEVEL, st.integers(0, 150)),      # one bulk charge
    st.tuples(st.just("read"), _LEVEL, st.just(0)),
    st.tuples(st.just("expired"), _LEVEL, st.just(0)),
    st.tuples(st.just("deadline"), _LEVEL, st.integers(0, 3)),
)


def _build(cls, spec, clock):
    (pops, pdead, ppre, pgrace), (cops, cdead, cpre, cgrace), (gops, gdead) = spec
    root = cls(gops, gdead, clock)
    parent = cls(pops, pdead, clock, parent=root, preempt=ppre, grace_ops=pgrace,
                 grace_seconds=0.01)
    child = cls(cops, cdead, clock, parent=parent, preempt=cpre, grace_ops=cgrace,
                grace_seconds=0.01)
    return [child, parent, root]


_DEADLINE = st.one_of(st.none(), st.floats(0.0, 0.5))
_SPEC = st.tuples(
    st.tuples(st.integers(0, 3000), _DEADLINE, st.booleans(), st.integers(0, 300)),
    st.tuples(st.integers(0, 3000), _DEADLINE, st.booleans(), st.integers(0, 300)),
    st.tuples(st.integers(0, 5000), _DEADLINE),
)


@settings(max_examples=300, deadline=None)
@given(_SPEC, st.sampled_from([0.0, 0.0007, 0.003]), st.lists(_ACTION, max_size=40))
def test_credit_matches_one_charge_at_a_time(spec, step, actions):
    new_clock, ref_clock = _Clock(step), _Clock(step)
    new = _build(ExecutionBudget, spec, new_clock)
    ref = _build(_Reference, spec, ref_clock)
    for kind, level, arg in actions:
        a, b = new[level], ref[level]
        if kind == "charge1":
            got = [a.charge() for _ in range(arg)]
            want = [b.charge() for _ in range(arg)]
        elif kind == "charge":
            got, want = a.charge(arg), b.charge(arg)
        elif kind == "read":
            got, want = _state(a), _state(b)
        elif kind == "expired":
            got, want = a.expired(), b.expired()
        else:
            value = None if arg == 0 else new_clock.now + 0.01 * arg
            a.deadline = value
            b.deadline = None if arg == 0 else ref_clock.now + 0.01 * arg
            got = want = None
        assert got == want, (kind, level, arg)
        assert new_clock.reads == ref_clock.reads, (kind, level, arg)
    assert [_state(x) for x in new] == [_state(x) for x in ref]


def test_counters_read_mid_credit_are_exact():
    parent = ExecutionBudget(1_000)
    child = ExecutionBudget(500, parent=parent)
    for _ in range(10):
        assert child.charge()
    assert child._credit > 0                  # the fast path is in use
    assert (child.used, child.ops_left, parent.used, parent.ops_left) == (10, 490, 10, 990)
    assert child._credit == 0                 # reading settled it
    for _ in range(5):
        assert child.charge()
    parent.charge(7)                          # a charge on the parent settles the child's credit
    assert (child.used, parent.used, parent.ops_left) == (15, 22, 978)
