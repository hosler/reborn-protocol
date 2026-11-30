"""Differential tests for the GS2 VM's speed work: results recorded on the VM BEFORE it was made
faster (reborn-protocol 3b9bada), pinned here as fixed values.

Each case runs a script of ours and records what a host or a script can observe: return values,
the final ``this`` members, the per-call instruction count (``_ops_used``), the per-opcode
coverage counters (``GS2VM.ops_seen``), and where an :class:`ExecutionBudget` or ``max_ops``
stops a run (ops charged, clock reads, the script's own progress counters, the sequence of
preemption points of a coroutine). A faster VM must reproduce every value exactly.

The switch cases cover the comparison rules a fused switch path has to keep (values.gs2_compare,
TScriptMachine.cpp:1430-1488 in the reference): the 1e-4 number tolerance, a string against a
number through strtofloat (a word reads -1.0, "0x10" reads 16, "nan" equals everything), an unset
value and null as Number 0.0, an array against a number by pointer, and a host object whose
member read has a side effect (each case's OP_EQ reads it again).

To re-record (only for a deliberate behaviour change, never for a speed change):
``../.venv/bin/python tests/test_gs2_vm_differential.py`` prints the current records.
"""
from __future__ import annotations

import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gs2_perf_workload import source as workload_source  # noqa: E402

from reborn_protocol.gs2 import GS2VM, GS2Host, GS2Object, ExecutionBudget, Preempted  # noqa: E402
from reborn_protocol.gs2.compiler import Gs2Compiler, find_compiler  # noqa: E402
from reborn_protocol.gs2.vm import NOT_HANDLED  # noqa: E402

_BINARY = find_compiler()
pytestmark = pytest.mark.skipif(_BINARY is None, reason="gs2test compiler not built")


def _compile(src: str) -> bytes:
    compiler = Gs2Compiler(_BINARY)
    blob = compiler.compile(src)
    assert blob is not None, compiler.last_error
    return blob


class _Counter(GS2Object):
    """A host object whose ``counter`` member counts its own reads."""

    __slots__ = ("reads",)

    def __init__(self):
        super().__init__(name="hostobj")
        self.reads = 0

    def get(self, key):
        if key.lower() == "counter":
            self.reads += 1
            return float(self.reads)
        return super().get(key)


class _Host(GS2Host):
    def __init__(self):
        self.globals = {}
        self.counter = _Counter()

    def get_globals(self):
        return self.globals

    def get_object(self, name):
        return self.counter if name == "hostobj" else None

    def call_builtin(self, vm, name, args, obj=None):
        return NOT_HANDLED


SWITCHES = """
function classify(temp.v) {
  switch (temp.v) {
    case 0: return "zero";
    case 5: return "five";
    case 7.5: return "sevenhalf";
    case "abc": return "abc";
    case 16: return "sixteen";
    case -1: return "minusone";
    case 1: return "one";
  }
  return "none";
}
function bythis() {
  switch (this.sel) { case 1: return "a"; case 2: return "b"; case 3: return "c"; }
  return "d";
}
function byglobal() {
  switch (gsel) { case 1: return "a"; case 2: return "b"; }
  return "d";
}
function byelem() {
  switch (this.arr[1]) { case 1: return "a"; case 2: return "b"; }
  return "d";
}
function byhost() {
  switch (hostobj.counter) { case 1: return "a"; case 2: return "b"; case 3: return "c"; case 4: return "e"; }
  return "d";
}
function byparam(temp.a, temp.b) {
  switch (temp.a) { case 1: temp.r = "a"; break; case 2: temp.r = "b"; break; default: temp.r = "z"; }
  switch (temp.b) { case "x": temp.r @= "x"; break; case "y": temp.r @= "y"; }
  return temp.r;
}
"""

SPIN_CASES = "".join("      case %d: this.c%d++; break;\n" % (k, k % 7) for k in range(40))
SPIN = """
function spin() {
  while (true) {
    this.n++;
    switch (this.n %% 41) {
%s    }
  }
}
""" % SPIN_CASES

#: classify() inputs: (label, value). Values a host can hand an event.
CLASSIFY_INPUTS = [
    ("0", 0.0), ("5", 5.0), ("5.00005", 5.00005), ("4.9998", 4.9998), ("7.5", 7.5),
    ("s:abc", "abc"), ("s:ABC", "ABC"), ("s:5", "5"), ("s: 5", " 5"), ("s:0x10", "0x10"),
    ("s:16abc", "16abc"), ("s:true", "true"), ("s:word", "word"), ("s:", ""),
    ("None", None), ("list", [1.0, 2.0]), ("True", True), ("s:nan", "nan"),
    ("nan", float("nan")), ("inf", float("inf")), ("obj", GS2Object(name="abc")),
    ("int", 16), ("s:1e0", "1e0"), ("-1", -1.0), ("-0.99995", -0.99995),
]


def _members(obj):
    out = {}
    for key in sorted(obj.keys()):
        value = obj.get(key)
        if isinstance(value, str) and len(value) > 64:
            value = "sha256:" + hashlib.sha256(value.encode()).hexdigest()[:16]
        out[key] = repr(value)
    return out


def _seen_delta(before):
    return {int(k): v - before.get(k, 0) for k, v in sorted(GS2VM.ops_seen.items())
            if v != before.get(k, 0)}


def record_switches():
    host = _Host()
    vm = GS2VM(_compile(SWITCHES), name="switches", host=host)
    out = {}
    before = dict(GS2VM.ops_seen)
    for label, value in CLASSIFY_INPUTS:
        out["classify " + label] = (repr(vm.call("classify", value)), vm._ops_used)
    for sel in (None, 1.0, 3.0, 2.00001, "2", 9.0):
        vm.this.set("sel", sel)
        out["bythis %r" % (sel,)] = (repr(vm.call("bythis")), vm._ops_used)
    for sel in (None, 2.0, "1"):
        host.globals["gsel"] = sel
        out["byglobal %r" % (sel,)] = (repr(vm.call("byglobal")), vm._ops_used)
    for arr in (None, [0.0, 2.0], [0.0, "1"], [5.0]):
        vm.this.set("arr", arr)
        out["byelem %r" % (arr,)] = (repr(vm.call("byelem")), vm._ops_used)
    for _ in range(3):
        out["byhost %d" % host.counter.reads] = (repr(vm.call("byhost")), vm._ops_used,
                                                 host.counter.reads)
    for a, b in ((1.0, "x"), (2.0, "Y"), (3.0, "y"), ("2", "z")):
        out["byparam %r %r" % (a, b)] = (repr(vm.call("byparam", a, b)), vm._ops_used)
    out["ops_seen"] = _seen_delta(before)
    return out


def _spin_state(vm):
    return {k: vm.this.get(k) for k in ["n"] + ["c%d" % i for i in range(7)]}


def record_budgets():
    out = {}
    blob = _compile(SPIN)
    for ops in (1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 63, 64, 65, 66, 127, 128, 129, 1000, 5003, 20011):
        vm = GS2VM(blob, name="spin")
        budget = ExecutionBudget(ops)
        with budget.active():
            vm.call("spin")
        out["ops %d" % ops] = (budget.used, budget.ops_left, budget.exhausted, vm._ops_used,
                               _spin_state(vm))
    for step in (0.0004, 0.001, 0.0037):
        reads = [0]
        now = [0.0]

        def clock():
            reads[0] += 1
            now[0] += step
            return now[0]
        vm = GS2VM(blob, name="spin")
        budget = ExecutionBudget(10_000_000, seconds=0.05, clock=clock)
        with budget.active():
            vm.call("spin")
        out["deadline %g" % step] = (budget.used, reads[0], vm._ops_used, _spin_state(vm))
    for child_ops, parent_ops in ((5000, 777), (333, 100000), (1001, 1003)):
        vm = GS2VM(blob, name="spin")
        parent = ExecutionBudget(parent_ops)
        child = ExecutionBudget(child_ops, parent=parent)
        with child.active():
            vm.call("spin")
        out["chain %d/%d" % (child_ops, parent_ops)] = (
            child.used, child.ops_left, parent.used, parent.ops_left, child.exhausted,
            parent.exhausted, _spin_state(vm))
    for max_ops in (1, 4, 5, 37, 1000, 4097):
        vm = GS2VM(blob, name="spin")
        vm.max_ops = max_ops
        vm.call("spin")
        out["max_ops %d" % max_ops] = (vm._ops_used, _spin_state(vm))
    # A preempting budget on a coroutine: where each slice suspends, and the grace path.
    for slice_ops in (7, 64, 301):
        vm = GS2VM(blob, name="spin")
        gen = vm.iter_call("spin")
        points = []
        for _ in range(12):
            budget = ExecutionBudget(slice_ops, preempt=True)
            with budget.active():
                value = next(gen)
            points.append((isinstance(value, Preempted), budget.used, budget.overrun,
                           vm.this.get("n"), vm.this.get("c3")))
        gen.close()
        out["preempt %d" % slice_ops] = points
    for grace in (0, 5, 130):
        vm = GS2VM(blob, name="spin")
        budget = ExecutionBudget(50, preempt=True, grace_ops=grace)
        with budget.active():
            vm.call("spin")
        out["grace %d" % grace] = (budget.used, budget.overrun, budget.hard_exhausted,
                                   _spin_state(vm))
    return out


def record_workload():
    vm = GS2VM(_compile(workload_source(cells=300, tris=120, big=500)), name="workload")
    before = dict(GS2VM.ops_seen)
    vm.call("onCreated")
    calls = []
    for _ in range(6):
        calls.append((repr(vm.call("step")), vm._ops_used))
    return {"calls": calls, "this": _members(vm.this), "ops_seen": _seen_delta(before)}


# Recorded on 3b9bada (before the speed work) by running this file as a script.
EXPECTED_SWITCHES = {'byelem None': ("'d'", 21),
 "byelem [0.0, '1']": ("'a'", 16),
 'byelem [0.0, 2.0]': ("'b'", 20),
 'byelem [5.0]': ("'d'", 21),
 "byglobal '1'": ("'a'", 11),
 'byglobal 2.0': ("'b'", 15),
 'byglobal None': ("'d'", 16),
 'byhost 1': ("'a'", 14, 1),
 'byhost 5': ("'d'", 27, 5),
 'byhost 9': ("'d'", 27, 9),
 "byparam '2' 'z'": ("'b'", 45),
 "byparam 1.0 'x'": ("'ax'", 46),
 "byparam 2.0 'Y'": ('None', 500000),
 "byparam 3.0 'y'": ('None', 500000),
 "bythis '2'": ("'b'", 17),
 'bythis 1.0': ("'a'", 13),
 'bythis 2.00001': ("'b'", 17),
 'bythis 3.0': ("'c'", 21),
 'bythis 9.0': ("'d'", 22),
 'bythis None': ("'d'", 22),
 'classify -0.99995': ("'abc'", 28),
 'classify -1': ("'abc'", 28),
 'classify 0': ("'zero'", 16),
 'classify 4.9998': ("'none'", 41),
 'classify 5': ("'five'", 20),
 'classify 5.00005': ("'five'", 20),
 'classify 7.5': ("'sevenhalf'", 24),
 'classify None': ("'zero'", 16),
 'classify True': ("'one'", 40),
 'classify inf': ("'none'", 41),
 'classify int': ("'sixteen'", 32),
 'classify list': ("'none'", 41),
 'classify nan': ("'zero'", 16),
 'classify obj': ("'abc'", 28),
 'classify s:': ("'zero'", 16),
 'classify s: 5': ("'five'", 20),
 'classify s:0x10': ("'sixteen'", 32),
 'classify s:16abc': ("'sixteen'", 32),
 'classify s:1e0': ("'one'", 40),
 'classify s:5': ("'five'", 20),
 'classify s:ABC': ("'abc'", 28),
 'classify s:abc': ("'abc'", 28),
 'classify s:nan': ("'zero'", 16),
 'classify s:true': ("'one'", 40),
 'classify s:word': ("'minusone'", 36),
 'ops_seen': {1: 29463,
              2: 111592,
              7: 43,
              10: 45,
              20: 58950,
              21: 108417,
              22: 111540,
              23: 45,
              30: 137908,
              32: 15,
              34: 26315,
              35: 111534,
              36: 7,
              50: 55729,
              51: 45,
              70: 111592,
              113: 26315,
              131: 4,
              180: 10,
              189: 111521}}

EXPECTED_BUDGETS = {'chain 1001/1003': (1002,
                     -1,
                     1001,
                     2,
                     True,
                     False,
                     {'c0': 2.0,
                      'c1': 3.0,
                      'c2': 3.0,
                      'c3': 2.0,
                      'c4': 2.0,
                      'c5': 2.0,
                      'c6': 2.0,
                      'n': 16.0}),
 'chain 333/100000': (334,
                      -1,
                      333,
                      99667,
                      True,
                      False,
                      {'c0': 1.0,
                       'c1': 1.0,
                       'c2': 1.0,
                       'c3': 1.0,
                       'c4': 1.0,
                       'c5': 1.0,
                       'c6': 1.0,
                       'n': 8.0}),
 'chain 5000/777': (778,
                    4222,
                    778,
                    -1,
                    True,
                    True,
                    {'c0': 1.0,
                     'c1': 2.0,
                     'c2': 2.0,
                     'c3': 2.0,
                     'c4': 2.0,
                     'c5': 2.0,
                     'c6': 2.0,
                     'n': 14.0}),
 'deadline 0.0004': (8064,
                     127,
                     8064,
                     {'c0': 11.0,
                      'c1': 11.0,
                      'c2': 11.0,
                      'c3': 11.0,
                      'c4': 11.0,
                      'c5': 10.0,
                      'c6': 10.0,
                      'n': 77.0}),
 'deadline 0.001': (3200,
                    51,
                    3200,
                    {'c0': 4.0,
                     'c1': 5.0,
                     'c2': 5.0,
                     'c3': 5.0,
                     'c4': 5.0,
                     'c5': 5.0,
                     'c6': 4.0,
                     'n': 34.0}),
 'deadline 0.0037': (896,
                     15,
                     896,
                     {'c0': 2.0,
                      'c1': 2.0,
                      'c2': 2.0,
                      'c3': 2.0,
                      'c4': 2.0,
                      'c5': 2.0,
                      'c6': 2.0,
                      'n': 15.0}),
 'grace 0': (51,
             1,
             True,
             {'c0': None,
              'c1': 1.0,
              'c2': None,
              'c3': None,
              'c4': None,
              'c5': None,
              'c6': None,
              'n': 2.0}),
 'grace 130': (51,
               131,
               True,
               {'c0': None,
                'c1': 1.0,
                'c2': 1.0,
                'c3': 1.0,
                'c4': 1.0,
                'c5': None,
                'c6': None,
                'n': 5.0}),
 'grace 5': (51,
             6,
             True,
             {'c0': None,
              'c1': 1.0,
              'c2': None,
              'c3': None,
              'c4': None,
              'c5': None,
              'c6': None,
              'n': 2.0}),
 'max_ops 1': (1,
               {'c0': None,
                'c1': None,
                'c2': None,
                'c3': None,
                'c4': None,
                'c5': None,
                'c6': None,
                'n': None}),
 'max_ops 1000': (1000,
                  {'c0': 2.0,
                   'c1': 3.0,
                   'c2': 3.0,
                   'c3': 2.0,
                   'c4': 2.0,
                   'c5': 2.0,
                   'c6': 2.0,
                   'n': 16.0}),
 'max_ops 37': (37,
                {'c0': None,
                 'c1': 1.0,
                 'c2': None,
                 'c3': None,
                 'c4': None,
                 'c5': None,
                 'c6': None,
                 'n': 1.0}),
 'max_ops 4': (4,
               {'c0': None,
                'c1': None,
                'c2': None,
                'c3': None,
                'c4': None,
                'c5': None,
                'c6': None,
                'n': None}),
 'max_ops 4097': (4097,
                  {'c0': 5.0,
                   'c1': 6.0,
                   'c2': 6.0,
                   'c3': 6.0,
                   'c4': 5.0,
                   'c5': 5.0,
                   'c6': 5.0,
                   'n': 39.0}),
 'max_ops 5': (5,
               {'c0': None,
                'c1': None,
                'c2': None,
                'c3': None,
                'c4': None,
                'c5': None,
                'c6': None,
                'n': None}),
 'ops 1': (2,
           -1,
           True,
           2,
           {'c0': None,
            'c1': None,
            'c2': None,
            'c3': None,
            'c4': None,
            'c5': None,
            'c6': None,
            'n': None}),
 'ops 1000': (1001,
              -1,
              True,
              1001,
              {'c0': 2.0,
               'c1': 3.0,
               'c2': 3.0,
               'c3': 2.0,
               'c4': 2.0,
               'c5': 2.0,
               'c6': 2.0,
               'n': 16.0}),
 'ops 127': (128,
             -1,
             True,
             128,
             {'c0': None,
              'c1': 1.0,
              'c2': 1.0,
              'c3': 1.0,
              'c4': None,
              'c5': None,
              'c6': None,
              'n': 4.0}),
 'ops 128': (129,
             -1,
             True,
             129,
             {'c0': None,
              'c1': 1.0,
              'c2': 1.0,
              'c3': 1.0,
              'c4': None,
              'c5': None,
              'c6': None,
              'n': 4.0}),
 'ops 129': (130,
             -1,
             True,
             130,
             {'c0': None,
              'c1': 1.0,
              'c2': 1.0,
              'c3': 1.0,
              'c4': None,
              'c5': None,
              'c6': None,
              'n': 4.0}),
 'ops 13': (14,
            -1,
            True,
            14,
            {'c0': None,
             'c1': None,
             'c2': None,
             'c3': None,
             'c4': None,
             'c5': None,
             'c6': None,
             'n': 1.0}),
 'ops 2': (3,
           -1,
           True,
           3,
           {'c0': None,
            'c1': None,
            'c2': None,
            'c3': None,
            'c4': None,
            'c5': None,
            'c6': None,
            'n': None}),
 'ops 20011': (20012,
               -1,
               True,
               20012,
               {'c0': 27.0,
                'c1': 28.0,
                'c2': 28.0,
                'c3': 28.0,
                'c4': 28.0,
                'c5': 24.0,
                'c6': 24.0,
                'n': 192.0}),
 'ops 3': (4,
           -1,
           True,
           4,
           {'c0': None,
            'c1': None,
            'c2': None,
            'c3': None,
            'c4': None,
            'c5': None,
            'c6': None,
            'n': None}),
 'ops 4': (5,
           -1,
           True,
           5,
           {'c0': None,
            'c1': None,
            'c2': None,
            'c3': None,
            'c4': None,
            'c5': None,
            'c6': None,
            'n': None}),
 'ops 5': (6,
           -1,
           True,
           6,
           {'c0': None,
            'c1': None,
            'c2': None,
            'c3': None,
            'c4': None,
            'c5': None,
            'c6': None,
            'n': None}),
 'ops 5003': (5004,
              -1,
              True,
              5004,
              {'c0': 7.0,
               'c1': 8.0,
               'c2': 8.0,
               'c3': 8.0,
               'c4': 8.0,
               'c5': 6.0,
               'c6': 6.0,
               'n': 53.0}),
 'ops 6': (7,
           -1,
           True,
           7,
           {'c0': None,
            'c1': None,
            'c2': None,
            'c3': None,
            'c4': None,
            'c5': None,
            'c6': None,
            'n': None}),
 'ops 63': (64,
            -1,
            True,
            64,
            {'c0': None,
             'c1': 1.0,
             'c2': None,
             'c3': None,
             'c4': None,
             'c5': None,
             'c6': None,
             'n': 2.0}),
 'ops 64': (65,
            -1,
            True,
            65,
            {'c0': None,
             'c1': 1.0,
             'c2': None,
             'c3': None,
             'c4': None,
             'c5': None,
             'c6': None,
             'n': 2.0}),
 'ops 65': (66,
            -1,
            True,
            66,
            {'c0': None,
             'c1': 1.0,
             'c2': None,
             'c3': None,
             'c4': None,
             'c5': None,
             'c6': None,
             'n': 2.0}),
 'ops 66': (67,
            -1,
            True,
            67,
            {'c0': None,
             'c1': 1.0,
             'c2': None,
             'c3': None,
             'c4': None,
             'c5': None,
             'c6': None,
             'n': 2.0}),
 'ops 7': (8,
           -1,
           True,
           8,
           {'c0': None,
            'c1': None,
            'c2': None,
            'c3': None,
            'c4': None,
            'c5': None,
            'c6': None,
            'n': None}),
 'ops 8': (9,
           -1,
           True,
           9,
           {'c0': None,
            'c1': None,
            'c2': None,
            'c3': None,
            'c4': None,
            'c5': None,
            'c6': None,
            'n': None}),
 'ops 9': (10,
           -1,
           True,
           10,
           {'c0': None,
            'c1': None,
            'c2': None,
            'c3': None,
            'c4': None,
            'c5': None,
            'c6': None,
            'n': None}),
 'preempt 301': [(True, 302, 0, 7.0, 1.0),
                 (True, 302, 0, 12.0, 2.0),
                 (True, 302, 0, 15.0, 2.0),
                 (True, 302, 0, 19.0, 3.0),
                 (True, 302, 0, 21.0, 3.0),
                 (True, 302, 0, 24.0, 3.0),
                 (True, 302, 0, 26.0, 4.0),
                 (True, 302, 0, 28.0, 4.0),
                 (True, 302, 0, 30.0, 4.0),
                 (True, 302, 0, 32.0, 5.0),
                 (True, 302, 0, 34.0, 5.0),
                 (True, 302, 0, 36.0, 5.0)],
 'preempt 64': [(True, 65, 0, 2.0, None),
                (True, 65, 0, 4.0, 1.0),
                (True, 65, 0, 5.0, 1.0),
                (True, 65, 0, 6.0, 1.0),
                (True, 65, 0, 8.0, 1.0),
                (True, 65, 0, 9.0, 1.0),
                (True, 65, 0, 10.0, 1.0),
                (True, 65, 0, 11.0, 2.0),
                (True, 65, 0, 11.0, 2.0),
                (True, 65, 0, 12.0, 2.0),
                (True, 65, 0, 13.0, 2.0),
                (True, 65, 0, 14.0, 2.0)],
 'preempt 7': [(True, 8, 0, None, None),
               (True, 8, 0, 1.0, None),
               (True, 8, 0, 1.0, None),
               (True, 8, 0, 1.0, None),
               (True, 8, 0, 1.0, None),
               (True, 8, 0, 1.0, None),
               (True, 8, 0, 2.0, None),
               (True, 8, 0, 2.0, None),
               (True, 8, 0, 2.0, None),
               (True, 8, 0, 2.0, None),
               (True, 8, 0, 2.0, None),
               (True, 8, 0, 3.0, None)]}

EXPECTED_WORKLOAD = {'calls': [('30.193506325700003', 15180),
           ('64.45321863270001', 13202),
           ('96.73844048594003', 14186),
           ('126.81571677270003', 13888),
           ('154.73480978482', 12936),
           ('185.69903176491997', 15934)],
 'ops_seen': {1: 662,
              2: 6863,
              3: 95,
              4: 1303,
              6: 527,
              7: 534,
              9: 893,
              10: 534,
              20: 9769,
              21: 433,
              22: 10162,
              23: 1097,
              30: 7251,
              31: 28,
              32: 509,
              33: 5772,
              34: 137,
              35: 9635,
              36: 2613,
              37: 36,
              50: 1044,
              51: 534,
              52: 568,
              60: 2050,
              62: 1066,
              64: 438,
              70: 7350,
              71: 95,
              72: 503,
              73: 222,
              74: 91,
              85: 72,
              118: 137,
              130: 491,
              131: 2086,
              163: 131,
              180: 834,
              189: 8801},
 'this': {'acc': '185.69903176491997',
          'big': "'sha256:0bc9cb79a7ccab11'",
          'halves': '28.0',
          'hits': '49.0',
          'mode': "'walk'",
          'px': '16.569999999999986',
          'py': '2.88',
          'sum': '2730.8290000000006'}}


def test_switch_comparisons_match_the_recording():
    assert record_switches() == EXPECTED_SWITCHES


def test_budget_and_cap_stop_points_match_the_recording():
    assert record_budgets() == EXPECTED_BUDGETS


def test_workload_matches_the_recording():
    assert record_workload() == EXPECTED_WORKLOAD


if __name__ == "__main__":
    import pprint
    for name, fn in (("EXPECTED_SWITCHES", record_switches), ("EXPECTED_BUDGETS", record_budgets),
                     ("EXPECTED_WORKLOAD", record_workload)):
        print("%s = %s\n" % (name, pprint.pformat(fn(), width=100, sort_dicts=True)))
