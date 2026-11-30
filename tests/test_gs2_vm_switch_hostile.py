"""Hand-assembled, malformed switch-case groups: the fused switch step (GS2VM._switch_table /
_run_switch) must behave exactly like the one-opcode-at-a-time VM of 3b9bada, including for
bytecode the real compiler never emits (a float-string operand record attached to any opcode, an
operand of the wrong type, a tested value the comparison cannot handle).

Expected values (return value, instructions counted, per-op error count, per-opcode coverage)
were recorded on 3b9bada by ``PYTHONPATH=<export of 3b9bada> python tests/test_gs2_vm_switch_hostile.py``;
the shape of a case group is GS2CompilerVisitor's switch emitter (OP_COPY_LAST_OP; OP_TYPE_NUMBER |
OP_TYPE_STRING; OP_EQ; OP_SET_INDEX_TRUE target), and the per-op error rule is the dispatch
loop's try/except in GS2VM._execute (a failing opcode is counted and the script goes on).
To re-record (never for a speed change): run the file directly and paste the printed dict.
"""
from __future__ import annotations

import json
import os
import random
import sys

import pytest

from reborn_protocol.gs2 import GS2VM, GS2Object
from reborn_protocol.gs2.container import FunctionEntry, GS2Container
from reborn_protocol.gs2.opcodes import Op


def _i8(v): return bytes([0xF3, v & 255])
def _f6(t): return b"\xF6" + t.encode() + b"\0"
def _u8(v): return bytes([0xF0, v])
def _op(o, operand=b""): return bytes([int(o)]) + operand


def _group(kind_op, operand, target):
    return (_op(Op.OP_COPY_LAST_OP) + _op(kind_op, operand) + _op(Op.OP_EQ)
            + _op(Op.OP_SET_INDEX_TRUE, target))


def _tail():
    return _op(Op.OP_TYPE_NUMBER, _i8(9)) + _op(Op.OP_INDEX_DEC)


def _run(code, strs, member=None, max_ops=None):
    GS2VM.ops_seen = {}
    c = GS2Container(functions=[FunctionEntry("main", 0)], strings=strs, code=code)
    vm = GS2VM(c, name="h")
    vm.this.set("sentinel", 1.0)
    if member is not None:
        vm.this.set("m", member)
    if max_ops:
        vm.max_ops = max_ops
    r = vm.call("main")
    return [repr(r), vm._ops_used, vm._errors,
            {str(k): v for k, v in sorted(GS2VM.ops_seen.items())}]


_NUM5 = _op(Op.OP_TYPE_NUMBER, _i8(5))
_STR0 = _op(Op.OP_TYPE_STRING, _u8(0))
_THIS_M = _op(Op.OP_THIS) + _op(Op.OP_TYPE_VAR, _u8(1)) + _op(Op.OP_MEMBER_ACCESS)

_BADNAME = GS2Object(5)


def _cases():
    n, s = Op.OP_TYPE_NUMBER, Op.OP_TYPE_STRING
    c = {}
    c["strkey float operand"] = (_NUM5 + _group(s, _f6("1.5"), _u8(0)) + _tail(), ["a", "b"], None)
    c["strkey 1e999"] = (_NUM5 + _group(s, _f6("1e999"), _u8(0)) + _tail(), ["a"], None)
    c["number case float-string"] = (_NUM5 + _group(n, _f6("1.5"), _u8(0)) + _tail(), ["a"], None)
    c["number case nan"] = (_NUM5 + _group(n, _f6("nan"), _u8(0)) + _tail(), ["a"], None)
    c["number case 1e999"] = (_NUM5 + _group(n, _f6("1e999"), _u8(0)) + _tail(), ["a"], None)
    for lab, t in (("nan", "nan"), ("inf", "inf"), ("1e30", "1e30"), ("1e999", "1e999"),
                   ("neg", "-3")):
        c["jump " + lab] = (_NUM5 + _group(s, _u8(0), _f6(t)) + _tail(), ["a"], None)
        c["jump %s, match" % lab] = (_STR0 + _group(s, _u8(0), _f6(t)) + _tail(), ["5"], None)
    c["jump 1e999 unreachable"] = (_op(Op.OP_JMP) + _group(s, _u8(0), _f6("1e999")) + _tail(),
                                   ["a"], None)
    # a switch on a host-supplied value the fused comparison cannot take
    for lab, v in (("int huge", 10 ** 400), ("neg huge int", -10 ** 400), ("badname", _BADNAME)):
        c["%s vs string" % lab] = (_THIS_M + _group(s, _u8(0), _u8(40)) + _group(n, _i8(3), _u8(40))
                                   + _tail(), ["x", "m"], v)
        c["%s vs number" % lab] = (_THIS_M + _group(n, _i8(3), _u8(40)) + _tail(), ["x", "m"], v)
    return c


def _record(label):
    code, strs, member = _cases()[label]
    return _run(code, strs, member if label.split(" vs")[0] in ("int huge", "neg huge int", "badname") else None)


# Hostile-operand fuzz: groups with operands of random kinds, in random order.
_OPERANDS = [_u8(0), _u8(1), _u8(7), _i8(3), _f6("1.5"), _f6("1e999"), _f6("nan"), _f6("-3"),
             _f6("inf"), _f6("0"), _f6("1e30")]
_PREFIXES = [_NUM5, _STR0, _op(Op.OP_JMP)]
FUZZ_SEEDS = list(range(60))


def _fuzz_case(seed):
    rng = random.Random(seed)
    code = rng.choice(_PREFIXES)
    for _ in range(rng.randint(1, 4)):
        code += _group(rng.choice((Op.OP_TYPE_NUMBER, Op.OP_TYPE_STRING)),
                       rng.choice(_OPERANDS), rng.choice(_OPERANDS))
    code += _tail()
    return code, ["5", "b", "c"]


def _fuzz_record(seed):
    code, strs = _fuzz_case(seed)
    return _run(code, strs, None, max_ops=300)


EXPECTED = {
 "badname vs number": [
  "None",
  9,
  0,
  {
   "180": 1,
   "2": 1,
   "20": 2,
   "22": 1,
   "30": 1,
   "32": 1,
   "35": 1,
   "70": 1
  }
 ],
 "badname vs string": [
  "None",
  13,
  1,
  {
   "180": 1,
   "2": 2,
   "20": 2,
   "21": 1,
   "22": 1,
   "30": 2,
   "32": 1,
   "35": 1,
   "70": 2
  }
 ],
 "int huge vs number": [
  "None",
  9,
  2,
  {
   "180": 1,
   "2": 1,
   "20": 2,
   "22": 1,
   "30": 1,
   "32": 1,
   "35": 1,
   "70": 1
  }
 ],
 "int huge vs string": [
  "None",
  13,
  2,
  {
   "180": 1,
   "2": 2,
   "20": 2,
   "21": 1,
   "22": 1,
   "30": 2,
   "32": 1,
   "35": 1,
   "70": 2
  }
 ],
 "jump 1e30": [
  "None",
  7,
  0,
  {
   "2": 1,
   "20": 2,
   "21": 1,
   "30": 1,
   "32": 1,
   "70": 1
  }
 ],
 "jump 1e30, match": [
  "None",
  5,
  0,
  {
   "2": 1,
   "21": 2,
   "30": 1,
   "70": 1
  }
 ],
 "jump 1e999": [
  "None",
  7,
  0,
  {
   "2": 1,
   "20": 2,
   "21": 1,
   "30": 1,
   "32": 1,
   "70": 1
  }
 ],
 "jump 1e999 unreachable": [
  "None",
  7,
  0,
  {
   "10": 1,
   "2": 1,
   "20": 1,
   "21": 1,
   "30": 1,
   "32": 1,
   "70": 1
  }
 ],
 "jump 1e999, match": [
  "None",
  7,
  1,
  {
   "2": 1,
   "20": 1,
   "21": 2,
   "30": 1,
   "32": 1,
   "70": 1
  }
 ],
 "jump inf": [
  "None",
  7,
  0,
  {
   "2": 1,
   "20": 2,
   "21": 1,
   "30": 1,
   "32": 1,
   "70": 1
  }
 ],
 "jump inf, match": [
  "None",
  5,
  0,
  {
   "2": 1,
   "21": 2,
   "30": 1,
   "70": 1
  }
 ],
 "jump nan": [
  "None",
  7,
  0,
  {
   "2": 1,
   "20": 2,
   "21": 1,
   "30": 1,
   "32": 1,
   "70": 1
  }
 ],
 "jump nan, match": [
  "None",
  5,
  0,
  {
   "2": 1,
   "21": 2,
   "30": 1,
   "70": 1
  }
 ],
 "jump neg": [
  "None",
  7,
  0,
  {
   "2": 1,
   "20": 2,
   "21": 1,
   "30": 1,
   "32": 1,
   "70": 1
  }
 ],
 "jump neg, match": [
  "None",
  5,
  0,
  {
   "2": 1,
   "21": 2,
   "30": 1,
   "70": 1
  }
 ],
 "neg huge int vs number": [
  "None",
  9,
  2,
  {
   "180": 1,
   "2": 1,
   "20": 2,
   "22": 1,
   "30": 1,
   "32": 1,
   "35": 1,
   "70": 1
  }
 ],
 "neg huge int vs string": [
  "None",
  13,
  2,
  {
   "180": 1,
   "2": 2,
   "20": 2,
   "21": 1,
   "22": 1,
   "30": 2,
   "32": 1,
   "35": 1,
   "70": 2
  }
 ],
 "number case 1e999": [
  "None",
  7,
  0,
  {
   "2": 1,
   "20": 3,
   "30": 1,
   "32": 1,
   "70": 1
  }
 ],
 "number case float-string": [
  "None",
  7,
  0,
  {
   "2": 1,
   "20": 3,
   "30": 1,
   "32": 1,
   "70": 1
  }
 ],
 "number case nan": [
  "None",
  7,
  0,
  {
   "2": 1,
   "20": 3,
   "30": 1,
   "32": 1,
   "70": 1
  }
 ],
 "strkey 1e999": [
  "None",
  7,
  0,
  {
   "2": 1,
   "20": 2,
   "21": 1,
   "30": 1,
   "32": 1,
   "70": 1
  }
 ],
 "strkey float operand": [
  "None",
  253,
  51,
  {
   "2": 50,
   "20": 51,
   "21": 51,
   "30": 51,
   "70": 50
  }
 ]
}
EXPECTED_FUZZ = {"0": ["None", 19, 0, {"2": 4, "20": 3, "21": 3, "30": 4, "32": 1, "70": 4}], "1": ["None", 7, 0, {"2": 1, "20": 2, "21": 1, "30": 1, "32": 1, "70": 1}], "10": ["None", 300, 0, {"10": 60, "2": 60, "21": 60, "30": 60, "70": 60}], "11": ["None", 19, 0, {"2": 4, "20": 3, "21": 3, "30": 4, "32": 1, "70": 4}], "12": ["None", 15, 0, {"2": 3, "20": 2, "21": 3, "30": 3, "32": 1, "70": 3}], "13": ["None", 15, 0, {"2": 3, "20": 4, "21": 1, "30": 3, "32": 1, "70": 3}], "14": ["None", 203, 51, {"2": 50, "20": 1, "21": 51, "30": 51, "70": 50}], "15": ["None", 7, 0, {"2": 1, "20": 3, "30": 1, "32": 1, "70": 1}], "16": ["None", 5, 1, {"2": 1, "21": 2, "30": 1, "70": 1}], "17": ["None", 300, 0, {"10": 1, "2": 74, "21": 75, "30": 75, "70": 75}], "18": ["None", 7, 0, {"2": 1, "20": 2, "21": 1, "30": 1, "32": 1, "70": 1}], "19": ["None", 7, 0, {"10": 1, "2": 1, "20": 2, "30": 1, "32": 1, "70": 1}], "2": ["None", 7, 0, {"2": 1, "20": 3, "30": 1, "32": 1, "70": 1}], "20": ["None", 5, 0, {"10": 1, "2": 1, "21": 1, "30": 1, "70": 1}], "21": ["None", 19, 0, {"2": 4, "20": 4, "21": 2, "30": 4, "32": 1, "70": 4}], "22": ["None", 11, 0, {"2": 2, "20": 4, "30": 2, "32": 1, "70": 2}], "23": ["None", 7, 0, {"2": 1, "20": 2, "21": 1, "30": 1, "32": 1, "70": 1}], "24": ["None", 19, 0, {"10": 1, "2": 4, "20": 5, "30": 4, "32": 1, "70": 4}], "25": ["None", 7, 0, {"2": 1, "20": 2, "21": 1, "30": 1, "32": 1, "70": 1}], "26": ["None", 11, 0, {"10": 1, "2": 2, "20": 3, "30": 2, "32": 1, "70": 2}], "27": ["None", 300, 1, {"10": 1, "2": 148, "21": 1, "30": 1, "70": 149}], "28": ["None", 11, 0, {"2": 2, "20": 3, "21": 1, "30": 2, "32": 1, "70": 2}], "29": ["None", 253, 51, {"10": 51, "2": 50, "21": 51, "30": 51, "70": 50}], "3": ["None", 5, 1, {"2": 1, "20": 1, "21": 1, "30": 1, "70": 1}], "30": ["None", 5, 0, {"10": 1, "2": 1, "20": 1, "30": 1, "70": 1}], "31": ["None", 19, 0, {"2": 4, "20": 6, "30": 4, "32": 1, "70": 4}], "32": ["None", 300, 0, {"2": 66, "20": 68, "21": 33, "30": 67, "70": 66}], "33": ["None", 11, 0, {"10": 1, "2": 2, "20": 3, "30": 2, "32": 1, "70": 2}], "34": ["None", 300, 0, {"10": 1, "2": 74, "20": 38, "21": 37, "30": 75, "70": 75}], "35": ["None", 300, 0, {"10": 1, "2": 74, "20": 38, "21": 37, "30": 75, "70": 75}], "36": ["None", 7, 0, {"2": 1, "20": 2, "21": 1, "30": 1, "32": 1, "70": 1}], "37": ["None", 7, 0, {"10": 1, "2": 1, "20": 2, "30": 1, "32": 1, "70": 1}], "38": ["None", 13, 1, {"10": 1, "2": 3, "20": 1, "21": 2, "30": 3, "70": 3}], "39": ["None", 17, 0, {"2": 4, "20": 4, "21": 1, "30": 3, "32": 1, "70": 4}], "4": ["None", 15, 0, {"2": 3, "20": 5, "30": 3, "32": 1, "70": 3}], "40": ["None", 7, 0, {"2": 1, "20": 2, "21": 1, "30": 1, "32": 1, "70": 1}], "41": ["None", 300, 23, {"2": 69, "20": 23, "21": 70, "30": 69, "70": 69}], "42": ["None", 7, 0, {"10": 1, "2": 1, "20": 2, "30": 1, "32": 1, "70": 1}], "43": ["None", 300, 23, {"2": 69, "20": 70, "21": 23, "30": 69, "70": 69}], "44": ["None", 7, 0, {"2": 1, "20": 2, "21": 1, "30": 1, "32": 1, "70": 1}], "45": ["None", 203, 51, {"2": 50, "21": 52, "30": 51, "70": 50}], "46": ["None", 19, 0, {"2": 4, "20": 6, "30": 4, "32": 1, "70": 4}], "47": ["None", 7, 0, {"2": 1, "20": 1, "21": 2, "30": 1, "32": 1, "70": 1}], "48": ["None", 11, 0, {"10": 1, "2": 3, "20": 1, "21": 1, "30": 2, "70": 3}], "49": ["None", 15, 0, {"2": 3, "20": 3, "21": 2, "30": 3, "32": 1, "70": 3}], "5": ["None", 5, 0, {"10": 1, "2": 1, "21": 1, "30": 1, "70": 1}], "50": ["None", 15, 0, {"2": 3, "20": 1, "21": 4, "30": 3, "32": 1, "70": 3}], "51": ["None", 11, 0, {"2": 2, "20": 3, "21": 1, "30": 2, "32": 1, "70": 2}], "52": ["None", 7, 0, {"2": 1, "20": 1, "21": 2, "30": 1, "32": 1, "70": 1}], "53": ["None", 5, 0, {"10": 1, "2": 1, "21": 1, "30": 1, "70": 1}], "54": ["None", 13, 1, {"2": 3, "20": 1, "21": 3, "30": 3, "70": 3}], "55": ["None", 11, 0, {"2": 2, "20": 4, "30": 2, "32": 1, "70": 2}], "56": ["None", 5, 0, {"10": 1, "2": 1, "21": 1, "30": 1, "70": 1}], "57": ["None", 15, 0, {"2": 3, "20": 3, "21": 2, "30": 3, "32": 1, "70": 3}], "58": ["None", 11, 0, {"10": 1, "2": 2, "20": 3, "30": 2, "32": 1, "70": 2}], "59": ["None", 5, 0, {"2": 1, "20": 1, "21": 1, "30": 1, "70": 1}], "6": ["None", 253, 51, {"10": 51, "2": 50, "21": 51, "30": 51, "70": 50}], "7": ["None", 11, 0, {"2": 2, "20": 2, "21": 2, "30": 2, "32": 1, "70": 2}], "8": ["None", 15, 0, {"2": 3, "20": 4, "21": 1, "30": 3, "32": 1, "70": 3}], "9": ["None", 19, 1, {"2": 5, "20": 1, "21": 4, "30": 4, "70": 5}]}


@pytest.mark.parametrize("label", sorted(_cases()))
def test_hostile_switch_matches_recorded_head(label):
    assert _record(label) == EXPECTED[label]


def test_unreachable_bad_group_does_not_break_other_code():
    """A switch-shaped group that is never executed must not stop the script (building the
    per-instruction tables must not raise for any decodable bytecode)."""
    code = _op(Op.OP_JMP) + _group(Op.OP_TYPE_STRING, _u8(0), _f6("1e999")) + _tail()
    assert _run(code, ["a"])[1] == 7


@pytest.mark.parametrize("seed", FUZZ_SEEDS)
def test_fuzz_switch_groups_match_recorded_head(seed):
    assert _fuzz_record(seed) == EXPECTED_FUZZ[str(seed)]


def test_comparison_error_inside_fused_step_falls_back_to_ordinary_path(monkeypatch):
    """An exception from the comparison inside a fused step leaves state as if the step had not
    started: the result equals the same script on a VM whose switch handlers are overridden
    (no fusing), with the groups before the failing one done."""
    import reborn_protocol.gs2.vm as vmmod
    real = vmmod.gs2_compare

    def boom(a, b):
        if b == "x":
            raise ValueError("boom")
        return real(a, b)

    monkeypatch.setattr(vmmod, "gs2_compare", boom)
    s, n = Op.OP_TYPE_STRING, Op.OP_TYPE_NUMBER
    code = (_NUM5 + _group(n, _i8(1), _u8(40)) + _group(n, _i8(2), _u8(40))
            + _group(s, _u8(0), _u8(40)) + _group(n, _i8(5), _u8(40)) + _tail())
    fused = _run(code, ["x"])

    class Plain(GS2VM):
        def _op_copy_last_op(self, frame, instr):
            return super()._op_copy_last_op(frame, instr)

    GS2VM.ops_seen = {}
    c = GS2Container(functions=[FunctionEntry("main", 0)], strings=["x"], code=code)
    vm = Plain(c, name="h")
    vm.this.set("sentinel", 1.0)
    r = vm.call("main")
    plain = [repr(r), vm._ops_used, vm._errors,
             {str(k): v for k, v in sorted(GS2VM.ops_seen.items())}]
    assert fused[2] >= 1 and fused == plain


if __name__ == "__main__":
    out = {k: _record(k) for k in sorted(_cases())}
    fz = {str(s): _fuzz_record(s) for s in FUZZ_SEEDS}
    print("EXPECTED = " + json.dumps(out, indent=1, sort_keys=True))
    print("EXPECTED_FUZZ = " + json.dumps(fz, sort_keys=True))
