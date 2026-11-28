"""Integer conversion of non-finite / out-of-range VM numbers.

Reference (FourPlay/quattroplay/src):
  * static_cast<int> on x86-64 (cvttsd2si) yields INT_MIN for NaN, +-inf and
    anything outside int32 -- to_int32 (values.py), same cast as the bitwise
    ops, TScriptMachine.cpp:3098-3111 and OP_CHAR :3341-3349.
  * floorScriptIndex, TScriptMachine.cpp:60-67: adjusted = v + 0.0001,
    static_cast<int>, then -1 when adjusted < 0 and inexact.
  * format %d/%i/%c use it signed, %u/%x/%X unsigned:
    TScriptMachine_FormatParameters.cpp:7-32, TString.cpp:491-564.
  * OP_FOREACH reads its index through it, TScriptMachine.cpp:3561-3562.
"""
import math

import pytest

from reborn_protocol.gs2.values import floor_script_index, to_int32
from reborn_protocol.gs2.vm import printf_format

INT_MIN = -0x80000000
INF = math.inf


@pytest.mark.parametrize("v", [INF, -INF, math.nan, 2.0 ** 31, -2.0 ** 31 - 1.0, 1e300])
def test_to_int32_out_of_range_is_int_min(v):
    assert to_int32(v) == INT_MIN


@pytest.mark.parametrize("v,want", [(2.9, 2), (-2.9, -2), (2.0 ** 31 - 1, 2 ** 31 - 1), (-2.0 ** 31, INT_MIN)])
def test_to_int32_in_range_truncates(v, want):
    assert to_int32(v) == want


@pytest.mark.parametrize("v,want", [
    (2.99999, 3), (-2.5, -3), (2.5, 2), (0.0, 0),
    (INF, INT_MIN), (math.nan, INT_MIN), (1e300, INT_MIN),
    # adjusted < 0 and the cast (INT_MIN) is inexact -> decrement wraps
    (-INF, 2 ** 31 - 1),
])
def test_floor_script_index(v, want):
    assert floor_script_index(v) == want


def test_format_integers_do_not_raise_and_floor():
    assert printf_format("%d", [INF]) == str(INT_MIN)
    assert printf_format("%d", [math.nan]) == str(INT_MIN)
    assert printf_format("%i", [-2.5]) == "-3"          # floor, not trunc
    assert printf_format("%d", [2.99999]) == "3"
    assert printf_format("%x", [-1.0]) == "ffffffff"    # unsigned reinterpret
    assert printf_format("%u", [-1.0]) == "4294967295"
    assert printf_format("%x", [INF]) == "80000000"
    assert printf_format("%c", [65.0]) == "A"
    assert printf_format("%c", [math.nan]) == "\x00"    # INT_MIN low byte


def test_foreach_nonfinite_index_ends_loop():
    from reborn_protocol.gs2.vm import GS2VM, _Frame
    from reborn_protocol.gs2.container import GS2Container
    from reborn_protocol.gs2.disasm import Instruction, Operand
    vm = GS2VM(GS2Container())
    for idx in (INF, -INF, math.nan):
        frame = _Frame(0, [])
        frame.stack.extend(["v", [1.0, 2.0], idx])
        # operand = jump target taken when the loop is done
        instr = Instruction(0, 0, 0, Operand("jump", 0xF3, "i8", 7))
        assert vm._op_foreach(frame, instr) == 7, idx


# --- int(), array indexing and array construction (reference int32) ---------
# floorScriptIndex returns int32 (TScriptMachine.cpp:60-67); the decompiled
# static_cast<int> is the binary's cvttsd2si, so NaN/+inf/>=2**31 -> INT_MIN
# and -inf -> INT_MIN - 1 wrapping to INT_MAX.

def _run(op, *vals):
    from reborn_protocol.gs2.vm import GS2VM, _Frame
    from reborn_protocol.gs2.container import GS2Container
    vm = GS2VM(GS2Container())
    frame = _Frame(0, [])
    frame.stack.extend(vals)
    getattr(vm, op)(frame, None)
    return frame.stack.pop()


@pytest.mark.parametrize("v,want", [
    (INF, INT_MIN), (math.nan, INT_MIN), (3e9, INT_MIN), (-INF, 2 ** 31 - 1),
    (-2.5, -3), (2.99999, 3),
])
def test_op_int_is_int32_floor_script_index(v, want):
    """OP_INT, TScriptMachine.cpp:3221-3225."""
    assert _run("_op_int", v) == float(want)


@pytest.mark.parametrize("idx", [INF, -INF, math.nan, -1.0, 1e300])
def test_array_read_with_nonfinite_or_negative_index_reads_nothing(idx):
    """getArrayCell, TScriptMachine.cpp:1880-1927, hands the int32 index to
    the decompiled variable class's getArrayCellFloat/String/Object (its
    .cpp in FourPlay src, :1753-1774 and :3342-3349), which return 0 / "" / null unless 0 <= index < size.
    Before this rule, inf/NaN read cell 0."""
    assert _run("_op_array", [5.0, 6.0], idx) is None


@pytest.mark.parametrize("idx", [INF, -INF, math.nan, -1.0])
def test_array_write_with_nonfinite_index_writes_nothing(idx):
    """setArrayCellFloat bounds check, the variable class .cpp :3352-3356."""
    from reborn_protocol.gs2.vm import GS2VM, _Frame
    from reborn_protocol.gs2.container import GS2Container
    vm = GS2VM(GS2Container())
    arr = [5.0, 6.0]
    frame = _Frame(0, [])
    frame.stack.extend([arr, idx, 9.0])
    vm._op_array_assign(frame, None)
    assert arr == [5.0, 6.0]


@pytest.mark.parametrize("size,want", [
    (INF, 0), (math.nan, 0), (1e300, 0), (-1.0, 0),
    (-INF, 10000),   # INT_MAX, clamped to the 10000 cap
    (3.0, 3),
])
def test_new_array_size_follows_reference_clamp(size, want):
    """initArray, TScriptMachine.cpp:1400-1410: floor(v + 0.0001) as int32,
    then clamped into [0, 10000]; the allocation stays bounded."""
    assert len(_run("_op_array_new", size)) == want


# --- script-sized allocations stay bounded ----------------------------------

@pytest.mark.parametrize("j", [-INF, -1e10, 1e9, 2.0, -1.0, math.nan])
def test_multidim_write_out_of_range_is_noop(j):
    """`a[0, j] = v` outside the row writes nothing and allocates nothing.
    The reference cell setters bounds-check and return (variable class
    .cpp :3352-3356); setArrayCell2 is TScriptMachine.cpp:2040-2112.
    Before this fix -inf / -1e10 (INT_MAX) or 1e9 grew the row to 2**31 /
    10**9 cells."""
    from reborn_protocol.gs2.vm import GS2VM, _Frame
    from reborn_protocol.gs2.container import GS2Container
    vm = GS2VM(GS2Container())
    arr = [[1.0, 2.0]]
    frame = _Frame(0, [])
    frame.stack.extend([arr, 0.0, j, 9.0])
    vm._op_array_multidim_assign(frame, None)
    assert arr == [[1.0, 2.0]]


@pytest.mark.parametrize("i", [-INF, 1e9, 1.0])
def test_multidim_write_row_out_of_range_is_noop(i):
    from reborn_protocol.gs2.vm import GS2VM, _Frame
    from reborn_protocol.gs2.container import GS2Container
    vm = GS2VM(GS2Container())
    arr = [[1.0, 2.0]]
    frame = _Frame(0, [])
    frame.stack.extend([arr, i, 0.0, 9.0])
    vm._op_array_multidim_assign(frame, None)
    assert arr == [[1.0, 2.0]]


def test_multidim_new_total_cells_capped():
    """expandArray (TScriptMachine.cpp:1637-1661, unsorted.cpp:211-241) has
    no total cap; ours shrinks the per-leaf size so one expansion adds at
    most MAX_ARRAY_INDEX cells (deliberate divergence)."""
    from reborn_protocol.gs2.vm import GS2VM, MAX_ARRAY_INDEX, _Frame
    from reborn_protocol.gs2.container import GS2Container
    vm = GS2VM(GS2Container())
    frame = _Frame(0, [])
    frame.stack.append(10000.0)
    vm._op_array_new(frame, None)            # new[10000]
    frame.stack.append(10000.0)
    vm._op_array_new_multidim(frame, None)   # [10000]
    frame.stack.append(10000.0)
    vm._op_array_new_multidim(frame, None)   # [10000]
    arr = frame.stack[-1]
    assert len(arr) == 10000
    total = sum(len(row) for row in arr)
    assert total <= MAX_ARRAY_INDEX
    # small shapes are unchanged
    frame.stack[:] = []
    frame.stack.append(2.0)
    vm._op_array_new(frame, None)
    frame.stack.append(3.0)
    vm._op_array_new_multidim(frame, None)
    assert frame.stack[-1] == [[0.0] * 3, [0.0] * 3]


def test_multidim_new_on_self_containing_list_terminates():
    from reborn_protocol.gs2.vm import GS2VM, _Frame
    from reborn_protocol.gs2.container import GS2Container
    vm = GS2VM(GS2Container())
    arr = [0.0]
    arr.append(arr)
    frame = _Frame(0, [])
    frame.stack.extend([arr, 2.0])
    vm._op_array_new_multidim(frame, None)
    assert arr[0] == [0.0, 0.0] and arr[1] is arr


def test_format_width_and_precision_clamped_to_120():
    """TString.cpp:449-454 (width) and :470-476 (precision) clamp at 120."""
    assert len(printf_format("%999999999d", [1.0])) == 120
    assert printf_format("%-999999s|", ["a"]) == "a" + " " * 119 + "|"
    assert printf_format("%.999999f", [1.0]) == "1." + "0" * 120
    assert printf_format("%5d", [3.0]) == "    3"
