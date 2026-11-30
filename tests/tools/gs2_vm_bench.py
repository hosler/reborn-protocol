"""Time the GS2 VM on the synthetic floor-sampler workload (tests/gs2_perf_workload.py).

    ../.venv/bin/python tests/tools/gs2_vm_bench.py [--calls 200] [--profile out.prof]

Prints the median, p95 and max wall and CPU time of one ``step()`` call (about 40 000
instructions, three quarters of them switch-case equality tests). Needs the gs2test compiler
(tests/tools/build_gs2test.sh).
"""
import argparse
import cProfile
import os
import pstats
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from gs2_perf_workload import source  # noqa: E402

from reborn_protocol.gs2 import GS2VM  # noqa: E402
from reborn_protocol.gs2.compiler import Gs2Compiler  # noqa: E402


def _quantile(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--profile", help="write a cProfile dump here and print the top entries")
    a = ap.parse_args()
    compiler = Gs2Compiler()
    blob = compiler.compile(source())
    if blob is None:
        sys.exit("compile failed: %s" % compiler.last_error)
    vm = GS2VM(blob, name="bench")
    vm.call("onCreated")
    walls, cpus, ops = [], [], []
    prof = cProfile.Profile() if a.profile else None
    if prof:
        prof.enable()
    result = None
    for _ in range(a.calls):
        w0, c0 = time.perf_counter(), time.process_time()
        result = vm.call("step")
        w1, c1 = time.perf_counter(), time.process_time()
        walls.append((w1 - w0) * 1000)
        cpus.append((c1 - c0) * 1000)
        ops.append(vm._ops_used)
    if prof:
        prof.disable()
    print("result %r hits %r halves %r ops/call %d" % (
        result, vm.this.get("hits"), vm.this.get("halves"), statistics.median(ops)))
    for label, xs in (("wall", walls), ("cpu", cpus)):
        print("%s ms per call: median %.3f p95 %.3f max %.3f" % (
            label, statistics.median(xs), _quantile(xs, 0.95), max(xs)))
    if prof:
        prof.dump_stats(a.profile)
        pstats.Stats(prof).sort_stats("tottime").print_stats(15)


if __name__ == "__main__":
    main()
