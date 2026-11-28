"""Cross-check vectors from seihai-core (MIT OR Apache-2.0; provenance in
tests/fixtures/gs2_seihai/README.md): they decode with no unknown
opcode, run on our VM, and are built by the same compiler we wrap."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from reborn_protocol.gs2.container import parse_container
from reborn_protocol.gs2.disasm import decode
from reborn_protocol.gs2.vm import GS2VM

DIR = Path(__file__).parent / "fixtures" / "gs2_seihai"
FILES = sorted(DIR.glob("*.bytecode"))


def test_vectors_present():
    assert len(FILES) == 11
    assert not (DIR / "strings.bytecode").exists()  # refused: scrubbed term


@pytest.mark.parametrize("path", FILES, ids=[p.stem for p in FILES])
def test_no_unknown_opcodes_and_runs(path):
    data = path.read_bytes()
    instrs = decode(parse_container(data).code)
    unknown = sorted({i.opnum for i in instrs if i.op is None or i.opnum >= 200})
    assert unknown == []
    vm = GS2VM(data, name=path.name)
    vm.max_ops = 60_000
    vm.run_toplevel()
    for fname in list(vm.functions):
        vm.call(fname)


def test_shared_is_44_ops():
    instrs = decode(parse_container((DIR / "shared.bytecode").read_bytes()).code)
    assert len(instrs) == 44


def _gs2test():
    for c in (os.environ.get("GS2TEST_BIN"),
              str(Path(__file__).parent / "tools" / "gs2test"),
              shutil.which("gs2test")):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return None


@pytest.mark.skipif(_gs2test() is None, reason="gs2test compiler not built")
@pytest.mark.parametrize("path", FILES, ids=[p.stem for p in FILES])
def test_recompiles_byte_identical(path, tmp_path):
    out = tmp_path / "out.gs2bc"
    proc = subprocess.run([_gs2test(), str(path.with_suffix(".gs2")), "-o", str(out)],
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    # gs2test appends one trailing newline byte (0x0a) that the seihai copies
    # do not carry (our own gs2_baselines end in it); everything before it
    # must match exactly.
    got, want = out.read_bytes(), path.read_bytes()
    assert got == want or got == want + b"\n"
