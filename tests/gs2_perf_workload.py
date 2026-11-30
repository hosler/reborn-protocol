"""A synthetic GS2 workload for the VM's speed and its differential tests.

It has the shape of a script that keeps a walkable-floor mesh in its own code and samples it every
step: two long ``switch`` statements that return comma lists (a cell's triangle ids, a triangle's
nine plane coefficients), ``tokenize``, ``for (x : list)``, float arithmetic on string tokens,
number and string equality tests, script function calls and ``this`` member reads and writes. A
long switch compiles to one ``OP_COPY_LAST_OP; OP_TYPE_NUMBER k; OP_EQ; OP_SET_INDEX_TRUE`` group
per case, so most instructions are equality tests.

Everything is generated from a fixed seed; nothing comes from any server's scripts.
``tests/tools/gs2_vm_bench.py`` times it; ``tests/test_gs2_vm_differential.py`` pins its results.
"""


def _lcg(seed):
    x = seed
    while True:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        yield x


def source(cells=1200, tris=400, big=3000):
    rnd = _lcg(7)
    out = []
    out.append("function cellList(temp.cell) {\n  switch (temp.cell) {\n")
    for c in range(cells):
        n = 2 + next(rnd) % 6
        ids = sorted({next(rnd) % tris for _ in range(n)})
        out.append('    case %d: return "%s";\n' % (c, ",".join(str(i) for i in ids)))
    out.append('  }\n  return "";\n}\n')
    out.append("function tri(temp.index) {\n  switch (temp.index) {\n")
    for t in range(tris):
        vals = ["%.6g" % ((next(rnd) % 20000 - 10000) / 4096.0) for _ in range(9)]
        if t % 5 == 0:
            vals[8] = "0.5"
        out.append('    case %d: return "%s";\n' % (t, ",".join(vals)))
    out.append('  }\n  return "";\n}\n')
    nums = ",".join("%.4g" % ((next(rnd) % 100000) / 977.0) for _ in range(big))
    out.append('function onCreated() {\n  this.big = "%s";\n  this.px = 3.25;\n'
               '  this.py = 1.5;\n  this.acc = 0;\n  this.hits = 0;\n  this.halves = 0;\n'
               '  this.mode = "walk";\n}\n' % nums)
    out.append("""function sample(temp.x, temp.y, temp.prev) {
  temp.best = -1000;
  temp.rows = cellList(int(temp.x) + 30 * int(temp.y)).tokenize(",");
  for (temp.i : temp.rows) {
    temp.t = tri(temp.i).tokenize(",");
    if (temp.t.size() != 9) continue;
    temp.u = temp.t[0] * temp.x + temp.t[1] * temp.y + temp.t[2];
    temp.v = temp.t[3] * temp.x + temp.t[4] * temp.y + temp.t[5];
    if (temp.v < -50 || temp.u + temp.v > 50) continue;
    temp.z = temp.t[6] * temp.x + temp.t[7] * temp.y + temp.t[8];
    if (temp.z <= temp.prev + 40 && temp.z > temp.best) {
      temp.best = temp.z;
      this.hits++;
    }
    if (temp.t[8] == "0.5") this.halves++;
  }
  return {temp.best, temp.rows.size()};
}
function pick(temp.list, temp.k) {
  return temp.list[(temp.k * 7) % temp.list.size()];
}
function step() {
  temp.nums = this.big.tokenize(",");
  temp.sum = 0;
  for (temp.k = 0; temp.k < 60; temp.k++) {
    temp.sum += pick(temp.nums, temp.k + this.hits);
    if (temp.nums[temp.k] == temp.nums[temp.k + 1]) this.dups++;
  }
  for (temp.k = 0; temp.k < 6; temp.k++) {
    temp.r = sample(this.px + temp.k * 0.31, this.py + temp.k * 0.17, this.acc);
    this.acc = (this.acc + temp.r[0] * 0.01 + temp.r[1]) % 1000;
    if (this.mode == "walk") this.px = (this.px + 0.37) % 29;
    else this.py = (this.py + 0.11) % 39;
    if (this.acc > 500) this.mode = "climb";
    else this.mode = "walk";
  }
  this.py = (this.py + 0.23) % 39;
  this.sum = temp.sum;
  return this.acc;
}
""")
    return "".join(out)
