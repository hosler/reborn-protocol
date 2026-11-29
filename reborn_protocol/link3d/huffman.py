"""Torque's string Huffman coder: the character frequency table and its tree.

The frequency table is stock Torque's, as published in the MIT-licensed
Torque3D source (``Engine/source/core/stream/bitStream.cpp``) and reproduced
byte for byte in the third-party analysis notes' ``tbits.py`` and the 3D engine
reproduction's ``torque3d/huffman.cpp`` (the two copies agree). The tree is built
the way that source builds it (same pairing and tie order), so the codes
match the real client bit for bit.

    Copyright (c) 2012 GarageGames, LLC. MIT licence, full text in
    NOTICE at the repository root; copied from third-party/graal-client-repro/common/cpp/third_party/torque3d/huffman.cpp.

Leaves are ``-(symbol + 1)``; node 0 is the root (a copy of the last node
made); bit 0 selects ``nodes[i][1]``, bit 1 selects ``nodes[i][2]``.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

FREQS: Tuple[int, ...] = (
    0, 0, 0, 0, 0, 0, 0, 0, 0, 329, 21, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2809, 68, 0, 27, 0, 58, 3, 62, 4, 7, 0, 0, 15, 65, 554, 3,
    394, 404, 189, 117, 30, 51, 27, 15, 34, 32, 80, 1, 142, 3, 142, 39,
    0, 144, 125, 44, 122, 275, 70, 135, 61, 127, 8, 12, 113, 246, 122, 36,
    185, 1, 149, 309, 335, 12, 11, 14, 54, 151, 0, 0, 2, 0, 0, 211,
    0, 2090, 344, 736, 993, 2872, 701, 605, 646, 1552, 328, 305, 1240, 735, 1533, 1713,
    562, 3, 1775, 1149, 1469, 979, 407, 553, 59, 279, 31, 0, 0, 0, 68, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
)
assert len(FREQS) == 256


def _build() -> Tuple[List[List[int]], Dict[int, Tuple[int, int]]]:
    leaf_pop = [f + 1 for f in FREQS]
    nodes: List[List[int]] = [[0, 0, 0]]  # [population, child0, child1]
    wraps: List[Tuple[bool, int]] = [(True, i) for i in range(256)]

    def pop(w: Tuple[bool, int]) -> int:
        return leaf_pop[w[1]] if w[0] else nodes[w[1]][0]

    def ref(w: Tuple[bool, int]) -> int:
        return -(w[1] + 1) if w[0] else w[1]

    while len(wraps) != 1:
        m1, m2, i1, i2 = 0xFFFFFFFE, 0xFFFFFFFF, -1, -1
        for i, w in enumerate(wraps):
            p = pop(w)
            if p < m1:
                m2, i2, m1, i1 = m1, i1, p, i
            elif p < m2:
                m2, i2 = p, i
        nodes.append([pop(wraps[i1]) + pop(wraps[i2]), ref(wraps[i1]), ref(wraps[i2])])
        lo, hi = min(i1, i2), max(i1, i2)
        wraps[lo] = (False, len(nodes) - 1)
        if i2 != len(wraps) - 1:
            wraps[hi] = wraps[-1]
        wraps.pop()
    nodes[0] = list(nodes[wraps[0][1]])

    codes: Dict[int, Tuple[int, int]] = {}

    def gen(i: int, value: int, n: int) -> None:
        # Iterative walk would do; depth is bounded by the 256 leaves.
        if i < 0:
            codes[-(i + 1)] = (value, n)
            return
        gen(nodes[i][1], value, n + 1)
        gen(nodes[i][2], value | (1 << n), n + 1)

    gen(0, 0, 0)
    return nodes, codes


# CODES[symbol] = (value, bit count); the first bit on the wire is the low bit.
NODES, CODES = _build()
