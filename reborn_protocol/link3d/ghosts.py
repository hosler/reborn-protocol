"""The ghost table and the ghost section of a data packet.

Ghost section (after the events)::

    flag any
    int4 W                      bit width of the indices in this packet
    repeat: flag 1, intW index, flag deleted,
            if not deleted: int12 class id, int14 bit length, payload
    flag 0

The first update of an index is its create and carries the whole state.
Every payload is skipped by its length whatever its class, so a class this
package does not decode is kept raw (``Ghost.raw``/``Ghost.bit_length``).

A decoded payload is read through the packet's reader window, which shares the previous-string buffer of the
prefix-compressed strings (``pstring``). A replicator payload (DynamicShapeReplicator, DynamicGrassReplicator,
DynamicGrass) is now decoded, so its strings feed that buffer for the ghosts after it in the same packet; the
raw skip it had before did not. That is right for the 5.12 layout, whose reader shares one buffer across the
packet. A payload that fails to decode leaves the table unchanged and is counted (``bad_ghost_payloads`` in
the link statistics); the next ghost is still read, the framing being the payload's declared bit length.

Modified port of the ghost handling of the third-party 3D engine
reproduction (Apache-2.0, see NOTICE at the repository root; upstream file: third-party/graal-client-repro/common/cpp/graal3dengine/src/link.cpp and third-party/graal-client-repro/common/cpp/graal3dengine/src/world.cpp).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

from .bitstream import BitReader, DecodeError
from .limits import MAX_GHOSTS
from .objects import DECODERS


@dataclass
class Ghost:
    index: int
    class_id: int
    class_name: str            # "" when the connect accept did not name the class
    state: Any = None          # decoded state, None for classes not decoded here
    raw: bytes = b""           # payload bits of the last update (unknown classes only)
    bit_length: int = 0
    updates: int = 0


@dataclass
class GhostChange:
    kind: str                  # "create", "update" or "delete"
    index: int
    ghost: Optional[Ghost]     # None for a delete
    previous: Optional[Ghost] = None   # the ghost before this change (None for a create)


class GhostTable:
    """Index -> Ghost with a hard cap of :data:`MAX_GHOSTS` entries (indices below it)."""

    def __init__(self) -> None:
        self._ghosts: Dict[int, Ghost] = {}

    def __len__(self) -> int:
        return len(self._ghosts)

    def __contains__(self, index: object) -> bool:
        return index in self._ghosts

    def __iter__(self) -> Iterator[int]:
        return iter(self._ghosts)

    def get(self, index: int) -> Optional[Ghost]:
        return self._ghosts.get(index)

    def __getitem__(self, index: int) -> Ghost:
        return self._ghosts[index]

    def items(self):
        return self._ghosts.items()

    def delete(self, index: int) -> Optional[Ghost]:
        return self._ghosts.pop(index, None)

    def has_class(self, name: str) -> bool:
        return any(g.class_name == name for g in self._ghosts.values())

    def create(self, index: int, class_id: int, class_name: str, state: Any, raw: bytes = b"",
               bit_length: int = 0) -> GhostChange:
        """Replace ``index`` with a fresh ghost (a GhostAlways event: always a create, never a merge)."""
        if not 0 <= index < MAX_GHOSTS:
            raise DecodeError("ghost index out of range")
        ghost = Ghost(index, class_id, class_name, state, raw, bit_length, 1)
        self._ghosts[index] = ghost
        return GhostChange("create", index, ghost, None)

    def apply_payload(self, index: int, class_id: int, class_name: str, r: BitReader) -> GhostChange:
        """Decode one ghost payload from ``r`` (a reader confined to the payload) and apply it.

        A decode failure raises and leaves the table unchanged.
        """
        if not 0 <= index < MAX_GHOSTS:
            raise DecodeError("ghost index out of range")
        existing = self._ghosts.get(index)
        is_create = existing is None or existing.class_name != class_name or existing.class_id != class_id
        updates = 1 if is_create or existing is None else existing.updates + 1
        bit_length = r.left()
        decoder = DECODERS.get(class_name)
        if decoder is None:
            ghost = Ghost(index, class_id, class_name, None, r.raw_bits(bit_length), bit_length, updates)
        else:
            factory, reader = decoder
            state = factory() if is_create or existing is None else existing.state.copy()
            reader(r, state)
            ghost = Ghost(index, class_id, class_name, state, b"", bit_length, updates)
        self._ghosts[index] = ghost
        return GhostChange("create" if is_create else "update", index, ghost, None if is_create else existing)


def read_ghost_section(r: BitReader, table: GhostTable, object_classes: Dict[int, str],
                       changes: List[GhostChange]) -> int:
    """Read the ghost section, applying it to ``table`` and appending to ``changes``.

    A payload that fails to decode is skipped by its length (the table keeps
    its previous state for that index) and counted in the return value. A
    section whose framing is wrong (index or length out of range, truncation)
    raises :class:`DecodeError` after the changes already applied.
    """
    bad = 0
    if not r.flag():
        return bad
    width = r.bits(4)
    while r.flag():
        index = r.bits(width)
        if index >= MAX_GHOSTS:
            raise DecodeError("ghost index out of range")
        if r.flag():
            if table.delete(index) is not None:
                changes.append(GhostChange("delete", index, None))
            continue
        class_id = r.bits(12)
        sub = r.window(r.bits(14))
        try:
            changes.append(table.apply_payload(index, class_id, object_classes.get(class_id, ""), sub))
        except DecodeError:
            bad += 1
        r.adopt(sub)
    return bad
