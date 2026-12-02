"""The server's ghost manager for one link.

A ghost is an object the client mirrors, addressed by an index (0 to 4095). Each slot is in one of
these states and the manager moves it only on packet notifications, never on a guess:

* ``need create``  not yet sent, or its packet was reported lost: the next packet writes the whole
  state (a create) and clears the dirty mask;
* ``create sent``  in flight: no update goes out until the create is reported delivered;
* ``created``      the client has it; ``mark`` ORs sections into the dirty mask and a packet
  writes just those sections (an update). A lost update ORs its mask back in;
* ``kill``         the object was removed: a delete goes out (only when the client may have the
  ghost), and the index returns to the free list only when that delete is reported delivered. A
  slot whose create was lost and which was removed meanwhile is freed at once.

Per packet the ghost section holds deletes, then creates, then updates (each by index), as many as
fit a byte budget (the whole datagram, 400 bytes by default; a lone first entry may pass it but
never :data:`~.limits.MAX_SERVER_DATAGRAM_BYTES`), and every entry's payload stays under 16384
bits (an oversize payload is skipped and counted: a real client crashes on a wrapped length).
At most 4096 ghosts exist at once; a ``add`` beyond that is refused and counted.

Modified port of the ghost bookkeeping of ``g3dmini.py`` (Apache-2.0, see NOTICE at the
repository root; upstream file: third-party/Graal_analysis/graal3d/examples/g3dmini/g3dmini.py).
"""
from __future__ import annotations

from typing import Any, Dict, Hashable, Iterable, List, Optional, Set, Tuple

from .bitstream import BitWriter
from .limits import MAX_GHOSTS, MAX_SERVER_DATAGRAM_BYTES, MAX_WRITE_BITS

DEFAULT_BUDGET_BYTES = 400
ALL_SECTIONS = 0xFFFFFFFF


class Slot:
    __slots__ = ("index", "key", "obj", "need_create", "create_in_flight", "created", "dirty", "kill",
                 "delete_in_flight")

    def __init__(self, index: int, key: Hashable, obj: Any) -> None:
        self.index = index
        self.key = key
        self.obj = obj                    # has class_name, full_mask() and write(w, mask)
        self.need_create = True
        self.create_in_flight = False
        self.created = False              # the client has acknowledged the create
        self.dirty = 0
        self.kill = False
        self.delete_in_flight = False


class GhostManager:
    def __init__(self, class_ids: Dict[str, int], capacity: int = MAX_GHOSTS,
                 budget_bytes: int = DEFAULT_BUDGET_BYTES) -> None:
        if not 1 <= capacity <= MAX_GHOSTS:
            raise ValueError("capacity must be 1 to %d" % MAX_GHOSTS)
        self._class_ids = dict(class_ids)
        self.capacity = capacity
        self.budget_bits = budget_bytes * 8
        self._slots: Dict[int, Slot] = {}
        self._by_key: Dict[Hashable, Slot] = {}
        self._free: List[int] = list(range(capacity - 1, -1, -1))
        self._creates: Set[int] = set()
        self._updates: Set[int] = set()
        self._deletes: Set[int] = set()
        self._notes: Dict[int, List[Tuple[str, Slot, int]]] = {}
        self.refused = 0            # adds refused because the table was full
        self.oversize = 0           # payloads skipped for being 16384 bits or more
        self.write_errors = 0       # writers that raised (the ghost is dropped, never marked delivered)
        self.unknown_class = 0      # adds refused because the class has no id in our table

    # -- the host's side ------------------------------------------------------

    def __len__(self) -> int:
        return len(self._by_key)

    def slots_in_use(self) -> int:
        """Alive plus dying slots (indices not yet back on the free list)."""
        return len(self._slots)

    def add(self, key: Hashable, obj: Any) -> Optional[int]:
        """Ghost ``obj`` under ``key``; returns its index, or ``None`` when refused."""
        s = self._by_key.get(key)
        if s is not None:
            return s.index
        if obj.class_name not in self._class_ids:
            self.unknown_class += 1
            return None
        if not self._free:
            self.refused += 1
            return None
        s = Slot(self._free.pop(), key, obj)
        self._slots[s.index] = s
        self._by_key[key] = s
        self._refresh(s)
        return s.index

    def remove(self, key: Hashable) -> None:
        s = self._by_key.pop(key, None)
        if s is None:
            return
        s.kill = True
        s.dirty = 0
        self._after_change(s)

    def mark(self, key: Hashable, mask: int) -> None:
        s = self._by_key.get(key)
        if s is not None and mask:
            s.dirty |= mask
            self._refresh(s)

    def index_of(self, key: Hashable) -> Optional[int]:
        s = self._by_key.get(key)
        return s.index if s is not None else None

    def is_created(self, key: Hashable) -> bool:
        s = self._by_key.get(key)
        return s is not None and s.created

    def classes_created(self, class_names: Iterable[str]) -> bool:
        """True when every live ghost of the given classes has an acknowledged create."""
        names = set(class_names)
        return all(s.created for s in self._by_key.values() if s.obj.class_name in names)

    @property
    def creates_waiting(self) -> int:
        return len(self._creates)

    @property
    def updates_waiting(self) -> int:
        return len(self._updates)

    @property
    def deletes_waiting(self) -> int:
        return len(self._deletes)

    def set_budget_bytes(self, budget_bytes: int) -> None:
        """The byte budget the next datagrams work to (the hard datagram cap is unchanged)."""
        self.budget_bits = max(1, min(int(budget_bytes), MAX_SERVER_DATAGRAM_BYTES)) * 8

    def pending(self) -> bool:
        return bool(self._creates or self._updates or self._deletes)

    # -- writing --------------------------------------------------------------

    def write(self, w: BitWriter, seq: int) -> None:
        """Append the ghost section to ``w`` for the data packet numbered ``seq``."""
        picked: List[Tuple[str, Slot, int, BitWriter]] = []
        bits = w.pos + 1 + 4 + 1
        hard = MAX_SERVER_DATAGRAM_BYTES * 8
        stop = False
        for kind, group in (("delete", self._deletes), ("create", self._creates), ("update", self._updates)):
            for index in sorted(group):
                s = self._slots[index]
                body = BitWriter()
                mask = 0
                if kind != "delete":
                    mask = s.obj.full_mask() if kind == "create" else s.dirty
                    try:
                        s.obj.write(body, mask)
                    except Exception:  # a writer bug or bad spec: counted, never escapes, never delivered
                        self.write_errors += 1
                        self._drop_unwritable(s, kind)
                        continue
                    if body.pos > MAX_WRITE_BITS:
                        self.oversize += 1
                        self._drop_unwritable(s, kind)
                        continue
                size = 2 + 12 + (0 if kind == "delete" else 26 + body.pos)
                if size > hard - 400:  # can never fit a datagram, whatever else the packet holds
                    self.oversize += 1
                    if kind != "delete":
                        self._drop_unwritable(s, kind)
                    continue
                if bits + size > hard or (picked and bits + size > self.budget_bits):
                    stop = True
                    break
                picked.append((kind, s, mask, body))
                bits += size
            if stop:
                break
        if not w.flag(bool(picked)):
            return
        width = max(1, max(s.index for _, s, _, _ in picked).bit_length())
        w.bits(width, 4)
        note: List[Tuple[str, Slot, int]] = []
        for kind, s, mask, body in picked:
            w.flag(True)
            w.bits(s.index, width)
            if w.flag(kind == "delete"):
                s.delete_in_flight = True
                note.append(("delete", s, 0))
            else:
                w.bits(self._class_ids[s.obj.class_name], 12)
                w.bits(body.pos, 14)
                w.append(body)
                if kind == "create":
                    s.need_create = False
                    s.create_in_flight = True
                    s.dirty = 0
                    note.append(("create", s, 0))
                else:
                    s.dirty = 0
                    note.append(("update", s, mask))
            self._refresh(s)
        w.flag(False)
        self._notes[seq] = note

    def _drop_unwritable(self, s: Slot, kind: str) -> None:
        # A create that cannot be written would block the table forever: give the slot up.
        if kind == "create":
            self.remove(s.key)
        else:
            s.dirty = 0
            self._refresh(s)

    # -- notifications --------------------------------------------------------

    def notify(self, seq: int, delivered: bool) -> None:
        """The packet ``seq`` was reported delivered or lost."""
        for kind, s, mask in self._notes.pop(seq, ()):
            if kind == "create":
                s.create_in_flight = False
                if delivered:
                    s.created = True
                elif not s.kill:
                    s.need_create = True
            elif kind == "update":
                if not delivered and not s.kill:
                    s.dirty |= mask
            else:  # delete
                s.delete_in_flight = False
                if delivered:
                    self._free_slot(s)
                    continue
            self._after_change(s)

    # -- internals ------------------------------------------------------------

    def _after_change(self, s: Slot) -> None:
        if s.kill and not s.created and not s.create_in_flight and not s.delete_in_flight:
            self._free_slot(s)  # the client cannot have it: no delete needed
        else:
            self._refresh(s)

    def _free_slot(self, s: Slot) -> None:
        if self._slots.get(s.index) is s:
            del self._slots[s.index]
            self._free.append(s.index)
        self._creates.discard(s.index)
        self._updates.discard(s.index)
        self._deletes.discard(s.index)

    def _refresh(self, s: Slot) -> None:
        i = s.index
        if self._slots.get(i) is not s:
            return
        (self._creates.add if (s.need_create and not s.kill) else self._creates.discard)(i)
        (self._updates.add if (s.created and s.dirty and not s.kill) else self._updates.discard)(i)
        wants_delete = s.kill and (s.created or s.create_in_flight) and not s.delete_in_flight
        (self._deletes.add if wants_delete else self._deletes.discard)(i)
