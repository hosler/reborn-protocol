"""Ghost manager: state transitions on delivered and lost notifications, ordering, budget, index reuse, caps."""
from reborn_protocol.link3d import BitReader, BitWriter
from reborn_protocol.link3d.ghostmgr import GhostManager
from reborn_protocol.link3d.server_handshake import OBJECT_IDS


class Fake:
    """A ghost payload source: writes ``size`` bits then records the mask it was asked for."""

    def __init__(self, cls="GameObject", size=16, full=0b1):
        self.class_name, self.size, self._full = cls, size, full
        self.masks = []

    def full_mask(self):
        return self._full

    def write(self, w, mask):
        self.masks.append(mask)
        w.bits(mask & 0xFFFF, 16)
        w.bits(0, max(0, self.size - 16))


class Section:
    def __init__(self, mgr, seq):
        self.w = BitWriter()
        self.w.bits(0, 24)           # stand-in for header and events already in the packet
        mgr.write(self.w, seq)

    def entries(self):
        r = BitReader(self.w.to_bytes())
        r.skip(24)
        out = []
        if not r.flag():
            return out
        width = r.bits(4)
        while r.flag():
            idx = r.bits(width)
            if r.flag():
                out.append((idx, "delete", 0))
                continue
            r.bits(12)
            n = r.bits(14)
            out.append((idx, "data", r.bits(min(n, 16))))
            r.skip(n - min(n, 16))
        return out


def mgr(**kw):
    return GhostManager(OBJECT_IDS, **kw)


def test_create_is_rearmed_by_a_lost_packet_and_confirmed_by_a_delivered_one():
    m = mgr()
    g = Fake()
    assert m.add("a", g) == 0
    assert m.pending() and not m.is_created("a")
    assert Section(m, 1).entries() == [(0, "data", 1)]
    assert not m.pending()                       # in flight: nothing more to send for it
    assert Section(m, 2).entries() == []
    m.notify(1, False)
    assert m.pending() and not m.is_created("a")
    assert Section(m, 3).entries() == [(0, "data", 1)]   # the same index, the whole state again
    m.notify(3, True)
    assert m.is_created("a") and not m.pending()


def test_updates_wait_for_the_create_and_a_lost_update_ors_its_mask_back():
    m = mgr()
    g = Fake()
    m.add("a", g)
    Section(m, 1)
    m.mark("a", 0b10)                            # marked while the create is in flight
    assert Section(m, 2).entries() == []         # no update before the create is delivered
    m.notify(1, True)
    assert m.pending()
    assert Section(m, 3).entries() == [(0, "data", 0b10)]
    m.mark("a", 0b100)
    m.notify(3, False)                           # the update was lost: its mask returns, ORed
    assert Section(m, 4).entries() == [(0, "data", 0b110)]
    m.notify(4, True)
    assert not m.pending()


def test_create_clears_the_dirty_mask_it_already_carries():
    m = mgr()
    m.add("a", Fake())
    m.mark("a", 0b1000)
    Section(m, 1)
    m.notify(1, True)
    assert not m.pending()


def test_delete_frees_the_index_only_when_delivered_and_a_lost_delete_is_resent():
    m = mgr()
    m.add("a", Fake())
    Section(m, 1)
    m.notify(1, True)
    m.remove("a")
    assert m.add("b", Fake()) == 1               # index 0 is still held by the dying ghost
    assert Section(m, 2).entries()[0] == (0, "delete", 0)
    m.notify(2, False)
    assert Section(m, 3).entries()[0] == (0, "delete", 0)    # resent
    m.notify(3, True)
    assert m.add("c", Fake()) == 0               # reused only after the delete was delivered


def test_removed_before_its_create_was_ever_sent_frees_at_once_and_writes_nothing():
    m = mgr()
    m.add("a", Fake())
    m.remove("a")
    assert not m.pending() and m.slots_in_use() == 0
    assert m.add("b", Fake()) == 0


def test_removed_while_its_create_is_in_flight_deletes_after_it_and_survives_both_outcomes():
    for create_delivered in (True, False):
        m = mgr()
        m.add("a", Fake())
        Section(m, 1)                            # create in flight
        m.remove("a")
        assert [e[1] for e in Section(m, 2).entries()] == ["delete"]
        m.notify(1, create_delivered)
        m.notify(2, True)
        assert m.slots_in_use() == 0 and not m.pending()
        assert m.add("z", Fake()) == 0


def test_create_lost_after_remove_needs_no_delete():
    m = mgr()
    m.add("a", Fake())
    Section(m, 1)
    m.remove("a")                                # create in flight: a delete is queued
    m.notify(1, False)                           # ... but the create was lost, so nothing exists
    assert m.slots_in_use() == 0 and not m.pending()


def test_a_key_re_added_while_its_old_ghost_is_dying_gets_a_new_index():
    m = mgr()
    m.add("a", Fake())
    Section(m, 1)
    m.notify(1, True)
    m.remove("a")
    assert m.add("a", Fake()) == 1
    ents = Section(m, 2).entries()
    assert [e[:2] for e in ents] == [(0, "delete"), (1, "data")]


def test_order_is_deletes_then_creates_then_updates_each_by_index():
    m = mgr()
    for k in "abcd":
        m.add(k, Fake())
    Section(m, 1)
    m.notify(1, True)
    m.mark("d", 2)
    m.mark("b", 4)
    m.remove("a")
    m.add("e", Fake())
    kinds = [(e[0], e[1]) for e in Section(m, 2).entries()]
    assert kinds == [(0, "delete"), (4, "data"), (1, "data"), (3, "data")]


def test_byte_budget_splits_work_across_packets_and_always_makes_progress():
    m = mgr(budget_bytes=40)
    for i in range(12):
        m.add(i, Fake(size=120))
    seen, seq = [], 0
    while m.pending():
        seq += 1
        e = Section(m, seq).entries()
        assert 1 <= len(e) <= 3
        seen += [x[0] for x in e]
        assert seq < 20
    assert sorted(seen) == list(range(12))


def test_hard_cap_refuses_and_counts_then_accepts_after_a_free():
    m = mgr(capacity=4)
    assert [m.add(i, Fake()) for i in range(5)] == [0, 1, 2, 3, None]
    assert m.refused == 1
    Section(m, 1)
    m.notify(1, True)
    m.remove(2)
    Section(m, 2)
    m.notify(2, True)
    assert m.add("n", Fake()) == 2


def test_full_table_of_4096():
    m = mgr()
    for i in range(4096):
        assert m.add(i, Fake()) is not None
    assert m.add("x", Fake()) is None and m.refused == 1 and len(m) == 4096


def test_oversize_payload_is_skipped_and_counted_never_written():
    m = mgr()
    m.add("big", Fake(size=16384))
    m.add("ok", Fake())
    assert [e[0] for e in Section(m, 1).entries()] == [1]
    assert m.oversize == 1 and m.slots_in_use() == 1


def test_unknown_class_is_refused():
    m = mgr()
    assert m.add("x", Fake(cls="Nonsense")) is None and m.unknown_class == 1
