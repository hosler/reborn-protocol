"""Shared helpers for the link3d tests: vector loading and a tiny server-side packet builder."""
import json
import os
from typing import Dict, Optional, Sequence, Tuple

from reborn_protocol.link3d import Link3D
from reborn_protocol.link3d.bitstream import BitWriter
from reborn_protocol.link3d.objects import GameObjectState, write_game_object_update
from reborn_protocol.link3d.packets import PT_DATA, write_header

HERE = os.path.dirname(os.path.abspath(__file__))


def load_vectors() -> Dict[str, dict]:
    with open(os.path.join(HERE, "fixtures", "link3d_vectors.json")) as fh:
        return {v["name"]: v for v in json.load(fh)["vectors"]}


VECTORS = load_vectors()


def vec(name: str) -> bytes:
    return bytes.fromhex(VECTORS[name]["hex"])


SERVER_SESSION = [
    "server_seq1_142B_phase1_and_ghosts",
    "server_seq2_28B_phase2",
    "server_seq3_13B_control_object",
    "server_seq4_6B_keepalive",
    "server_seq5_6B_keepalive",
]


def connected_link(**kw) -> Link3D:
    """A link that has completed the handshake against the recorded full accept."""
    kw.setdefault("password", "pw")
    link = Link3D("guest", **kw)
    link.start(0.0)
    link.poll(0.0)
    link.datagram_received(vec("challenge_response_digest_00_0f"), 0.01)
    link.poll(0.01)
    link.datagram_received(vec("connect_accept_full_276B"), 0.02)
    link.poll(0.02)
    link.drain_events()
    return link


def event_id(link: Link3D, name: str) -> int:
    return next(i for i, n in link.event_classes.items() if n == name)


def object_id(link: Link3D, name: str) -> int:
    return next(i for i, n in link.object_classes.items() if n == name)


def server_data_packet(seq: int, ack: int, *, mask: int = 0x01, control: Optional[Tuple[int, GameObjectState, int]] = None,
                       camera_index: Optional[int] = None, fov: Optional[int] = None,
                       events: Sequence[Tuple[int, BitWriter]] = (), first_event_seq: int = 0,
                       ghosts: Sequence[Tuple[int, int, Optional[BitWriter]]] = (), connect_bit: int = 0,
                       camera_control: bool = False, unguaranteed: Sequence[Tuple[int, BitWriter]] = ()) -> bytes:
    """A server data packet. ``events`` are (class id, payload) guaranteed events;
    ``ghosts`` are (index, class id, payload or None for delete)."""
    w = BitWriter()
    write_header(w, connect_bit, seq, ack, PT_DATA, mask, 1)
    w.flag(False)
    w.flag(False)  # rates
    if control is None and camera_index is None:
        w.flag(False)
    else:
        w.flag(control is not None)
        if control is not None:
            w.flag(True)
            idx, state, sections = control
            w.u32(1000 + seq)
            w.bits(idx, 12)
            write_game_object_update(w, state, sections)
            if camera_control:
                w.flag(False)  # camera mode
                w.flag(False)  # follow ghost
    w.flag(camera_index is not None)
    if camera_index is not None:
        w.bits(camera_index, 12)
        w.flag(False)
    w.flag(fov is not None)
    if fov is not None:
        w.bits(fov, 8)
    for cid, payload in unguaranteed:
        w.flag(True)
        w.bits(cid, 12)
        w.bits(payload.pos, 14)
        w.append(payload)
    w.flag(False)  # end of the unguaranteed list
    prev = None
    for i, (cid, payload) in enumerate(events):
        s = first_event_seq + i
        w.flag(True)
        if not w.flag(prev is not None and s == prev + 1):
            w.bits(s & 0x7F, 7)
        w.bits(cid, 12)
        w.bits(payload.pos, 14)
        w.append(payload)
        prev = s
    w.flag(False)
    if ghosts:
        w.flag(True)
        width = max(1, max(g[0] for g in ghosts).bit_length())
        w.bits(width, 4)
        for idx, cid, payload in ghosts:
            w.flag(True)
            w.bits(idx, width)
            if w.flag(payload is None):
                continue
            w.bits(cid, 12)
            w.bits(payload.pos, 14)
            w.append(payload)
        w.flag(False)
    else:
        w.flag(False)
    return w.to_bytes()
