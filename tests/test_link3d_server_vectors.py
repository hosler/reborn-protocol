"""Everything the server writes that has a recorded vector is reproduced bit for bit.

Vectors: tests/fixtures/link3d_vectors.json (hex from the third-party 3D protocol notes, torque/udp-session.md; the
server-side ones are [srv] bytes from the notes' own encoder, so they prove acceptance by a real
client only, as the design notes say). Layouts with NO vector (checked here only by round trip
through our reader): TerrainBlock, Camera, WaterBlock (not written), BigData and terrain events
the server sends, the control-object game section's camera and fov entries.
"""
import pytest
from link3d_support import VECTORS, vec

from reborn_protocol.link3d import BitReader, BitWriter, oob
from reborn_protocol.link3d.events import encode_remote_command
from reborn_protocol.link3d.ghostmgr import GhostManager
from reborn_protocol.link3d.gamesection import write_server_game_section
from reborn_protocol.link3d.objects import (GameObjectState, SkyState, SunState, TerrainBlockState, CameraState,
                                            read_camera_update, read_game_object_update, read_sky_update,
                                            read_sun_update, read_terrain_block_update, section_bit,
                                            write_camera_update, write_game_object_update, write_sky_update,
                                            write_sun_update, write_terrain_block_update)
from reborn_protocol.link3d.packets import PT_DATA, PacketState, SentPacket, write_header
from reborn_protocol.link3d.events import EventSender
from reborn_protocol.link3d.scene import Scene, SkySpec, SunSpec
from reborn_protocol.link3d.server_handshake import (EVENT_CLASSES, EVENT_IDS, OBJECT_CLASSES, OBJECT_IDS,
                                                     accept_packet)
from reborn_protocol.link3d.server_link import _ObjectGhost, _WholeGhost, ServerLink


def test_accept_276_bytes_reproduced_from_our_class_table():
    raw = vec("connect_accept_full_276B")
    assert len(raw) == 276
    assert accept_packet(0x400) == raw
    pkt = oob.decode_oob(raw)
    assert pkt.object_classes == OBJECT_CLASSES and pkt.event_classes == EVENT_CLASSES and pkt.protocol == 24
    assert oob.encode_connect_accept(0x400, OBJECT_CLASSES, EVENT_CLASSES, 24) == raw


def test_sun_writer_matches_379_bit_vector_from_fields_and_from_the_default_scene_sun():
    s = SunState(init=True, name="Sun", direction=(0.57735, 0.57735, -0.57735), color=(0.8, 0.8, 0.8, 1.0),
                 ambient=(0.3, 0.3, 0.35, 1.0))
    w = BitWriter()
    write_sun_update(w, s)
    assert w.pos == 379 and w.to_bytes() == vec("sun_379bits")
    link = ServerLink(oob.decode_oob(vec("connect_request_5.12_71B")), 0.0, Scene(sun=SunSpec()))
    w = BitWriter()
    link._sun_ghost.write(w, 1)
    assert w.to_bytes() == vec("sun_379bits")


def test_sky_writer_matches_956_bit_vector_from_fields_and_from_the_default_scene_sky():
    s = SkyState()
    read_sky_update(BitReader(vec("sky_956bits")), s)
    w = BitWriter()
    write_sky_update(w, s)
    assert w.pos == 956 and w.to_bytes() == vec("sky_956bits")
    link = ServerLink(oob.decode_oob(vec("connect_request_5.12_71B")), 0.0, Scene(sky=SkySpec()))
    w = BitWriter()
    link._sky_ghost.write(w, 1)
    assert w.pos == 956 and w.to_bytes() == vec("sky_956bits")


def test_gameobject_writer_matches_471_bit_vector_from_fields():
    o = GameObjectState(name="G3DPlayer_lab", shape="labcube.3ds", position=(0.0, 0.0, 1.0), axis=(0.0, 0.0, 1.0),
                        angle=0.0, nickname="lab", nick_color=(255, 255, 255, 255), flags=0x48)
    mask = sum(section_bit(n) for n in (1, 3, 5, 12, 13))
    w = BitWriter()
    write_game_object_update(w, o, mask)
    assert w.pos == 471 and w.to_bytes() == vec("gameobject_create_471bits")
    w = BitWriter()
    _ObjectGhost(o).write(w, _ObjectGhost(o).full_mask())
    assert w.to_bytes() == vec("gameobject_create_471bits")


def _tagged_command(sender, tag, text):
    """The recorded server names a command by tag (NetStringEvent, then argument code 2); this server
    sends plain strings (g3dmini's lab-tested form), so the vectors are rebuilt tagged here to
    check the packet, game-section, event-list and ghost layers around them."""
    from reborn_protocol.link3d.events import encode_net_string
    sender.queue("NetStringEvent", encode_net_string(tag, text))
    cmd = BitWriter()
    cmd.bits(1, 5)
    cmd.bits(2, 2)
    cmd.bits(tag, 5)
    sender.queue("RemoteCommandEvent", cmd)


def _recorded_header(w, seq, ack, mask):
    write_header(w, 0, seq, ack, PT_DATA, mask, 1)
    w.flag(False)
    w.flag(False)


@pytest.mark.parametrize("name,seq,ack,mask", [("server_seq4_6B_keepalive", 4, 4, 0x0F),
                                               ("server_seq5_6B_keepalive", 5, 5, 0x1F)])
def test_idle_data_packet_matches_the_recorded_keepalives(name, seq, ack, mask):
    w = BitWriter()
    _recorded_header(w, seq, ack, mask)
    write_server_game_section(w)
    w.flag(False)   # no unguaranteed
    w.flag(False)   # no guaranteed
    w.flag(False)   # no ghosts
    assert w.to_bytes() == vec(name)


def test_control_object_packet_matches_the_recorded_13_bytes():
    w = BitWriter()
    _recorded_header(w, 3, 3, 0x07)
    write_server_game_section(w, control=(1180, 1))
    w.flag(False)
    w.flag(False)
    w.flag(False)
    assert w.to_bytes() == vec("server_seq3_13B_control_object")


def test_phase2_packet_matches_the_recorded_28_bytes():
    sender = EventSender()
    sender.next_seq = 2   # the Phase1 pair was events 0 and 1
    _tagged_command(sender, 1, "MissionStartPhase2")
    w = BitWriter()
    _recorded_header(w, 2, 2, 0x03)
    write_server_game_section(w)
    w.flag(False)
    sender.pack(w, EVENT_IDS, None, 3200)
    w.flag(False)
    w.flag(False)
    assert w.to_bytes() == vec("server_seq2_28B_phase2")


def test_first_packet_with_phase1_and_both_ghost_creates_matches_the_recorded_142_bytes():
    sender = EventSender()
    _tagged_command(sender, 0, "MissionStartPhase1")
    mgr = GhostManager(OBJECT_IDS)
    sun = SunState(init=True, name="Sun", direction=(0.57735, 0.57735, -0.57735), color=(0.8, 0.8, 0.8, 1.0),
                   ambient=(0.3, 0.3, 0.35, 1.0))
    obj = GameObjectState(name="G3DPlayer_lab", shape="labcube.3ds", position=(0.0, 0.0, 1.0),
                          nickname="lab", flags=0x48)
    assert mgr.add("sun", _WholeGhost("Sun", sun, write_sun_update)) == 0
    assert mgr.add("player", _ObjectGhost(obj)) == 1
    w = BitWriter()
    _recorded_header(w, 1, 1, 0x01)
    write_server_game_section(w)
    w.flag(False)
    sender.pack(w, EVENT_IDS, None, 3200)
    w.flag(False)
    mgr.write(w, 1)
    assert w.to_bytes() == vec("server_seq1_142B_phase1_and_ghosts")


# -- layouts without a vector: round trips through our own reader ------------------------

def test_terrain_block_round_trip_and_size_bounds():
    t = TerrainBlockState(init=True, name="Terrain", square_size=8, repeat=True)
    w = BitWriter()
    write_terrain_block_update(w, t)
    got = TerrainBlockState()
    read_terrain_block_update(BitReader(w.to_bytes()), got)
    assert (got.name, got.square_size, got.repeat) == ("Terrain", 8, True)
    for bad in (0, -1, 65, 2 ** 31 - 1):
        with pytest.raises(ValueError):
            write_terrain_block_update(BitWriter(), TerrainBlockState(init=True, name="T", square_size=bad))


def test_camera_round_trip():
    c = CameraState(object=GameObjectState(name="Cam", position=(1.0, 2.0, 3.0), axis=(0.0, 0.0, 1.0), angle=1.5))
    w = BitWriter()
    write_camera_update(w, c, section_bit(1) | section_bit(5))
    got = CameraState()
    read_camera_update(BitReader(w.to_bytes()), got)
    assert got.object.name == "Cam" and got.object.position == (1.0, 2.0, 3.0) and got.mode == 0 and got.follow_ghost == -1


def test_server_game_section_with_camera_and_fov_reads_back():
    from reborn_protocol.link3d.ghosts import GhostTable
    from reborn_protocol.link3d.gamesection import read_server_game_section
    w = BitWriter()
    write_server_game_section(w, control=(77, 5), camera_index=9, fov=60)
    table = GhostTable()
    gs = read_server_game_section(BitReader(w.to_bytes()), table)
    assert gs.control is not None and gs.control.server_time_ms == 77 and gs.control.index == 5
    assert gs.camera_index == 9 and gs.fov == 60 and gs.camera_state is None
