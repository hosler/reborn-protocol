"""Caps on everything the server can make us allocate or loop over.

The server is untrusted input. Every table, queue, reassembly buffer and
inflate in the package is bounded by one of these.
"""
from __future__ import annotations

#: Largest datagram accepted (real packets stay under ~450 bytes; an Ethernet MTU is 1500).
MAX_DATAGRAM_BYTES = 1500
#: Terrain chunk events (each an inflate) accepted in one data packet; more is an undecodable packet.
MAX_TERRAIN_EVENTS_PER_PACKET = 32
#: Consecutive data packets whose event sections cannot be framed before the link is closed.
MAX_UNDECODABLE_RUN = 16
#: Ghost table size: the wire index is read in at most 15 bits but the
#: server's table has 4096 entries (12-bit class ids and ghost ids).
MAX_GHOSTS = 4096
#: An event's bit length is an int14 on the wire.
MAX_EVENT_BITS = (1 << 14) - 1
#: Entries accepted in the class table of a connect accept (types 0 and 1).
MAX_CLASS_TABLE = 1024
#: Guaranteed events held back waiting for an earlier one (7-bit window).
MAX_HELD_EVENTS = 128
#: Guaranteed events past the oldest unacknowledged one that may be in flight.
EVENT_WINDOW = 126
#: Data packets in flight (sent, not yet notified) before only acks go out.
MAX_IN_FLIGHT = 30
#: Total size of one BigData transfer, compressed or not, and of its inflated text.
MAX_BIGDATA_BYTES = 1 << 20
MAX_BIGDATA_INFLATED = 4 << 20
#: Concurrent BigData transfers being reassembled.
MAX_BIGDATA_TRANSFERS = 8
#: Terrain: 16 x 16 chunks of 16 x 16 squares; an inflated chunk is well under 1 KiB.
TERRAIN_CHUNKS = 16
TERRAIN_CHUNK_SIZE = 16
MAX_TERRAIN_INFLATED = 4096
#: Movement `list` entries and Sky fog volumes accepted in one update.
MAX_MOVEMENT_LIST = 64
MAX_SKY_FOG_VOLUMES = 64
#: Typed events waiting to be drained, and outbound items waiting to be sent.
MAX_PENDING_EVENTS = 4096
MAX_OUT_EVENTS = 1024
MAX_TEXT_LINES = 1024
#: Remote-command arguments (int5 count on the wire).
MAX_COMMAND_ARGS = 31

# -- what the server side writes ------------------------------------------------------
#: Every event or ghost payload the server writes stays under this (int14 bit length; a real
#: client crashes on a length that wraps).
MAX_WRITE_BITS = MAX_EVENT_BITS
#: Hard size of a server datagram (a first ghost entry that would pass it waits for the next packet).
MAX_SERVER_DATAGRAM_BYTES = 1200
#: Terrain square size, metres: a real client crashed on 2**31 - 1 (terrain-512.md); 1 to 64 spans up to +-8192.
MIN_SQUARE_SIZE = 1
MAX_SQUARE_SIZE = 64
#: Strings of objects the server writes (bytes).
MAX_NAME_BYTES = 64
MAX_SHAPE_BYTES = 128
MAX_CHAT_BYTES = 200
MAX_NICKNAME_BYTES = 32
MAX_TEXTURE_LIST_BYTES = 255
#: Largest compressed terrain chunk an event can carry (int10).
MAX_TERRAIN_EVENT_BYTES = 1023
#: Client to server limits.
MAX_CLIENT_EVENTS_PER_PACKET = 32
MAX_CLIENT_TEXT_BYTES = 1 << 16
MAX_CLIENT_TEXT_INFLATED = 1 << 18
#: Compression modes accepted in a client's text message: 0 none, 1 zlib. Bzip2 is refused: no
#: source shows a real client sending it and it inflates ~600x (81 bytes to 50 MB).
CLIENT_TEXT_COMPRESSION = (0, 1)
#: Per link: inflated bytes allowed per second (and the burst); one inflate per datagram on top.
MAX_CLIENT_INFLATE_PER_S = 1 << 19
MAX_CLIENT_INFLATE_BURST = 1 << 19
TERRAIN_REQUEST_BITS = 256 * 32
#: World coordinate limit a client's reported position must stay inside.
MAX_COORDINATE = 1.0e6
#: The client game section's field of view, whole degrees (link-spec 2.5 step 5: 1..179).
MIN_FIELD_OF_VIEW = 1
MAX_FIELD_OF_VIEW = 179
