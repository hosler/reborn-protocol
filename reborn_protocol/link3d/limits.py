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
