"""
reborn_protocol.encryption - ENCRYPT_GEN_5 implementation

This module contains XOR encryption, decryption, and compression utilities for
the Reborn Online protocol (versions 2.22 to 6.037).

The encryption uses a Linear Congruential Generator (LCG) to make a
pseudorandom byte stream. The algorithm applies XOR to the stream and the data.
Encryption and decryption use the same algorithm.
"""

import struct
import zlib
import bz2
import logging
from typing import Optional, Tuple


logger = logging.getLogger(__name__)

MAX_DECOMPRESSED_SIZE = 8 * 1024 * 1024


class CompressionType:
    """Compression type identifiers for Gen5 protocol."""
    UNCOMPRESSED = 0x02
    ZLIB = 0x04
    BZ2 = 0x06


class RebornEncryption:
    """
    ENCRYPT_GEN_5 XOR cipher implementation.

    Uses a Linear Congruential Generator (LCG) state machine with:
    - key: The encryption key (from login packet)
    - iterator: LCG state (initial value 0x4A80B38)
    - multiplier: LCG multiplier (0x8088405)
    - limit: Number of 4-byte blocks to encrypt (-1 = unlimited)

    The encryption limit varies by compression type:
    - UNCOMPRESSED: 12 iterations (48 bytes)
    - ZLIB: 4 iterations (16 bytes)
    - BZ2: 4 iterations (16 bytes)
    """

    # LCG constants
    INITIAL_ITERATOR = 0x4A80B38
    MULTIPLIER = 0x8088405

    def __init__(self, key: int = 0):
        """
        Start the encryption state with a key.

        Args:
            key: Encryption key from login packet (0-127)
        """
        self.key = key
        self.iterator = self.INITIAL_ITERATOR
        self.limit = -1  # -1 = encrypt all bytes
        self.multiplier = self.MULTIPLIER
        # True: a 1-3 byte tail is a group of its own (ceil(L/4) groups).
        # False: the tail stays clear and does not advance the iterator
        # (floor(L/4) groups). Mirrors CEncryption::allowPartialIteration,
        # gs2lib 9bc1a0fc include/CEncryption.h:103-107 and
        # src/CEncryption.cpp:76-78 / :138-140. reset() leaves it alone, as
        # CEncryption::reset (:36-41) does. The cipher is type-blind: the
        # "uncompressed frames always allow partial" override lives in the
        # codec call sites, as in the reference callers.
        self.allow_partial_iteration = True

    def reset(self, key: int) -> None:
        """
        Reset encryption state with new key.

        Args:
            key: New encryption key
        """
        self.key = key
        self.iterator = self.INITIAL_ITERATOR
        self.limit = -1

    def limit_from_type(self, compression_type: int) -> None:
        """
        Set encryption limit based on compression type.

        Args:
            compression_type: One of CompressionType values
        """
        if compression_type == CompressionType.UNCOMPRESSED:
            self.limit = 0x0C  # 12 iterations = 48 bytes
        elif compression_type == CompressionType.ZLIB:
            self.limit = 0x04  # 4 iterations = 16 bytes
        elif compression_type == CompressionType.BZ2:
            self.limit = 0x04  # 4 iterations = 16 bytes

    def encrypt(self, data: bytes) -> bytes:
        """
        Encrypt data using XOR cipher.

        The encryption XORs data with bytes from the LCG state.
        After every 4 bytes, the cipher advances the LCG state:
            iterator = (iterator * multiplier + key) mod 2^32

        The number of 4-byte groups depends on the limit setting:
        - limit < 0: every group
        - limit == 0: nothing (return data unchanged)
        - limit > 0: at most limit groups

        With allow_partial_iteration False a trailing 1-3 byte group is
        left clear and does not advance the state.

        Args:
            data: Data to encrypt

        Returns:
            Encrypted data
        """
        result = bytearray(data)
        length = len(data)

        if self.limit == 0:
            return bytes(result)

        # Group count, src/CEncryption.cpp:76-78 (decrypt) / :138-140 (encrypt).
        if self.allow_partial_iteration:
            groups = (length + 3) // 4
        else:
            groups = length // 4
        if self.limit > 0:
            groups = min(groups, self.limit)

        for group in range(groups):
            # Advance LCG state once per group; a skipped partial tail never
            # reaches this line, so it does not advance the state.
            self.iterator = (self.iterator * self.multiplier + self.key) & 0xFFFFFFFF
            if self.limit > 0:
                self.limit -= 1
            iterator_bytes = struct.pack('<I', self.iterator)
            start = group * 4
            for j in range(min(4, length - start)):
                result[start + j] ^= iterator_bytes[j]

        return bytes(result)

    def decrypt(self, data: bytes) -> bytes:
        """
        Decrypt data (same as encrypt due to XOR symmetry).

        Args:
            data: Data to decrypt

        Returns:
            Decrypted data
        """
        return self.encrypt(data)


def compress_data(data: bytes) -> Tuple[bytes, int]:
    """
    Compress data with the method for its size.

    The data size selects the compression method:
    - <= 55 bytes: No compression (UNCOMPRESSED)
    - <= 8192 bytes: zlib compression (ZLIB)
    - > 8192 bytes: bz2 compression (BZ2)

    Args:
        data: Data to compress

    Returns:
        Tuple of (compressed_data, compression_type)
    """
    if len(data) <= 55:
        return data, CompressionType.UNCOMPRESSED
    elif len(data) > 0x2000:  # 8192 bytes
        return bz2.compress(data), CompressionType.BZ2
    else:
        return zlib.compress(data), CompressionType.ZLIB


class CompressionPolicy:
    """
    Define the compression types that a GEN_5 session can send.

    The policy is part of the session's wire contract, not a local
    optimisation: `limit_from_type` derives the encryption limit from the type
    byte, so a peer that never expects bz2 must never be sent bz2.

    Args:
        name: Identifier for logging/debugging.
        uncompressed_max: Payloads this size or smaller go out uncompressed.
        zlib_max: Payloads larger than this switch to bz2. None means "zlib for
            everything above uncompressed_max, never bz2".
    """

    __slots__ = ('name', 'uncompressed_max', 'zlib_max')

    def __init__(self, name: str, uncompressed_max: int = 55,
                 zlib_max: Optional[int] = 0x2000):
        self.name = name
        self.uncompressed_max = uncompressed_max
        self.zlib_max = zlib_max

    def compress(self, data: bytes) -> Tuple[bytes, int]:
        """Compress `data` per this policy. Returns (data, compression_type)."""
        if len(data) <= self.uncompressed_max:
            return data, CompressionType.UNCOMPRESSED
        if self.zlib_max is not None and len(data) > self.zlib_max:
            return bz2.compress(data), CompressionType.BZ2
        return zlib.compress(data), CompressionType.ZLIB

    def __repr__(self) -> str:
        return f"CompressionPolicy({self.name!r})"


# Game-server session: matches compress_data() exactly (the historical default).
GAME_COMPRESSION = CompressionPolicy('game')

# Client -> list-server session: the same uncompressed/zlib split but no bz2
# tier at all. pyReborn's list-server client has always chosen only
# UNCOMPRESSED/ZLIB; the login and serverlist-request packets it sends are far
# below the threshold, so this only matters as an explicit contract.
LIST_SERVER_COMPRESSION = CompressionPolicy('list_server', zlib_max=None)


def decompress_data(data: bytes, compression_type: int) -> bytes:
    """
    Decompress data based on compression type.

    Args:
        data: Compressed data
        compression_type: One of CompressionType values

    Returns:
        Decompressed data

    Raises:
        zlib.error: If zlib decompression fails
        OSError: If bz2 decompression fails
    """
    if compression_type == CompressionType.ZLIB:
        decompressor = zlib.decompressobj()
        result = decompressor.decompress(data, max_length=MAX_DECOMPRESSED_SIZE)
        if decompressor.unconsumed_tail:
            logger.warning("rejecting zlib packet exceeding decompression limit (%d bytes)",
                           MAX_DECOMPRESSED_SIZE)
            raise zlib.error("decompressed packet exceeds size limit")
        if not decompressor.eof:
            raise zlib.error("incomplete or invalid compressed packet")
        return result
    elif compression_type == CompressionType.BZ2:
        decompressor = bz2.BZ2Decompressor()
        result = decompressor.decompress(data, max_length=MAX_DECOMPRESSED_SIZE)
        if not decompressor.eof and not decompressor.needs_input:
            logger.warning("rejecting bz2 packet exceeding decompression limit (%d bytes)",
                           MAX_DECOMPRESSED_SIZE)
            raise OSError("decompressed packet exceeds size limit")
        if not decompressor.eof:
            raise OSError("incomplete or invalid compressed packet")
        return result
    else:
        return data
