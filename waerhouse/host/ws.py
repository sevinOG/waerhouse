"""A small WebSocket framing helper. No extra dependency."""

from __future__ import annotations

import base64
import hashlib
import os
import struct

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def accept_value(key: str) -> str:
    digest = hashlib.sha1((key.strip() + GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _exact(sock, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return buf


def encode_frame(text: str, *, mask: bool = False) -> bytes:
    data = text.encode("utf-8")
    header = bytearray([0x81])
    length = len(data)
    mask_bit = 0x80 if mask else 0
    if length < 126:
        header.append(mask_bit | length)
    elif length < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))
    if not mask:
        return bytes(header) + data
    key = os.urandom(4)
    masked = bytes(data[i] ^ key[i % 4] for i in range(length))
    return bytes(header) + key + masked


def read_frame(sock) -> tuple[int, bytes]:
    head = _exact(sock, 2)
    opcode = head[0] & 0x0F
    masked = (head[1] & 0x80) != 0
    length = head[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", _exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _exact(sock, 8))[0]
    if length > 2_000_000:
        raise ConnectionError("frame too large")
    mask_key = _exact(sock, 4) if masked else b""
    payload = _exact(sock, length) if length else b""
    if masked:
        payload = bytes(payload[i] ^ mask_key[i % 4] for i in range(length))
    return opcode, payload


class FrameBuffer:
    """Read socket bytes and yield complete frames, keeping a leftover buffer."""

    def __init__(self, sock):
        self.sock = sock
        self.buf = b""

    def feed(self, data: bytes) -> None:
        self.buf += data

    def _take(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def read(self) -> tuple[int, bytes]:
        head = self._take(2)
        opcode = head[0] & 0x0F
        masked = (head[1] & 0x80) != 0
        length = head[1] & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._take(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._take(8))[0]
        mask_key = self._take(4) if masked else b""
        payload = self._take(length) if length else b""
        if masked:
            payload = bytes(payload[i] ^ mask_key[i % 4] for i in range(length))
        return opcode, payload
