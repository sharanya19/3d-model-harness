"""Length-prefixed UTF-8 JSON-RPC 2.0 framing for Blender IPC."""

from __future__ import annotations

import asyncio
import json
import struct
import uuid
from typing import Any

MAX_FRAME_BYTES = 64 * 1024 * 1024
_HEADER_STRUCT = struct.Struct("<I")


class BlenderRpcError(Exception):
    """Raised when the Blender bridge returns a JSON-RPC error response."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        self.code = code
        self.message = message
        self.data = data
        detail = f"Blender RPC error [{code}]: {message}"
        if data is not None:
            detail = f"{detail} ({data})"
        super().__init__(detail)


def encode_frame(payload: dict[str, Any]) -> bytes:
    """Encode a JSON-serializable dict into a 4-byte LE length-prefixed frame."""
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    size = len(raw)
    if size > MAX_FRAME_BYTES:
        raise ValueError(
            f"Encoded IPC frame size ({size} bytes) exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES} bytes)"
        )
    return _HEADER_STRUCT.pack(size) + raw


async def read_frame(reader: asyncio.StreamReader) -> dict[str, Any]:
    """Read and decode one length-prefixed JSON object frame from an asyncio stream."""
    header = await reader.readexactly(_HEADER_STRUCT.size)
    (size,) = _HEADER_STRUCT.unpack(header)
    if size == 0:
        raise ValueError("Received empty IPC frame (length == 0)")
    if size > MAX_FRAME_BYTES:
        raise ValueError(
            f"Incoming IPC frame size ({size} bytes) exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES} bytes)"
        )
    raw = await reader.readexactly(size)
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object frame, got {type(payload).__name__}")
    return payload


async def write_frame(writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
    """Encode and flush one length-prefixed JSON object frame to an asyncio stream."""
    frame = encode_frame(payload)
    writer.write(frame)
    await writer.drain()


def make_request(
    method: str,
    params: dict[str, Any] | None,
    token: str,
    req_id: str | None = None,
) -> dict[str, Any]:
    """Build a JSON-RPC 2.0 request envelope with out-of-band auth token."""
    return {
        "jsonrpc": "2.0",
        "id": req_id if req_id is not None else uuid.uuid4().hex,
        "method": method,
        "params": {} if params is None else params,
        "token": token,
    }
