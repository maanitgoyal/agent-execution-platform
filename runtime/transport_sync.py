"""Blocking request reads for the threaded server."""

import socket
from typing import Optional, Tuple

from runtime.http import RequestHead, find_head


def read_request(sock: socket.socket, pending: bytes,
                 agent_routes: bool = False) -> Optional[Tuple[RequestHead, bytes, bytes]]:
    buffer = pending
    found = find_head(buffer, agent_routes)
    while found is None:
        data = sock.recv(65536)
        if not data:
            if buffer:
                raise ConnectionError("connection closed inside request headers")
            return None
        buffer += data
        found = find_head(buffer, agent_routes)
    head, rest = found
    while len(rest) < head.content_length:
        data = sock.recv(65536)
        if not data:
            raise ConnectionError("connection closed inside request body")
        rest += data
    return head, rest[:head.content_length], rest[head.content_length:]
