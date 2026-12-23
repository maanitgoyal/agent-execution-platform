"""Asyncio server entry point. It uses the same runtime and options as server.py."""

import sys

from runtime.async_server import run_async_server
from runtime.config import parse_server_args


def main() -> int:
    return run_async_server(parse_server_args(kind="async"))

if __name__ == "__main__":
    sys.exit(main())
