"""Threaded server entry point. With no options it behaves as the assignment server."""

import sys

from runtime.config import parse_server_args
from runtime.threaded_server import run_threaded_server


def main() -> int:
    return run_threaded_server(parse_server_args(kind="threaded"))

if __name__ == "__main__":
    sys.exit(main())
