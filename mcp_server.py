"""Serve the runtime's tools through the official MCP Python SDK over stdio or Streamable HTTP.

Needs the optional SDK: pip install -r requirements-mcp.txt (Python 3.11 or newer).
The assignment servers (server.py and server_async.py) do not need it.
"""

import asyncio
import sys

from runtime.bootstrap import build_runtime, configure_logging
from runtime.config import build_parser, config_from_args


def main() -> None:
    parser = build_parser("mcp")
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.set_defaults(tool_set="full")
    args = parser.parse_args()
    config = config_from_args(parser, args)
    configure_logging(config.log_level)
    try:
        from mcp_bridge.server_adapter import RuntimeMcpServer
    except ImportError as problem:
        sys.exit(f"the official MCP SDK is not installed ({problem.name}). Run: pip install -r requirements-mcp.txt")
    runtime = build_runtime(config)
    server = RuntimeMcpServer(runtime).build()
    try:
        if args.transport == "stdio":
            asyncio.run(serve_stdio(server))
        else:
            serve_http(server, config.host, config.port)
    except KeyboardInterrupt:
        pass
    finally:
        runtime.shutdown()

async def serve_stdio(server) -> None:
    from mcp.server.stdio import stdio_server
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())

def serve_http(server, host: str, port: int) -> None:
    import uvicorn
    app = server.streamable_http_app(streamable_http_path="/mcp", host=host)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
