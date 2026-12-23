"""Interoperability with official MCP implementations.

Named mcp_bridge rather than mcp so it never shadows the official `mcp` SDK package.
Only schema_adapter works without the SDK. server_adapter and client need `pip install mcp` (Python 3.11+).
"""
