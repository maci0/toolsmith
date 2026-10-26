"""MCP hub: pull tool schemas from live MCP servers and proxy calls to them.

Why this matters for training: instead of hand-writing tool specs, point at real
MCP servers (context7 docs, ast-grep, grep, Obsidian, filesystem, ...). Their
tool schemas become training data, so the student learns the *shape* of MCP tool
use and generalizes to servers it never saw. At inference the same hub executes
the calls.

Tools are namespaced `server.tool` to avoid collisions. Async MCP sessions are
driven from a dedicated background event-loop thread so the rest of the codebase
stays synchronous.

Config: configs/mcp_servers.json
  {"servers": [
     {"name": "context7", "transport": "stdio", "command": "npx",
      "args": ["-y", "@upstash/context7-mcp"]},
     {"name": "obsidian", "transport": "stdio", "command": "uvx",
      "args": ["mcp-obsidian"], "env": {"OBSIDIAN_VAULT_PATH": "/path/to/vault"}},
     {"name": "grep", "transport": "http", "url": "https://mcp.grep.app"}
  ]}
"""
from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import Future

from .sandbox import ToolResult


class MCPHub:
    def __init__(self, config_path):
        self._cfg = json.loads(open(config_path, encoding="utf-8").read())["servers"]
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._sessions: dict = {}          # name -> ClientSession
        self._exit_stack = None
        self._tools: list[dict] = []       # OpenAI-format specs
        self._route: dict[str, tuple] = {} # namespaced name -> (server, tool)

    # ---- sync bridge ----
    def _run(self, coro):
        fut: Future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result()

    def __enter__(self):
        self._thread.start()
        self._run(self._connect_all())
        return self

    def __exit__(self, *exc):
        try:
            self._run(self._disconnect_all())
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)

    async def _connect_all(self):
        from contextlib import AsyncExitStack

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._exit_stack = AsyncExitStack()
        for srv in self._cfg:
            name = srv["name"]
            if srv.get("transport", "stdio") == "http":
                from mcp.client.streamable_http import streamablehttp_client
                read, write, _ = await self._exit_stack.enter_async_context(
                    streamablehttp_client(srv["url"]))
            else:
                params = StdioServerParameters(
                    command=srv["command"], args=srv.get("args", []),
                    env=srv.get("env"))
                read, write = await self._exit_stack.enter_async_context(
                    stdio_client(params))
            session = await self._exit_stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self._sessions[name] = session
            listed = await session.list_tools()
            for t in listed.tools:
                fq = f"{name}.{t.name}"
                self._route[fq] = (name, t.name)
                self._tools.append({
                    "type": "function",
                    "function": {
                        "name": fq,
                        "description": t.description or "",
                        "parameters": t.inputSchema or {"type": "object", "properties": {}},
                    },
                })
        return self._tools

    async def _disconnect_all(self):
        if self._exit_stack:
            await self._exit_stack.aclose()

    async def _call(self, server: str, tool: str, args: dict):
        res = await self._sessions[server].call_tool(tool, args)
        parts = []
        for c in res.content:
            parts.append(getattr(c, "text", "") or json.dumps(getattr(c, "data", {})))
        return "\n".join(p for p in parts if p)

    # ---- public sync API ----
    def openai_tools(self) -> list[dict]:
        return self._tools

    def owns(self, name: str) -> bool:
        return name in self._route

    def call(self, name: str, args: dict) -> ToolResult:
        if name not in self._route:
            return ToolResult(ok=False, output="", error=f"no MCP route for {name}")
        server, tool = self._route[name]
        try:
            return ToolResult(ok=True, output=self._run(self._call(server, tool, args)))
        except Exception as e:
            return ToolResult(ok=False, output="", error=f"{type(e).__name__}: {e}")
