"""
mcp_integration.py — Model Context Protocol (MCP) integration.

MCP is the universal connector standard that lets agents discover
and invoke external tools without bespoke per-system integration code.

This module:
  • Connects to MCP servers (local or remote)
  • Discovers available tools via the tools/list call
  • Wraps MCP tools as Azure AI Agent FunctionTool definitions
  • Handles the MCP request/response lifecycle

AI-103 alignment: Day 2 — LP2 Module 3
Exam area: Implement generative AI and agentic solutions (30-35%)
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any
import httpx

logger = logging.getLogger(__name__)


@dataclass
class MCPTool:
    """Represents a tool discovered from an MCP server."""
    name: str
    description: str
    input_schema: dict
    server_url: str


@dataclass
class MCPCallResult:
    success: bool
    content: Any
    error: str | None = None


class MCPClient:
    """
    MCP client that connects to an MCP server via HTTP/SSE transport.

    MCP servers expose three core capabilities:
      1. tools/list   — discover available tools
      2. tools/call   — invoke a tool
      3. resources/*  — access data resources (files, DB, APIs)

    Compatible with Language MCP, Speech MCP, and any custom MCP server.
    """

    def __init__(self, server_url: str, server_name: str = "mcp-server"):
        self.server_url = server_url.rstrip("/")
        self.server_name = server_name
        self._tools: list[MCPTool] = []
        self._initialized = False

    async def initialize(self) -> bool:
        """
        Sends the MCP initialize handshake to negotiate capabilities.
        Must be called before tool discovery or invocation.
        """
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                payload = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "clientInfo": {"name": "azure-ai-103-enterprise", "version": "1.0.0"},
                    },
                }
                response = await client.post(f"{self.server_url}/mcp", json=payload)
                response.raise_for_status()
                self._initialized = True
                logger.info("MCP server '%s' initialized.", self.server_name)
                return True
        except Exception as e:
            logger.error("MCP initialization failed for %s: %s", self.server_name, e)
            return False

    async def discover_tools(self) -> list[MCPTool]:
        """
        Calls tools/list to get all tools this MCP server exposes.
        Caches results — call once at startup.
        """
        if not self._initialized:
            await self.initialize()

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                payload = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
                response = await client.post(f"{self.server_url}/mcp", json=payload)
                response.raise_for_status()
                data = response.json()

                self._tools = [
                    MCPTool(
                        name=tool["name"],
                        description=tool.get("description", ""),
                        input_schema=tool.get("inputSchema", {}),
                        server_url=self.server_url,
                    )
                    for tool in data.get("result", {}).get("tools", [])
                ]

                logger.info(
                    "Discovered %d tools from MCP server '%s': %s",
                    len(self._tools),
                    self.server_name,
                    [t.name for t in self._tools],
                )
                return self._tools

        except Exception as e:
            logger.error("Tool discovery failed for %s: %s", self.server_name, e)
            return []

    async def call_tool(self, tool_name: str, arguments: dict) -> MCPCallResult:
        """
        Invokes a specific tool on the MCP server.
        Used by agents during their run loop when the LLM decides to use a tool.
        """
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                payload = {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                }
                response = await client.post(f"{self.server_url}/mcp", json=payload)
                response.raise_for_status()
                data = response.json()

                if "error" in data:
                    return MCPCallResult(success=False, content=None, error=data["error"].get("message"))

                content = data.get("result", {}).get("content", [])
                # Extract text from content blocks
                text_content = " ".join(
                    block.get("text", "") for block in content if block.get("type") == "text"
                )
                return MCPCallResult(success=True, content=text_content or content)

        except Exception as e:
            logger.error("MCP tool call failed (%s): %s", tool_name, e)
            return MCPCallResult(success=False, content=None, error=str(e))

    def as_function_definitions(self) -> list[dict]:
        """
        Converts discovered MCP tools into Azure AI Agent FunctionTool definitions.
        Pass these to SpecialistAgent during creation.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": f"mcp_{tool.name.replace('-', '_')}",
                    "description": f"[MCP:{self.server_name}] {tool.description}",
                    "parameters": tool.input_schema,
                },
            }
            for tool in self._tools
        ]


class MCPRegistry:
    """
    Registry of all MCP servers available to the enterprise application.

    Pre-configured servers:
      • Language MCP   — Azure AI Language text analysis tools
      • Speech MCP     — Azure AI Speech STT/TTS tools
      • Custom MCP     — Your organisation's internal tools
    """

    KNOWN_SERVERS = {
        "language": "https://language-mcp.cognitiveservices.azure.com",
        "speech": "https://speech-mcp.cognitiveservices.azure.com",
    }

    def __init__(self):
        self._clients: dict[str, MCPClient] = {}

    async def register(self, name: str, url: str) -> MCPClient:
        """Register and initialize a new MCP server."""
        client = MCPClient(server_url=url, server_name=name)
        await client.initialize()
        await client.discover_tools()
        self._clients[name] = client
        return client

    async def register_all_known(self) -> None:
        """Initialize all pre-configured MCP servers."""
        tasks = [self.register(name, url) for name, url in self.KNOWN_SERVERS.items()]
        await asyncio.gather(*tasks, return_exceptions=True)

    def get_all_function_definitions(self) -> list[dict]:
        """Returns all tool definitions from all registered MCP servers."""
        all_defs = []
        for client in self._clients.values():
            all_defs.extend(client.as_function_definitions())
        return all_defs

    async def call(self, tool_name: str, arguments: dict) -> MCPCallResult:
        """
        Routes a tool call to the correct MCP server.
        Tool names are prefixed: mcp_{server}_{tool}
        """
        # Parse server from prefixed tool name (mcp_language_analyze_sentiment → language)
        parts = tool_name.replace("mcp_", "").split("_", 1)
        server_name = parts[0] if len(parts) > 1 else list(self._clients.keys())[0]
        actual_tool = parts[1].replace("_", "-") if len(parts) > 1 else tool_name

        client = self._clients.get(server_name)
        if not client:
            return MCPCallResult(success=False, content=None, error=f"No MCP server: {server_name}")

        return await client.call_tool(actual_tool, arguments)
