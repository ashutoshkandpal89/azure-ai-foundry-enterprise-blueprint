"""
multi_agent_orchestrator.py — Multi-agent orchestration using Microsoft Agent Framework.

Implements the Supervisor + Specialist pattern:
  • Supervisor agent routes tasks to specialist agents
  • Specialist agents: Research, Document, Analytics, Communication
  • Agents communicate via A2A (Agent-to-Agent) protocol
  • MCP tools provide external system connectivity
  • Shared memory context across the agent network

AI-103 alignment: Day 2 — LP2 Modules 6-9
Exam area: Implement generative AI and agentic solutions (30-35%)
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from azure.ai.agents import AgentsClient
from azure.ai.agents.models import (
    AgentThread,
    ThreadMessage,
    RunStatus,
    FunctionTool,
    ToolSet,
)
from azure.identity import DefaultAzureCredential

logger = logging.getLogger(__name__)


class AgentRole(str, Enum):
    SUPERVISOR    = "supervisor"
    RESEARCH      = "research"
    DOCUMENT      = "document"
    ANALYTICS     = "analytics"
    COMMUNICATION = "communication"


@dataclass
class AgentMessage:
    """A2A message format for inter-agent communication."""
    sender: AgentRole
    recipient: AgentRole
    task: str
    context: dict[str, Any] = field(default_factory=dict)
    result: str | None = None


@dataclass
class OrchestrationResult:
    final_answer: str
    agent_trace: list[AgentMessage]
    tools_called: list[str]
    total_tokens: int = 0


# ── Agent instructions ────────────────────────────────────────────────────────

_INSTRUCTIONS: dict[AgentRole, str] = {
    AgentRole.SUPERVISOR: (
        "You are the supervisor agent. Analyse the user request, "
        "decompose it into subtasks, and delegate to specialist agents. "
        "Synthesise their results into a final coherent answer. "
        "Pipeline order when applicable: Research → Document → Analytics → Communication."
    ),
    AgentRole.RESEARCH: (
        "You are the research agent. Retrieve accurate information "
        "from the knowledge base and external sources. Return factual, cited answers."
    ),
    AgentRole.DOCUMENT: (
        "You are the document agent. Extract, analyse, and summarise structured "
        "information from documents, forms, and files. Be precise and structured."
    ),
    AgentRole.ANALYTICS: (
        "You are the analytics agent. Analyse data, identify trends, "
        "and produce quantitative insights. Always show your reasoning."
    ),
    AgentRole.COMMUNICATION: (
        "You are the communication agent. Draft professional communications "
        "including emails, reports, and summaries based on provided content."
    ),
}


class SpecialistAgent:
    """
    A single specialist agent backed by Azure AI Agent Service.
    Wraps an Azure AI Project agent with a defined role, instructions, and toolset.
    """

    def __init__(
        self,
        role: AgentRole,
        client: AIProjectClient,
        model: str,
        tools: list[FunctionTool] | None = None,
        mcp_tools: list[dict] | None = None,
    ) -> None:
        self.role = role
        self.client = client
        self.model = model
        self._agent = None

        self.toolset = ToolSet()
        for tool in (tools or []):
            self.toolset.add(tool)
        # MCP tools are wired via mcp_integration.py at orchestrator level

    async def create(self) -> None:
        """Provisions the agent in Azure AI Agent Service."""
        self._agent = self.client.agents.create_agent(
            model=self.model,
            name=f"enterprise-{self.role.value}-agent",
            instructions=_INSTRUCTIONS[self.role],
            tools=self.toolset.definitions,
        )
        logger.info("Created agent: %s (%s)", self.role.value, self._agent.id)

    async def run(self, task: str, context: dict | None = None) -> str:
        """
        Executes a task on this agent.
        Creates a thread, posts the message, polls until complete, returns the result.
        """
        if not self._agent:
            await self.create()

        message = task
        if context:
            context_str = json.dumps(context, indent=2)
            message = f"Context from previous agents:\n{context_str}\n\nTask: {task}"

        thread: AgentThread = self.client.agents.create_thread()
        self.client.agents.create_message(
            thread_id=thread.id,
            role="user",
            content=message,
        )

        run = self.client.agents.create_and_process_run(
            thread_id=thread.id,
            agent_id=self._agent.id,
        )

        # Poll for completion
        while run.status in (RunStatus.QUEUED, RunStatus.IN_PROGRESS, RunStatus.REQUIRES_ACTION):
            await asyncio.sleep(1)
            run = self.client.agents.get_run(thread_id=thread.id, run_id=run.id)

            if run.status == RunStatus.REQUIRES_ACTION:
                tool_outputs = self._handle_tool_calls(run)
                run = self.client.agents.submit_tool_outputs_to_run(
                    thread_id=thread.id, run_id=run.id, tool_outputs=tool_outputs
                )

        if run.status != RunStatus.COMPLETED:
            logger.error("Agent run failed: %s — %s", run.status, run.last_error)
            return f"Agent {self.role.value} encountered an error: {run.last_error}"

        messages = self.client.agents.list_messages(thread_id=thread.id)
        last_msg: ThreadMessage = messages.data[0]
        return last_msg.content[0].text.value

    def _handle_tool_calls(self, run) -> list[dict]:
        outputs = []
        for call in run.required_action.submit_tool_outputs.tool_calls:
            fn_name = call.function.name
            fn_args = json.loads(call.function.arguments)
            logger.info("Tool call: %s(%s)", fn_name, fn_args)
            result = self._dispatch_tool(fn_name, fn_args)
            outputs.append({"tool_call_id": call.id, "output": json.dumps(result)})
        return outputs

    def _dispatch_tool(self, name: str, args: dict) -> Any:
        """Override or inject a tool registry for real tool dispatch."""
        return {"status": "called", "tool": name, "args": args}

    async def delete(self) -> None:
        if self._agent:
            self.client.agents.delete_agent(self._agent.id)
            logger.info("Deleted agent: %s", self.role.value)


class MultiAgentOrchestrator:
    """
    Enterprise multi-agent orchestration system.

    Architecture::

        User → Supervisor Agent → [Research, Document, Analytics, Communication]
                                           ↕ A2A messages
                               → Supervisor synthesises → User

    The supervisor decomposes intent, delegates in parallel where possible,
    and synthesises results into a final response.
    """

    def __init__(
        self,
        foundry_endpoint: str,
        subscription_id: str,
        resource_group: str,
        project_name: str,
        model: str = "gpt-4o",
    ) -> None:
        self.model = model
        # AgentsClient connects directly to the Foundry agents endpoint.
        # The endpoint format is: https://<hub>.services.ai.azure.com/api/projects/<project>
        agents_endpoint = foundry_endpoint.rstrip("/")
        self.client = AgentsClient(
            endpoint=agents_endpoint,
            credential=DefaultAzureCredential(),
        )
        self.agents: dict[AgentRole, SpecialistAgent] = {}
        self.trace: list[AgentMessage] = []

    async def initialise(self, roles: list[AgentRole] | None = None) -> None:
        """
        Provisions all specialist agents.
        Call once at application startup — not per-request.
        """
        roles = roles or list(AgentRole)
        for role in roles:
            agent = SpecialistAgent(role=role, client=self.client, model=self.model)
            await agent.create()
            self.agents[role] = agent
        logger.info("Orchestrator initialised with %d agents.", len(self.agents))

    async def run(self, user_request: str) -> OrchestrationResult:
        """
        Main orchestration entry point.
        Routes: supervisor decompose → specialists → supervisor synthesis.
        """
        self.trace = []
        tools_called: list[str] = []

        supervisor = self.agents.get(AgentRole.SUPERVISOR)
        if not supervisor:
            raise RuntimeError("Supervisor agent not initialised. Call initialise() first.")

        # Step 1: Supervisor decomposes the task
        decompose_prompt = (
            f"Analyse this request and respond with JSON listing which specialist agents "
            f"are needed and what task to give each one.\n"
            f"Available agents: {[r.value for r in AgentRole if r != AgentRole.SUPERVISOR]}\n"
            f'Format: {{"assignments": [{{"agent": "name", "task": "description"}}]}}\n\n'
            f"User request: {user_request}"
        )
        plan_raw = await supervisor.run(decompose_prompt)
        try:
            clean = plan_raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            plan = json.loads(clean)
            assignments = plan.get("assignments", [])
        except (json.JSONDecodeError, KeyError):
            logger.warning("Could not parse supervisor plan, defaulting to research agent.")
            assignments = [{"agent": "research", "task": user_request}]

        # Step 2: Execute specialist agents (sequentially — use asyncio.gather to parallelise)
        context_accumulator: dict[str, str] = {}

        for assignment in assignments:
            role_name = assignment.get("agent", "research")
            task = assignment.get("task", user_request)
            try:
                role = AgentRole(role_name)
            except ValueError:
                role = AgentRole.RESEARCH

            agent = self.agents.get(role)
            if not agent:
                logger.warning("Agent %s not available, skipping.", role_name)
                continue

            msg = AgentMessage(sender=AgentRole.SUPERVISOR, recipient=role, task=task)
            self.trace.append(msg)
            result = await agent.run(task, context=context_accumulator)
            msg.result = result
            context_accumulator[role.value] = result
            logger.info("Agent %s completed.", role.value)

        # Step 3: Supervisor synthesises
        synthesis_prompt = (
            f"Original user request: {user_request}\n\n"
            f"Results from specialist agents:\n"
            + "\n\n".join(f"[{role}]:\n{result}" for role, result in context_accumulator.items())
            + "\n\nSynthesize a complete, professional answer for the user."
        )
        final_answer = await supervisor.run(synthesis_prompt)
        self.trace.append(AgentMessage(
            sender=AgentRole.SUPERVISOR,
            recipient=AgentRole.SUPERVISOR,
            task="synthesis",
            result=final_answer,
        ))

        return OrchestrationResult(
            final_answer=final_answer,
            agent_trace=self.trace,
            tools_called=tools_called,
        )

    async def cleanup(self) -> None:
        """Delete all provisioned agents. Call at application shutdown."""
        for agent in self.agents.values():
            await agent.delete()
        self.agents.clear()
