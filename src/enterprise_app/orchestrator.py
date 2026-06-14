"""
orchestrator.py — Enterprise AI Orchestrator.

Capstone integration layer wiring all four AI-103 learning paths into a single
intelligent routing engine.

Intent routing map:
  ┌──────────────────────────────────────────────────────────────┐
  │                    ENTERPRISE ORCHESTRATOR                   │
  │   User request → Intent classifier → Route to module(s)     │
  │                                                              │
  │   KNOWLEDGE      → RAG pipeline          (Day 1 / LP1)      │
  │   AGENT_TASK     → Multi-agent system    (Day 2 / LP2)      │
  │   TEXT_ANALYSIS  → Language analytics    (Day 3 / LP3)      │
  │   TRANSLATE      → Translator            (Day 3 / LP3)      │
  │   DOCUMENT       → Document intelligence (Day 4 / LP4)      │
  │   IMAGE_ANALYSE  → Vision + multimodal   (Day 4 / LP4)      │
  │   IMAGE_GENERATE → DALL-E 3              (Day 4 / LP4)      │
  │   COMPLEX        → All modules in order                     │
  └──────────────────────────────────────────────────────────────┘

Every response passes through the Responsible AI layer (content safety +
groundedness + PII detection) before reaching the caller.

AI-103 alignment: All Learning Paths — enterprise integration capstone.
Exam areas: Plan and manage Azure AI (25-30%) + Implement generative AI and
            agentic solutions (30-35%)
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.enterprise_app.config import AppConfig, config
from src.generative_ai.rag_pipeline import RAGPipeline
from src.generative_ai.responsible_ai import ResponsibleAILayer
from src.agents.multi_agent_orchestrator import MultiAgentOrchestrator, AgentRole
from src.agents.mcp_integration import MCPRegistry
from src.language_speech.language_speech import (
    LanguageAnalytics, SpeechServices, Translator,
)
from src.vision_knowledge.vision_knowledge import (
    ImageGenerator, VisionEnabledApp, DocumentIntelligence, KnowledgeMiningPipeline,
)

logger = logging.getLogger(__name__)


# ── Domain enums & data classes ───────────────────────────────────────────────

class Intent(str, Enum):
    KNOWLEDGE_QUERY  = "knowledge_query"   # RAG: answer from documents
    AGENT_TASK       = "agent_task"        # Multi-agent complex task
    TEXT_ANALYSIS    = "text_analysis"     # Language analytics
    TRANSLATE        = "translate"         # Translation
    DOCUMENT_EXTRACT = "document_extract"  # Document Intelligence
    IMAGE_ANALYSE    = "image_analyse"     # Vision + multimodal
    IMAGE_GENERATE   = "image_generate"    # DALL-E image generation
    COMPLEX          = "complex"           # Multi-capability workflow
    UNKNOWN          = "unknown"


@dataclass
class EnterpriseRequest:
    text: str
    intent: Intent | None = None           # auto-detected when None
    language: str = "en"
    document_url: str | None = None
    image_url: str | None = None
    target_languages: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EnterpriseResponse:
    answer: str
    intent_detected: Intent
    modules_used: list[str]
    responsible_ai: dict
    latency_ms: int
    citations: list[str] = field(default_factory=list)
    extracted_data: dict | None = None
    image_urls: list[str] = field(default_factory=list)
    agent_trace: list | None = None
    error: str | None = None


# ── Orchestrator ──────────────────────────────────────────────────────────────

class EnterpriseOrchestrator:
    """
    Top-level enterprise orchestrator.

    Instantiate once at application startup; safe for concurrent async requests.

    Usage::

        orch = EnterpriseOrchestrator(config)
        await orch.initialise()
        resp = await orch.process(EnterpriseRequest(text="What is our Q3 revenue?"))
        await orch.shutdown()
    """

    def __init__(self, cfg: AppConfig = config) -> None:
        self.cfg = cfg
        self._ready = False

        # Day 1 — Generative AI / RAG
        self.rag = RAGPipeline(
            search_endpoint=cfg.search.endpoint,
            search_key=cfg.search.key,
            index_name=cfg.search.index,
            openai_endpoint=cfg.openai.endpoint,
            openai_key=cfg.openai.api_key,
            api_version=cfg.openai.api_version,
            chat_deployment=cfg.openai.chat_deployment,
            embedding_deployment=cfg.openai.embedding_deployment,
        )

        # Day 1 — Responsible AI layer
        self.rai = ResponsibleAILayer(
            content_safety_endpoint=cfg.content_safety.endpoint,
            content_safety_key=cfg.content_safety.key,
            language_endpoint=cfg.language.endpoint,
            language_key=cfg.language.key,
            openai_endpoint=cfg.openai.endpoint,
            openai_key=cfg.openai.api_key,
            openai_api_version=cfg.openai.api_version,
            chat_deployment=cfg.openai.chat_deployment,
        )

        # Day 2 — Multi-agent orchestration
        self.agents = MultiAgentOrchestrator(
            foundry_endpoint=cfg.foundry.endpoint,
            subscription_id=cfg.foundry.subscription_id,
            resource_group=cfg.foundry.resource_group,
            project_name=cfg.foundry.project,
            model=cfg.openai.chat_deployment,
        )

        # Day 2 — MCP registry
        self.mcp = MCPRegistry()

        # Day 3 — Language analytics
        self.language = LanguageAnalytics(
            endpoint=cfg.language.endpoint,
            key=cfg.language.key,
        )

        # Day 3 — Speech services
        self.speech = SpeechServices(
            speech_key=cfg.speech.key,
            speech_region=cfg.speech.region,
            voice=cfg.speech.voice,
        )

        # Day 3 — Translator
        self.translator = Translator(
            key=cfg.translator.key,
            region=cfg.translator.region,
            endpoint=cfg.translator.endpoint,
        )

        # Day 4 — Image generation
        self.image_gen = ImageGenerator(
            openai_endpoint=cfg.openai.endpoint,
            openai_key=cfg.openai.api_key,
            api_version=cfg.openai.api_version,
            deployment=cfg.openai.image_deployment,
        )

        # Day 4 — Vision app
        self.vision = VisionEnabledApp(
            openai_endpoint=cfg.openai.endpoint,
            openai_key=cfg.openai.api_key,
            api_version=cfg.openai.api_version,
            deployment=cfg.openai.chat_deployment,
        )

        # Day 4 — Document Intelligence
        self.doc_intel = DocumentIntelligence(
            endpoint=cfg.document_intelligence.endpoint,
            key=cfg.document_intelligence.key,
        )

        # Day 4 — Knowledge mining
        self.knowledge_mining = KnowledgeMiningPipeline(
            search_endpoint=cfg.search.endpoint,
            search_key=cfg.search.key,
        )

    async def initialise(self) -> None:
        """
        Warm up all services. Call once at startup.
        Provisions Azure AI agents and connects MCP servers.
        """
        logger.info("Initialising Enterprise AI Orchestrator …")
        await self.agents.initialise(roles=[
            AgentRole.SUPERVISOR,
            AgentRole.RESEARCH,
            AgentRole.DOCUMENT,
            AgentRole.ANALYTICS,
            AgentRole.COMMUNICATION,
        ])
        await self.mcp.register_all_known()
        self._ready = True
        logger.info("Orchestrator ready.")

    # ── Intent detection ──────────────────────────────────────────────────────

    def _detect_intent(self, request: EnterpriseRequest) -> Intent:
        """
        Rule-based intent detection.

        Replace with a fine-tuned classifier or structured LLM call for
        production workloads where accuracy matters more than latency.
        """
        text_lower = request.text.lower()

        # Explicit structural signals take priority
        if request.document_url and not request.image_url:
            return Intent.DOCUMENT_EXTRACT
        if request.image_url and "generate" not in text_lower:
            return Intent.IMAGE_ANALYSE
        if request.target_languages:
            return Intent.TRANSLATE

        # Text-based signals (ordered by specificity)
        _IMAGE_GEN = {"generate image", "create image", "draw", "visualise", "picture of", "illustration of"}
        _AGENT     = {"research and", "analyse and write", "find and summarise", "compare", "investigate", "create a report"}
        _DOC       = {"extract", "parse", "invoice", "receipt", "form", "from document"}
        _ANALYSIS  = {"sentiment", "entities", "key phrases", "analyse this text", "classify"}
        _TRANSLATE = {"translate", "in french", "in spanish", "in german", "in hindi"}
        _KNOWLEDGE = {"what is", "how does", "explain", "tell me about", "find", "search", "what are"}

        if any(s in text_lower for s in _IMAGE_GEN):
            return Intent.IMAGE_GENERATE
        if any(s in text_lower for s in _AGENT):
            return Intent.AGENT_TASK
        if any(s in text_lower for s in _DOC):
            return Intent.DOCUMENT_EXTRACT
        if any(s in text_lower for s in _ANALYSIS):
            return Intent.TEXT_ANALYSIS
        if any(s in text_lower for s in _TRANSLATE):
            return Intent.TRANSLATE
        if any(s in text_lower for s in _KNOWLEDGE):
            return Intent.KNOWLEDGE_QUERY

        return Intent.AGENT_TASK   # default: agents handle anything complex

    # ── Main entry point ──────────────────────────────────────────────────────

    async def process(self, request: EnterpriseRequest) -> EnterpriseResponse:
        """
        Single entry point for all enterprise AI requests.

        Pipeline:
          1. Detect intent
          2. Responsible AI gate (input)
          3. Route to capability module
          4. Responsible AI gate (output)
          5. Return EnterpriseResponse
        """
        if not self._ready:
            raise RuntimeError("Orchestrator not initialised — call await initialise() first.")

        start = time.monotonic()
        intent = request.intent or self._detect_intent(request)
        modules_used: list[str] = []
        rai_metadata: dict = {}

        # Input gate
        if self.cfg.responsible_ai_enabled:
            allowed, reason = self.rai.validate_request(request.text)
            if not allowed:
                return EnterpriseResponse(
                    answer=f"Request blocked by content policy: {reason}",
                    intent_detected=intent,
                    modules_used=["responsible_ai"],
                    responsible_ai={"blocked": True, "reason": reason},
                    latency_ms=int((time.monotonic() - start) * 1000),
                    error=reason,
                )

        # Route
        _HANDLERS = {
            Intent.KNOWLEDGE_QUERY:  (self._handle_knowledge_query,  "rag_pipeline"),
            Intent.AGENT_TASK:       (self._handle_agent_task,        "multi_agent_orchestrator"),
            Intent.TEXT_ANALYSIS:    (self._handle_text_analysis,     "language_analytics"),
            Intent.TRANSLATE:        (self._handle_translation,       "translator"),
            Intent.DOCUMENT_EXTRACT: (self._handle_document_extract,  "document_intelligence"),
            Intent.IMAGE_ANALYSE:    (self._handle_image_analysis,    "vision_app"),
            Intent.IMAGE_GENERATE:   (self._handle_image_generation,  "image_generator"),
            Intent.COMPLEX:          (self._handle_complex_workflow,  "multi_module"),
        }
        handler, module_label = _HANDLERS.get(intent, (self._handle_agent_task, "multi_agent_orchestrator"))
        modules_used.append(module_label)

        try:
            result: dict = await handler(request)
        except Exception as exc:
            logger.exception("Module error for intent %s", intent)
            return EnterpriseResponse(
                answer="An error occurred processing your request. Please try again.",
                intent_detected=intent,
                modules_used=modules_used,
                responsible_ai={},
                latency_ms=int((time.monotonic() - start) * 1000),
                error=str(exc),
            )

        # Output gate
        answer_text = result.get("answer", "")
        if self.cfg.responsible_ai_enabled and answer_text:
            approved, rai_metadata = self.rai.validate_response(
                answer_text, result.get("retrieved_docs", [])
            )
            if not approved:
                answer_text = "Response withheld by content policy."

        latency_ms = int((time.monotonic() - start) * 1000)
        logger.info(
            "Request processed | intent=%s | modules=%s | latency=%dms",
            intent.value, modules_used, latency_ms,
        )
        return EnterpriseResponse(
            answer=answer_text or result.get("answer", ""),
            intent_detected=intent,
            modules_used=modules_used,
            responsible_ai=rai_metadata,
            latency_ms=latency_ms,
            citations=result.get("citations", []),
            extracted_data=result.get("extracted_data"),
            image_urls=result.get("image_urls", []),
            agent_trace=result.get("agent_trace"),
        )

    # ── Module handlers ───────────────────────────────────────────────────────

    async def _handle_knowledge_query(self, req: EnterpriseRequest) -> dict:
        return await asyncio.to_thread(self.rag.ask, req.text)

    async def _handle_agent_task(self, req: EnterpriseRequest) -> dict:
        result = await self.agents.run(req.text)
        return {
            "answer": result.final_answer,
            "agent_trace": [
                {
                    "sender": m.sender.value,
                    "recipient": m.recipient.value,
                    "task": m.task,
                    "result": m.result,
                }
                for m in result.agent_trace
            ],
        }

    async def _handle_text_analysis(self, req: EnterpriseRequest) -> dict:
        analysis = await asyncio.to_thread(self.language.analyse, req.text, True)
        parts = [
            f"Sentiment: {analysis.sentiment} "
            f"(positive: {analysis.confidence.get('positive', 0):.0%}, "
            f"negative: {analysis.confidence.get('negative', 0):.0%})",
            f"Key phrases: {', '.join(analysis.key_phrases[:8])}",
            "Entities: " + ", ".join(
                f"{e['text']} ({e['category']})" for e in analysis.entities[:5]
            ),
        ]
        if analysis.summary:
            parts.append(f"Summary: {analysis.summary}")
        return {"answer": "\n\n".join(parts)}

    async def _handle_translation(self, req: EnterpriseRequest) -> dict:
        targets = req.target_languages or ["fr", "de", "es"]
        result = await asyncio.to_thread(self.translator.translate, req.text, targets)
        lines = [f"**{lang.upper()}**: {text}" for lang, text in result.translations.items()]
        return {"answer": "\n".join(lines)}

    async def _handle_document_extract(self, req: EnterpriseRequest) -> dict:
        if not req.document_url:
            return {"answer": "No document URL provided for extraction."}
        extraction = await asyncio.to_thread(self.doc_intel.extract_layout, req.document_url)
        summary = (
            f"Extracted {len(extraction.fields)} fields, "
            f"{len(extraction.tables)} tables, "
            f"{len(extraction.paragraphs)} paragraphs. "
            f"Confidence: {extraction.confidence:.0%}"
        )
        return {
            "answer": summary,
            "extracted_data": {
                "fields": extraction.fields,
                "table_count": len(extraction.tables),
                "paragraph_count": len(extraction.paragraphs),
            },
        }

    async def _handle_image_analysis(self, req: EnterpriseRequest) -> dict:
        if not req.image_url:
            return {"answer": "No image URL provided for analysis."}
        answer = await asyncio.to_thread(self.vision.analyse_image_url, req.image_url, req.text)
        return {"answer": answer}

    async def _handle_image_generation(self, req: EnterpriseRequest) -> dict:
        results = await asyncio.to_thread(self.image_gen.generate, req.text)
        urls = [r.url for r in results if r.url]
        revised = results[0].revised_prompt if results else req.text
        return {
            "answer": f"Generated {len(urls)} image(s). Revised prompt: {revised}",
            "image_urls": urls,
        }

    async def _handle_complex_workflow(self, req: EnterpriseRequest) -> dict:
        """
        Multi-step enterprise workflow:
          1. Language analysis to deeply understand the request
          2. RAG retrieval for grounded context
          3. Agent synthesises with full context
        Ideal for competitive-intelligence reports, executive briefings, etc.
        """
        analysis = await asyncio.to_thread(self.language.analyse, req.text)
        enriched_query = req.text
        if analysis.key_phrases:
            enriched_query = f"{req.text} (focus on: {', '.join(analysis.key_phrases[:3])})"

        rag_result = await asyncio.to_thread(self.rag.ask, enriched_query)

        enriched_req = EnterpriseRequest(
            text=(
                f"{req.text}\n\n"
                f"Background knowledge:\n{rag_result.get('answer', '')}"
            ),
            metadata=req.metadata,
        )
        agent_result = await self._handle_agent_task(enriched_req)
        return {
            "answer": agent_result["answer"],
            "citations": rag_result.get("citations", []),
            "agent_trace": agent_result.get("agent_trace"),
        }

    async def shutdown(self) -> None:
        """Graceful shutdown: delete provisioned agents."""
        await self.agents.cleanup()
        logger.info("Orchestrator shutdown complete.")
