"""
app.py — FastAPI enterprise application entry point.

Exposes REST endpoints for all enterprise AI capabilities.
The orchestrator handles all routing; this layer is pure HTTP plumbing.

Run::

    uvicorn src.enterprise_app.app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.enterprise_app.orchestrator import EnterpriseOrchestrator, EnterpriseRequest, Intent
from src.enterprise_app.config import config, validate_config

logging.basicConfig(
    level=config.log_level,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

orchestrator = EnterpriseOrchestrator(config)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialise orchestrator. Shutdown: clean up agents."""
    logger.info("Starting Enterprise AI Application …")
    validate_config()   # fail fast if .env is missing required vars
    await orchestrator.initialise()
    yield
    logger.info("Shutting down …")
    await orchestrator.shutdown()


app = FastAPI(
    title="Azure AI-103 Enterprise Application",
    description=(
        "Production-grade AI application covering all AI-103 learning paths. "
        "Generative AI · Agents · Language & Speech · Vision & Knowledge."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / response schemas ────────────────────────────────────────────────

class QueryRequest(BaseModel):
    text: str = Field(..., description="User query or instruction", min_length=1, max_length=8000)
    intent: str | None = Field(None, description="Override intent detection")
    document_url: str | None = None
    image_url: str | None = None
    target_languages: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    answer: str
    intent_detected: str
    modules_used: list[str]
    responsible_ai: dict
    latency_ms: int
    citations: list[str]
    extracted_data: dict | None
    image_urls: list[str]
    error: str | None


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", summary="Health check")
async def health():
    return {"status": "healthy", "orchestrator_ready": orchestrator._ready}


@app.post("/query", response_model=QueryResponse, summary="Process any enterprise AI query")
async def query(request: QueryRequest):
    """
    Main endpoint — routes to the appropriate AI module based on intent.

    Supports: knowledge queries (RAG), agent tasks, text analysis,
    translation, document extraction, image analysis, image generation.
    """
    try:
        intent_override = Intent(request.intent) if request.intent else None
        enterprise_req = EnterpriseRequest(
            text=request.text,
            intent=intent_override,
            document_url=request.document_url,
            image_url=request.image_url,
            target_languages=request.target_languages,
            metadata=request.metadata,
        )
        response = await orchestrator.process(enterprise_req)
        return QueryResponse(
            answer=response.answer,
            intent_detected=response.intent_detected.value,
            modules_used=response.modules_used,
            responsible_ai=response.responsible_ai,
            latency_ms=response.latency_ms,
            citations=response.citations,
            extracted_data=response.extracted_data,
            image_urls=response.image_urls,
            error=response.error,
        )
    except Exception as exc:
        logger.exception("Unhandled error in /query")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ingest", summary="Ingest documents into the knowledge base")
async def ingest(
    title: str,
    source: str,
    category: str = "general",
    file: UploadFile = File(...),
):
    """Upload a document to the RAG knowledge base."""
    try:
        import asyncio
        content = (await file.read()).decode("utf-8", errors="ignore")
        doc = {
            "id": file.filename or "upload",
            "title": title,
            "content": content,
            "source": source,
            "category": category,
        }
        count = await asyncio.to_thread(orchestrator.rag.ingest_documents, [doc])
        return {"status": "ok", "chunks_indexed": count}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/analyse/text", summary="NLP analysis (sentiment, entities, key phrases)")
async def analyse_text(request: QueryRequest):
    req = EnterpriseRequest(text=request.text, intent=Intent.TEXT_ANALYSIS)
    response = await orchestrator.process(req)
    return {"analysis": response.answer, "latency_ms": response.latency_ms}


@app.post("/translate", summary="Translate text to one or more languages")
async def translate(request: QueryRequest):
    req = EnterpriseRequest(
        text=request.text,
        intent=Intent.TRANSLATE,
        target_languages=request.target_languages or ["fr", "de", "es"],
    )
    response = await orchestrator.process(req)
    return {"translations": response.answer, "latency_ms": response.latency_ms}


@app.post("/extract/document", summary="Extract structured data from a document URL")
async def extract_document(document_url: str, model: str = "prebuilt-layout"):
    req = EnterpriseRequest(
        text=f"Extract all structured data using model {model}",
        intent=Intent.DOCUMENT_EXTRACT,
        document_url=document_url,
    )
    response = await orchestrator.process(req)
    return {
        "summary": response.answer,
        "extracted_data": response.extracted_data,
        "latency_ms": response.latency_ms,
    }


@app.post("/generate/image", summary="Generate an image from a text prompt (DALL-E 3)")
async def generate_image(prompt: str, size: str = "1024x1024", quality: str = "standard"):
    req = EnterpriseRequest(text=prompt, intent=Intent.IMAGE_GENERATE)
    response = await orchestrator.process(req)
    return {
        "image_urls": response.image_urls,
        "answer": response.answer,
        "latency_ms": response.latency_ms,
    }


@app.get("/search/index/status", summary="Knowledge base index status")
async def index_status():
    try:
        stats = orchestrator.rag.search_client.get_document_count()
        return {"status": "healthy", "document_count": stats}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}
