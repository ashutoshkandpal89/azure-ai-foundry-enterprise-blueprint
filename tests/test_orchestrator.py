"""
test_orchestrator.py — Integration tests for the Enterprise Orchestrator.

Covers all four AI-103 learning paths and the Responsible AI layer.
All tests mock Azure calls so the suite runs fully offline in CI.

Run::

    pytest tests/ -v --asyncio-mode=auto
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.enterprise_app.orchestrator import (
    EnterpriseOrchestrator, EnterpriseRequest, Intent, EnterpriseResponse,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_config():
    cfg = MagicMock()
    cfg.responsible_ai_enabled = False          # disable for most unit tests
    cfg.foundry.endpoint = "https://mock.foundry.azure.com"
    cfg.foundry.subscription_id = "mock-sub"
    cfg.foundry.resource_group = "mock-rg"
    cfg.foundry.project = "mock-project"
    cfg.openai.endpoint = "https://mock.openai.azure.com"
    cfg.openai.api_key = "mock-key"
    cfg.openai.api_version = "2024-12-01-preview"
    cfg.openai.chat_deployment = "gpt-4o"
    cfg.openai.embedding_deployment = "text-embedding-3-large"
    cfg.openai.image_deployment = "dall-e-3"
    cfg.search.endpoint = "https://mock.search.windows.net"
    cfg.search.key = "mock-key"
    cfg.search.index = "test-index"
    cfg.language.endpoint = "https://mock.language.azure.com"
    cfg.language.key = "mock-key"
    cfg.speech.key = "mock-key"
    cfg.speech.region = "eastus"
    cfg.speech.voice = "en-US-AvaMultilingualNeural"
    cfg.translator.key = "mock-key"
    cfg.translator.region = "eastus"
    cfg.translator.endpoint = "https://api.cognitive.microsofttranslator.com"
    cfg.document_intelligence.endpoint = "https://mock.di.azure.com"
    cfg.document_intelligence.key = "mock-key"
    cfg.content_safety.endpoint = "https://mock.cs.azure.com"
    cfg.content_safety.key = "mock-key"
    cfg.content_understanding.endpoint = "https://mock.cu.azure.com"
    cfg.content_understanding.key = "mock-key"
    return cfg


# ── Intent detection tests ────────────────────────────────────────────────────

class TestIntentDetection:
    """Tests for rule-based intent detection — no Azure calls."""

    def setup_method(self):
        with patch.object(EnterpriseOrchestrator, "__init__", lambda s, c: None):
            self.orch = object.__new__(EnterpriseOrchestrator)
            self.orch.cfg = MagicMock()

    def _detect(self, text, doc_url=None, image_url=None, langs=None):
        req = EnterpriseRequest(
            text=text,
            document_url=doc_url,
            image_url=image_url,
            target_languages=langs or [],
        )
        return self.orch._detect_intent(req)

    def test_knowledge_query(self):
        assert self._detect("What is our company leave policy?") == Intent.KNOWLEDGE_QUERY

    def test_image_generate(self):
        assert self._detect("Generate image of a futuristic city skyline") == Intent.IMAGE_GENERATE

    def test_document_extract_from_url(self):
        assert self._detect("Extract data", doc_url="https://example.com/invoice.pdf") == Intent.DOCUMENT_EXTRACT

    def test_translate_from_target_languages(self):
        assert self._detect("Hello world", langs=["fr"]) == Intent.TRANSLATE

    def test_text_analysis(self):
        assert self._detect("Analyse the sentiment of this customer review") == Intent.TEXT_ANALYSIS

    def test_agent_task(self):
        assert self._detect("Research and summarise the latest Azure AI announcements") == Intent.AGENT_TASK

    def test_image_analyse_from_image_url(self):
        assert self._detect("Describe this photo", image_url="https://example.com/photo.jpg") == Intent.IMAGE_ANALYSE


# ── RAG pipeline tests ────────────────────────────────────────────────────────

class TestRAGPipeline:
    """Tests for chunking and retrieval logic (offline)."""

    def setup_method(self):
        from src.generative_ai.rag_pipeline import RAGPipeline
        with (
            patch("src.generative_ai.rag_pipeline.AzureOpenAI"),
            patch("src.generative_ai.rag_pipeline.SearchClient"),
            patch("src.generative_ai.rag_pipeline.SearchIndexClient"),
        ):
            self.rag = RAGPipeline(
                search_endpoint="https://mock.search.windows.net",
                search_key="mock",
                index_name="test",
                openai_endpoint="https://mock.openai.azure.com",
                openai_key="mock",
                api_version="2024-12-01-preview",
                chat_deployment="gpt-4o",
                embedding_deployment="text-embedding-3-large",
            )

    def test_chunk_text_single_chunk(self):
        short = "This is a short text that fits in one chunk."
        chunks = self.rag._chunk_text(short, chunk_size=200)
        assert len(chunks) == 1
        assert chunks[0] == short

    def test_chunk_text_multiple_chunks(self):
        long_text = " ".join(["word"] * 500)
        chunks = self.rag._chunk_text(long_text, chunk_size=100, overlap=20)
        assert len(chunks) > 1

    def test_chunk_text_no_empty_chunks(self):
        text = " ".join([f"word{i}" for i in range(200)])
        chunks = self.rag._chunk_text(text, chunk_size=100, overlap=30)
        assert all(len(c) > 0 for c in chunks)

    def test_ask_returns_no_docs_message_when_empty(self):
        self.rag.retrieve = MagicMock(return_value=[])
        result = self.rag.ask("test query")
        assert "No relevant documents" in result["answer"]
        assert result["grounded"] is False


# ── Responsible AI tests ──────────────────────────────────────────────────────

class TestResponsibleAI:

    def setup_method(self):
        from src.generative_ai.responsible_ai import ResponsibleAILayer
        with (
            patch("src.generative_ai.responsible_ai.ContentSafetyClient"),
            patch("src.generative_ai.responsible_ai.TextAnalyticsClient"),
            patch("src.generative_ai.responsible_ai.AzureOpenAI"),
        ):
            self.rai = ResponsibleAILayer(
                content_safety_endpoint="https://mock.cs.azure.com",
                content_safety_key="mock",
                language_endpoint="https://mock.lang.azure.com",
                language_key="mock",
                openai_endpoint="https://mock.oai.azure.com",
                openai_key="mock",
                openai_api_version="2024-12-01-preview",
                chat_deployment="gpt-4o",
            )

    def test_safe_content_passes(self):
        mock_response = MagicMock()
        mock_response.categories_analysis = []
        self.rai.content_safety.analyze_text = MagicMock(return_value=mock_response)
        result = self.rai.check_content_safety("What is the weather today?")
        assert result.is_safe

    def test_blocked_content_fails(self):
        mock_cat = MagicMock()
        mock_cat.category = "Hate"
        mock_cat.severity = 6
        mock_response = MagicMock()
        mock_response.categories_analysis = [mock_cat]
        self.rai.content_safety.analyze_text = MagicMock(return_value=mock_response)
        result = self.rai.check_content_safety("harmful content")
        assert not result.is_safe
        assert "Hate" in result.blocked_categories


# ── MCP integration tests ─────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestMCPIntegration:

    async def test_initialize_returns_false_on_connection_error(self):
        from src.agents.mcp_integration import MCPClient
        client = MCPClient(server_url="https://invalid.endpoint.local", server_name="test")
        result = await client.initialize()
        assert result is False

    async def test_discover_tools_returns_empty_on_failure(self):
        from src.agents.mcp_integration import MCPClient
        client = MCPClient(server_url="https://invalid.endpoint.local", server_name="test")
        client._initialized = True
        tools = await client.discover_tools()
        assert tools == []

    async def test_as_function_definitions_empty_when_no_tools(self):
        from src.agents.mcp_integration import MCPClient
        client = MCPClient(server_url="https://mock", server_name="test")
        assert client.as_function_definitions() == []


# ── Language analytics tests ──────────────────────────────────────────────────

class TestLanguageAnalytics:

    def setup_method(self):
        from src.language_speech.language_speech import LanguageAnalytics
        with patch("src.language_speech.language_speech.TextAnalyticsClient"):
            self.lang = LanguageAnalytics(endpoint="https://mock", key="mock")

    def test_analyse_returns_safe_default_on_api_error(self):
        mock_sentiment = MagicMock(is_error=True)
        mock_entity = MagicMock(is_error=True, entities=[])
        mock_kp = MagicMock(is_error=True, key_phrases=[])

        self.lang.client.analyze_sentiment = MagicMock(return_value=[mock_sentiment])
        self.lang.client.recognize_entities = MagicMock(return_value=[mock_entity])
        self.lang.client.extract_key_phrases = MagicMock(return_value=[mock_kp])

        result = self.lang.analyse("test text")
        assert result.sentiment == "unknown"
        assert result.entities == []


# ── End-to-end orchestrator flow ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_orchestrator_knowledge_query_e2e(mock_config):
    """
    End-to-end: knowledge query → RAG → Responsible AI → EnterpriseResponse.
    All Azure calls mocked.
    """
    with (
        patch("src.enterprise_app.orchestrator.RAGPipeline") as MockRAG,
        patch("src.enterprise_app.orchestrator.ResponsibleAILayer") as MockRAI,
        patch("src.enterprise_app.orchestrator.MultiAgentOrchestrator"),
        patch("src.enterprise_app.orchestrator.MCPRegistry"),
        patch("src.enterprise_app.orchestrator.LanguageAnalytics"),
        patch("src.enterprise_app.orchestrator.SpeechServices"),
        patch("src.enterprise_app.orchestrator.Translator"),
        patch("src.enterprise_app.orchestrator.ImageGenerator"),
        patch("src.enterprise_app.orchestrator.VisionEnabledApp"),
        patch("src.enterprise_app.orchestrator.DocumentIntelligence"),
        patch("src.enterprise_app.orchestrator.KnowledgeMiningPipeline"),
    ):
        mock_config.responsible_ai_enabled = True
        orch = EnterpriseOrchestrator(mock_config)
        orch._ready = True

        orch.rag.ask = MagicMock(return_value={
            "answer": "The leave policy allows 25 days per year.",
            "citations": ["hr-policy.pdf"],
            "retrieved_docs": [{"content": "25 days annual leave", "source": "hr-policy.pdf"}],
        })
        orch.rai.validate_request = MagicMock(return_value=(True, ""))
        orch.rai.validate_response = MagicMock(
            return_value=(True, {"grounded": True, "groundedness_score": 0.95})
        )

        request = EnterpriseRequest(text="What is the leave policy?", intent=Intent.KNOWLEDGE_QUERY)
        response = await orch.process(request)

        assert response.intent_detected == Intent.KNOWLEDGE_QUERY
        assert "leave policy" in response.answer.lower()
        assert "rag_pipeline" in response.modules_used
        assert response.error is None
        assert response.responsible_ai.get("grounded") is True


@pytest.mark.asyncio
async def test_orchestrator_content_blocked(mock_config):
    """Responsible AI gate should block unsafe input and return an error response."""
    with (
        patch("src.enterprise_app.orchestrator.RAGPipeline"),
        patch("src.enterprise_app.orchestrator.ResponsibleAILayer"),
        patch("src.enterprise_app.orchestrator.MultiAgentOrchestrator"),
        patch("src.enterprise_app.orchestrator.MCPRegistry"),
        patch("src.enterprise_app.orchestrator.LanguageAnalytics"),
        patch("src.enterprise_app.orchestrator.SpeechServices"),
        patch("src.enterprise_app.orchestrator.Translator"),
        patch("src.enterprise_app.orchestrator.ImageGenerator"),
        patch("src.enterprise_app.orchestrator.VisionEnabledApp"),
        patch("src.enterprise_app.orchestrator.DocumentIntelligence"),
        patch("src.enterprise_app.orchestrator.KnowledgeMiningPipeline"),
    ):
        mock_config.responsible_ai_enabled = True
        orch = EnterpriseOrchestrator(mock_config)
        orch._ready = True
        orch.rai.validate_request = MagicMock(return_value=(False, "Hate content detected"))

        response = await orch.process(EnterpriseRequest(text="harmful input"))
        assert response.error is not None
        assert response.responsible_ai.get("blocked") is True
