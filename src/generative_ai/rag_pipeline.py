"""
rag_pipeline.py — Retrieval-Augmented Generation pipeline.

Full cycle: document ingestion → chunking → embedding →
vector indexing → hybrid retrieval → grounded generation.

AI-103 alignment: Day 1 — Generative AI foundations (LP1)
Exam area: Implement generative AI and agentic solutions (30-35%)
"""

import logging
from typing import Any
from openai import AzureOpenAI
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex, SimpleField, SearchableField, SearchFieldDataType,
    VectorSearch, HnswAlgorithmConfiguration, VectorSearchProfile,
    SearchField, SemanticConfiguration, SemanticSearch, SemanticPrioritizedFields,
    SemanticField,
)
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Enterprise RAG pipeline using Azure AI Search (vector + semantic hybrid)
    and Azure OpenAI for embeddings and generation.

    Pattern: Ingest → Chunk → Embed → Index → Retrieve → Generate
    """

    def __init__(self, search_endpoint: str, search_key: str, index_name: str,
                 openai_endpoint: str, openai_key: str, api_version: str,
                 chat_deployment: str, embedding_deployment: str):
        self.index_name = index_name
        self.chat_deployment = chat_deployment
        self.embedding_deployment = embedding_deployment

        # Azure AI Search clients
        credential = AzureKeyCredential(search_key)
        self.index_client = SearchIndexClient(endpoint=search_endpoint, credential=credential)
        self.search_client = SearchClient(
            endpoint=search_endpoint, index_name=index_name, credential=credential
        )

        # Azure OpenAI client (via Foundry endpoint)
        self.openai_client = AzureOpenAI(
            azure_endpoint=openai_endpoint,
            api_key=openai_key,
            api_version=api_version,
        )

    # ── Index management ────────────────────────────────────────────────────

    def create_index(self) -> None:
        """
        Creates the vector + semantic search index.
        Uses HNSW algorithm for approximate nearest-neighbour vector search.
        """
        fields = [
            SimpleField(name="id", type=SearchFieldDataType.String, key=True),
            SearchableField(name="title", type=SearchFieldDataType.String),
            SearchableField(name="content", type=SearchFieldDataType.String),
            SimpleField(name="source", type=SearchFieldDataType.String, filterable=True),
            SimpleField(name="category", type=SearchFieldDataType.String, filterable=True, facetable=True),
            SearchField(
                name="content_vector",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=3072,           # text-embedding-3-large
                vector_search_profile_name="hnsw-profile",
            ),
        ]

        vector_search = VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
            profiles=[VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw-config")],
        )

        semantic_config = SemanticConfiguration(
            name="semantic-config",
            prioritized_fields=SemanticPrioritizedFields(
                title_field=SemanticField(field_name="title"),
                content_fields=[SemanticField(field_name="content")],
            ),
        )

        index = SearchIndex(
            name=self.index_name,
            fields=fields,
            vector_search=vector_search,
            semantic_search=SemanticSearch(configurations=[semantic_config]),
        )
        self.index_client.create_or_update_index(index)
        logger.info("Search index '%s' created/updated.", self.index_name)

    # ── Ingestion ───────────────────────────────────────────────────────────

    def ingest_documents(self, documents: list[dict[str, Any]]) -> int:
        """
        Chunks, embeds, and uploads documents to the search index.
        Each document: {"id", "title", "content", "source", "category"}
        Returns number of documents indexed.
        """
        docs_with_vectors = []
        for doc in documents:
            chunks = self._chunk_text(doc["content"])
            for i, chunk in enumerate(chunks):
                embedding = self._embed(chunk)
                docs_with_vectors.append({
                    "id": f"{doc['id']}-{i}",
                    "title": doc["title"],
                    "content": chunk,
                    "source": doc.get("source", ""),
                    "category": doc.get("category", "general"),
                    "content_vector": embedding,
                })

        result = self.search_client.upload_documents(documents=docs_with_vectors)
        succeeded = sum(1 for r in result if r.succeeded)
        logger.info("Indexed %d chunks from %d documents.", succeeded, len(documents))
        return succeeded

    def _chunk_text(self, text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
        """
        Sliding-window chunking. Respects sentence boundaries where possible.
        chunk_size / overlap are in characters — tune for your content type.
        """
        words = text.split()
        chunks, current, length = [], [], 0
        for word in words:
            current.append(word)
            length += len(word) + 1
            if length >= chunk_size:
                chunks.append(" ".join(current))
                # retain overlap words for context continuity
                overlap_words = current[-(overlap // 6):]
                current, length = overlap_words, sum(len(w) + 1 for w in overlap_words)
        if current:
            chunks.append(" ".join(current))
        return chunks

    def _embed(self, text: str) -> list[float]:
        """Generates embedding vector using Azure OpenAI."""
        response = self.openai_client.embeddings.create(
            model=self.embedding_deployment, input=text
        )
        return response.data[0].embedding

    # ── Retrieval ───────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 5, category_filter: str | None = None) -> list[dict]:
        """
        Hybrid retrieval: keyword BM25 + vector similarity + semantic reranking.
        This is the recommended enterprise pattern for highest-quality retrieval.
        """
        query_vector = self._embed(query)
        vector_query = VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=top_k * 2,          # over-retrieve, then rerank
            fields="content_vector",
        )

        filter_expr = f"category eq '{category_filter}'" if category_filter else None

        results = self.search_client.search(
            search_text=query,                        # BM25 keyword component
            vector_queries=[vector_query],            # vector component
            query_type="semantic",
            semantic_configuration_name="semantic-config",
            filter=filter_expr,
            top=top_k,
            select=["id", "title", "content", "source", "category"],
        )

        return [
            {
                "id": r["id"],
                "title": r["title"],
                "content": r["content"],
                "source": r["source"],
                "score": r["@search.reranker_score"] or r["@search.score"],
            }
            for r in results
        ]

    # ── Generation ──────────────────────────────────────────────────────────

    def generate(
        self,
        query: str,
        retrieved_docs: list[dict],
        system_prompt: str | None = None,
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        """
        Grounded generation: builds context from retrieved docs,
        instructs the model to cite sources and refuse speculation.

        Returns dict with: answer, citations, grounded (bool)
        """
        context = "\n\n".join(
            f"[{i+1}] SOURCE: {d['source']}\n{d['content']}"
            for i, d in enumerate(retrieved_docs)
        )

        default_system = (
            "You are an enterprise knowledge assistant. "
            "Answer ONLY using the provided context. "
            "If the context does not contain the answer, say so — do not speculate. "
            "Cite sources as [1], [2], etc."
        )

        messages = [
            {"role": "system", "content": system_prompt or default_system},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ]

        response = self.openai_client.chat.completions.create(
            model=self.chat_deployment,
            messages=messages,
            temperature=temperature,
            max_tokens=1024,
        )

        answer = response.choices[0].message.content
        citations = [d["source"] for d in retrieved_docs]

        return {
            "answer": answer,
            "citations": citations,
            "retrieved_docs": retrieved_docs,
            "grounded": True,                        # evaluated further by responsible_ai.py
            "tokens_used": response.usage.total_tokens,
        }

    # ── Full pipeline ────────────────────────────────────────────────────────

    def ask(self, query: str, category_filter: str | None = None) -> dict[str, Any]:
        """
        One-call RAG: retrieve then generate.
        Entry point for the enterprise orchestrator.
        """
        docs = self.retrieve(query, top_k=5, category_filter=category_filter)
        if not docs:
            return {"answer": "No relevant documents found for your query.", "citations": [], "grounded": False}
        return self.generate(query, docs)
