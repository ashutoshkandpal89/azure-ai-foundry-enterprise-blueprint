"""
vision_knowledge.py — Vision AI, document intelligence, and knowledge mining.

Covers:
  • Image generation (DALL-E 3 via Foundry)
  • Azure Content Understanding (media + document analysis)
  • Document Intelligence (forms, invoices, custom models)
  • Azure AI Search knowledge mining (indexer + skillset pipeline)
  • Multimodal vision-enabled generative AI

AI-103 alignment: Day 4 — LP4 all modules
Exam area: Implement computer vision solutions (15-20%)
             Implement information extraction solutions (10-15%)
"""

import base64
import logging
from dataclasses import dataclass, field
from pathlib import Path
from openai import AzureOpenAI
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest, DocumentAnalysisFeature
from azure.search.documents.indexes import SearchIndexClient, SearchIndexerClient
from azure.search.documents.indexes.models import (
    SearchIndexer, SearchIndexerDataSourceConnection, SearchIndexerDataContainer,
    SearchIndexerSkillset, OcrSkill, MergeSkill, EntityRecognitionSkillV3,
    KeyPhraseExtractionSkill, InputFieldMappingEntry, OutputFieldMappingEntry,
    SearchIndexerDataSourceType,
)
from azure.core.credentials import AzureKeyCredential
import httpx

logger = logging.getLogger(__name__)


# ── Image generation ─────────────────────────────────────────────────────────

@dataclass
class ImageGenerationResult:
    url: str | None
    b64_json: str | None
    revised_prompt: str
    model: str = "dall-e-3"


class ImageGenerator:
    """
    DALL-E 3 image generation via Azure OpenAI / Microsoft Foundry.
    Supports prompt revision, quality/style control, and safety filtering.
    """

    def __init__(self, openai_endpoint: str, openai_key: str, api_version: str, deployment: str = "dall-e-3"):
        self.client = AzureOpenAI(
            azure_endpoint=openai_endpoint, api_key=openai_key, api_version=api_version
        )
        self.deployment = deployment

    def generate(
        self,
        prompt: str,
        size: str = "1024x1024",
        quality: str = "standard",         # standard | hd
        style: str = "vivid",              # vivid | natural
        n: int = 1,
        response_format: str = "url",      # url | b64_json
    ) -> list[ImageGenerationResult]:
        """
        Generates images from a text prompt.
        DALL-E 3 always revises the prompt for best results — check revised_prompt.
        """
        response = self.client.images.generate(
            model=self.deployment,
            prompt=prompt,
            size=size,
            quality=quality,
            style=style,
            n=n,
            response_format=response_format,
        )

        return [
            ImageGenerationResult(
                url=img.url if response_format == "url" else None,
                b64_json=img.b64_json if response_format == "b64_json" else None,
                revised_prompt=img.revised_prompt or prompt,
            )
            for img in response.data
        ]


# ── Multimodal vision application ────────────────────────────────────────────

class VisionEnabledApp:
    """
    Vision-enabled generative AI using GPT-4o multimodal capabilities.
    Analyses images + documents and generates grounded responses.
    """

    def __init__(self, openai_endpoint: str, openai_key: str, api_version: str, deployment: str = "gpt-4o"):
        self.client = AzureOpenAI(
            azure_endpoint=openai_endpoint, api_key=openai_key, api_version=api_version
        )
        self.deployment = deployment

    def analyse_image_url(self, image_url: str, question: str) -> str:
        """Analyses an image at a URL and answers a question about it."""
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}},
                        {"type": "text", "text": question},
                    ],
                }
            ],
            max_tokens=1024,
        )
        return response.choices[0].message.content

    def analyse_image_file(self, image_path: str, question: str) -> str:
        """Encodes a local image to base64 and analyses it."""
        ext = Path(image_path).suffix.lower().lstrip(".")
        mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "gif": "image/gif"}.get(ext, "image/jpeg")

        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        data_url = f"data:{mime};base64,{b64}"
        return self.analyse_image_url(data_url, question)

    def compare_images(self, image_urls: list[str], prompt: str) -> str:
        """Compares multiple images in a single multimodal prompt."""
        content = [
            {"type": "image_url", "image_url": {"url": url, "detail": "high"}}
            for url in image_urls
        ]
        content.append({"type": "text", "text": prompt})

        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=[{"role": "user", "content": content}],
            max_tokens=1024,
        )
        return response.choices[0].message.content


# ── Document Intelligence ────────────────────────────────────────────────────

@dataclass
class DocumentExtractionResult:
    model_used: str
    fields: dict[str, any]
    tables: list[dict]
    paragraphs: list[str]
    confidence: float


class DocumentIntelligence:
    """
    Azure AI Document Intelligence for structured extraction from documents.

    Pre-built models: prebuilt-invoice, prebuilt-receipt, prebuilt-layout,
                      prebuilt-businessCard, prebuilt-idDocument
    Custom models: train your own for proprietary document types.
    """

    def __init__(self, endpoint: str, key: str):
        self.client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(key),
        )

    def analyse_document(
        self,
        document_url: str | None = None,
        document_bytes: bytes | None = None,
        model_id: str = "prebuilt-layout",
        features: list[DocumentAnalysisFeature] | None = None,
    ) -> DocumentExtractionResult:
        """
        Analyses a document using the specified model.
        Provide either a URL or raw bytes.
        """
        if document_url:
            request = AnalyzeDocumentRequest(url_source=document_url)
        elif document_bytes:
            request = AnalyzeDocumentRequest(bytes_source=document_bytes)
        else:
            raise ValueError("Provide either document_url or document_bytes")

        poller = self.client.begin_analyze_document(
            model_id=model_id,
            analyze_request=request,
            features=features or [],
        )
        result = poller.result()

        # Extract fields (for pre-built models like invoice)
        fields = {}
        if result.documents:
            for doc in result.documents:
                for field_name, field_val in (doc.fields or {}).items():
                    if field_val:
                        fields[field_name] = {
                            "value": field_val.content,
                            "confidence": round(field_val.confidence or 0, 3),
                        }

        # Extract tables
        tables = []
        for table in (result.tables or []):
            rows: dict[int, dict[int, str]] = {}
            for cell in table.cells:
                rows.setdefault(cell.row_index, {})[cell.column_index] = cell.content
            tables.append({"row_count": table.row_count, "column_count": table.column_count, "rows": rows})

        # Extract paragraphs
        paragraphs = [p.content for p in (result.paragraphs or [])]

        avg_confidence = (
            sum(f["confidence"] for f in fields.values() if "confidence" in f) / len(fields)
            if fields else 0.9
        )

        return DocumentExtractionResult(
            model_used=model_id,
            fields=fields,
            tables=tables,
            paragraphs=paragraphs,
            confidence=round(avg_confidence, 3),
        )

    def extract_invoice(self, url: str) -> DocumentExtractionResult:
        """Shorthand for invoice extraction — common enterprise pattern."""
        return self.analyse_document(document_url=url, model_id="prebuilt-invoice")

    def extract_layout(self, url: str) -> DocumentExtractionResult:
        """Full layout extraction: text, tables, selection marks."""
        return self.analyse_document(document_url=url, model_id="prebuilt-layout")


# ── Knowledge mining pipeline ─────────────────────────────────────────────────

class KnowledgeMiningPipeline:
    """
    Azure AI Search knowledge mining with cognitive skillsets.

    Pattern: Blob storage → Indexer → Skillset (OCR + NER + KeyPhrase + Merge) → Index

    This is the enterprise "crawl and enrich" pattern for large document corpora.
    All documents in the storage container are auto-indexed and enriched.
    """

    def __init__(self, search_endpoint: str, search_key: str):
        credential = AzureKeyCredential(search_key)
        self.index_client = SearchIndexClient(endpoint=search_endpoint, credential=credential)
        self.indexer_client = SearchIndexerClient(endpoint=search_endpoint, credential=credential)
        self.endpoint = search_endpoint

    def create_data_source(
        self,
        name: str,
        connection_string: str,
        container_name: str,
    ) -> None:
        """Registers the Azure Blob Storage container as an indexer data source."""
        ds = SearchIndexerDataSourceConnection(
            name=name,
            type=SearchIndexerDataSourceType.AZURE_BLOB,
            connection_string=connection_string,
            container=SearchIndexerDataContainer(name=container_name),
        )
        self.indexer_client.create_or_update_data_source_connection(ds)
        logger.info("Data source '%s' created.", name)

    def create_enrichment_skillset(self, skillset_name: str) -> None:
        """
        Creates a cognitive skillset pipeline:
          1. OCR         — extracts text from images embedded in docs
          2. MergeSkill  — merges OCR output with native text
          3. NER         — extracts organisations, people, locations
          4. KeyPhrase   — extracts key topics

        This is the standard enrichment pattern for knowledge mining.
        """
        ocr = OcrSkill(
            name="ocr-skill",
            description="Extract text from images",
            context="/document/normalized_images/*",
            inputs=[InputFieldMappingEntry(name="image", source="/document/normalized_images/*")],
            outputs=[OutputFieldMappingEntry(name="text", target_name="text")],
        )

        merge = MergeSkill(
            name="merge-skill",
            description="Merge native and OCR text",
            context="/document",
            inputs=[
                InputFieldMappingEntry(name="text", source="/document/content"),
                InputFieldMappingEntry(name="itemsToInsert", source="/document/normalized_images/*/text"),
            ],
            outputs=[OutputFieldMappingEntry(name="mergedText", target_name="merged_content")],
        )

        ner = EntityRecognitionSkillV3(
            name="ner-skill",
            description="Extract entities",
            context="/document",
            inputs=[InputFieldMappingEntry(name="text", source="/document/merged_content")],
            outputs=[
                OutputFieldMappingEntry(name="organizations", target_name="organizations"),
                OutputFieldMappingEntry(name="persons", target_name="persons"),
                OutputFieldMappingEntry(name="locations", target_name="locations"),
            ],
        )

        keyphrases = KeyPhraseExtractionSkill(
            name="keyphrase-skill",
            description="Extract key phrases",
            context="/document",
            inputs=[InputFieldMappingEntry(name="text", source="/document/merged_content")],
            outputs=[OutputFieldMappingEntry(name="keyPhrases", target_name="key_phrases")],
        )

        skillset = SearchIndexerSkillset(
            name=skillset_name,
            description="Enterprise document enrichment pipeline",
            skills=[ocr, merge, ner, keyphrases],
        )
        self.indexer_client.create_or_update_skillset(skillset)
        logger.info("Skillset '%s' created.", skillset_name)

    def create_indexer(
        self,
        indexer_name: str,
        data_source_name: str,
        index_name: str,
        skillset_name: str,
        schedule_interval: str = "PT1H",    # ISO 8601 — every 1 hour
    ) -> None:
        """
        Creates and starts the indexer.
        The indexer runs on schedule, detecting new/modified blobs automatically.
        """
        indexer = SearchIndexer(
            name=indexer_name,
            data_source_name=data_source_name,
            target_index_name=index_name,
            skillset_name=skillset_name,
            schedule={"interval": schedule_interval},
            parameters={
                "configuration": {
                    "dataToExtract": "contentAndMetadata",
                    "imageAction": "generateNormalizedImages",   # required for OCR
                    "parsingMode": "default",
                }
            },
        )
        self.indexer_client.create_or_update_indexer(indexer)
        logger.info("Indexer '%s' created and scheduled.", indexer_name)

    def run_indexer_now(self, indexer_name: str) -> None:
        """Triggers an immediate indexer run (bypasses schedule)."""
        self.indexer_client.run_indexer(indexer_name)
        logger.info("Indexer '%s' triggered.", indexer_name)

    def get_indexer_status(self, indexer_name: str) -> dict:
        """Returns the last run status and document counts."""
        status = self.indexer_client.get_indexer_status(indexer_name)
        last = status.last_result
        return {
            "status": status.status,
            "last_run_status": last.status if last else "never_run",
            "items_processed": last.item_count if last else 0,
            "items_failed": last.failed_item_count if last else 0,
            "last_run_time": str(last.start_time) if last else None,
        }
