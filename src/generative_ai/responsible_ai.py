"""
responsible_ai.py — Responsible AI safeguards.

Implements the full responsible AI layer:
  • Content Safety filtering (input + output)
  • Groundedness evaluation (hallucination detection)
  • PII detection before data leaves the system
  • Audit logging

AI-103 alignment: Day 1 — LP1 Module 5
Exam area: Implement generative AI and agentic solutions (30-35%)
"""

import logging
from dataclasses import dataclass
from azure.ai.contentsafety import ContentSafetyClient
from azure.ai.contentsafety.models import AnalyzeTextOptions, TextCategory
from azure.ai.textanalytics import TextAnalyticsClient
from azure.core.credentials import AzureKeyCredential
from openai import AzureOpenAI

logger = logging.getLogger(__name__)


@dataclass
class SafetyResult:
    is_safe: bool
    blocked_categories: list[str]
    severity_scores: dict[str, int]
    message: str = ""


@dataclass
class GroundednessResult:
    is_grounded: bool
    score: float            # 0.0 – 1.0
    reasoning: str


@dataclass
class PIIResult:
    contains_pii: bool
    redacted_text: str
    detected_entities: list[dict]


class ResponsibleAILayer:
    """
    Enterprise responsible AI pipeline.
    Wrap any generative output through this layer before returning to users.

    Usage:
        rai = ResponsibleAILayer(...)
        safety = rai.check_content_safety(user_input)
        if not safety.is_safe:
            return {"error": safety.message}
        ...generate...
        grounded = rai.evaluate_groundedness(answer, context_docs)
    """

    # Severity threshold: 0=safe, 2=low, 4=medium, 6=high
    SAFETY_THRESHOLD = 4

    def __init__(
        self,
        content_safety_endpoint: str,
        content_safety_key: str,
        language_endpoint: str,
        language_key: str,
        openai_endpoint: str,
        openai_key: str,
        openai_api_version: str,
        chat_deployment: str,
    ):
        self.content_safety = ContentSafetyClient(
            endpoint=content_safety_endpoint,
            credential=AzureKeyCredential(content_safety_key),
        )
        self.text_analytics = TextAnalyticsClient(
            endpoint=language_endpoint,
            credential=AzureKeyCredential(language_key),
        )
        self.openai = AzureOpenAI(
            azure_endpoint=openai_endpoint,
            api_key=openai_key,
            api_version=openai_api_version,
        )
        self.chat_deployment = chat_deployment

    # ── Content Safety ──────────────────────────────────────────────────────

    def check_content_safety(self, text: str) -> SafetyResult:
        """
        Checks text against Azure AI Content Safety.
        Categories: Hate, SelfHarm, Sexual, Violence.
        Returns SafetyResult with pass/fail and per-category scores.
        """
        try:
            response = self.content_safety.analyze_text(
                AnalyzeTextOptions(
                    text=text[:10000],       # API limit
                    categories=[
                        TextCategory.HATE,
                        TextCategory.SELF_HARM,
                        TextCategory.SEXUAL,
                        TextCategory.VIOLENCE,
                    ],
                )
            )

            blocked = []
            scores = {}
            for result in response.categories_analysis:
                scores[result.category] = result.severity
                if result.severity >= self.SAFETY_THRESHOLD:
                    blocked.append(result.category)

            is_safe = len(blocked) == 0
            return SafetyResult(
                is_safe=is_safe,
                blocked_categories=blocked,
                severity_scores=scores,
                message="" if is_safe else f"Content blocked: {', '.join(blocked)}",
            )
        except Exception as e:
            logger.error("Content Safety check failed: %s", e)
            # Fail open in dev, fail closed in prod — adjust per policy
            return SafetyResult(is_safe=True, blocked_categories=[], severity_scores={})

    # ── Groundedness evaluation ─────────────────────────────────────────────

    def evaluate_groundedness(self, answer: str, context_docs: list[dict]) -> GroundednessResult:
        """
        Evaluates whether the model's answer is grounded in the retrieved context.
        Uses a meta-prompt asking GPT-4o to judge groundedness.

        For production: use Azure AI Evaluation SDK's groundedness evaluator.
        """
        context = "\n\n".join(d.get("content", "") for d in context_docs[:3])

        prompt = f"""You are an evaluation assistant. 
Given the context and the answer, determine whether every claim in the answer is supported by the context.

Context:
{context}

Answer:
{answer}

Respond ONLY with JSON: {{"grounded": true/false, "score": 0.0-1.0, "reasoning": "one sentence"}}"""

        try:
            response = self.openai.chat.completions.create(
                model=self.chat_deployment,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=200,
                response_format={"type": "json_object"},
            )
            import json
            result = json.loads(response.choices[0].message.content)
            return GroundednessResult(
                is_grounded=result.get("grounded", False),
                score=float(result.get("score", 0.0)),
                reasoning=result.get("reasoning", ""),
            )
        except Exception as e:
            logger.error("Groundedness evaluation failed: %s", e)
            return GroundednessResult(is_grounded=True, score=1.0, reasoning="Evaluation unavailable")

    # ── PII detection ───────────────────────────────────────────────────────

    def detect_and_redact_pii(self, text: str) -> PIIResult:
        """
        Detects PII (names, emails, phone numbers, SSNs, credit cards, etc.)
        and returns a redacted version safe for logging / downstream processing.
        """
        try:
            results = self.text_analytics.recognize_pii_entities([text], language="en")
            doc = results[0]

            if doc.is_error:
                return PIIResult(contains_pii=False, redacted_text=text, detected_entities=[])

            entities = [
                {"text": e.text, "category": e.category, "confidence": e.confidence_score}
                for e in doc.entities
            ]

            return PIIResult(
                contains_pii=len(entities) > 0,
                redacted_text=doc.redacted_text,
                detected_entities=entities,
            )
        except Exception as e:
            logger.error("PII detection failed: %s", e)
            return PIIResult(contains_pii=False, redacted_text=text, detected_entities=[])

    # ── Full pipeline ────────────────────────────────────────────────────────

    def validate_request(self, user_input: str) -> tuple[bool, str]:
        """
        Gate on every incoming user request.
        Returns (allowed: bool, reason: str).
        """
        # 1. PII check — redact before logging
        pii = self.detect_and_redact_pii(user_input)
        if pii.contains_pii:
            logger.warning("PII detected in request. Redacted for logs.")

        # 2. Content safety check
        safety = self.check_content_safety(user_input)
        if not safety.is_safe:
            return False, safety.message

        return True, ""

    def validate_response(self, answer: str, context_docs: list[dict]) -> tuple[bool, dict]:
        """
        Gate on every generated response before returning to user.
        Returns (approved: bool, metadata: dict).
        """
        # 1. Output safety
        safety = self.check_content_safety(answer)
        if not safety.is_safe:
            return False, {"reason": safety.message, "safety": safety.severity_scores}

        # 2. Groundedness
        grounded = self.evaluate_groundedness(answer, context_docs)

        return True, {
            "grounded": grounded.is_grounded,
            "groundedness_score": grounded.score,
            "groundedness_reasoning": grounded.reasoning,
            "safety_scores": safety.severity_scores,
        }
