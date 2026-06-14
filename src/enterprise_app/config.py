"""
config.py — Central configuration and Azure credential management.

Uses DefaultAzureCredential for managed identity in production,
falls back to environment key-based auth in local dev.

AI-103 alignment: Plan and manage Azure AI (25-30%)
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

load_dotenv()


@dataclass
class FoundryConfig:
    endpoint: str = field(default_factory=lambda: os.getenv("AZURE_FOUNDRY_ENDPOINT", ""))
    api_key: str = field(default_factory=lambda: os.getenv("AZURE_FOUNDRY_API_KEY", ""))
    project: str = field(default_factory=lambda: os.getenv("AZURE_FOUNDRY_PROJECT", ""))
    subscription_id: str = field(default_factory=lambda: os.getenv("AZURE_SUBSCRIPTION_ID", ""))
    resource_group: str = field(default_factory=lambda: os.getenv("AZURE_RESOURCE_GROUP", ""))


@dataclass
class OpenAIConfig:
    endpoint: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", ""))
    api_key: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_KEY", ""))
    api_version: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"))
    chat_deployment: str = field(default_factory=lambda: os.getenv("CHAT_DEPLOYMENT", "gpt-4o"))
    embedding_deployment: str = field(default_factory=lambda: os.getenv("EMBEDDING_DEPLOYMENT", "text-embedding-3-large"))
    image_deployment: str = field(default_factory=lambda: os.getenv("IMAGE_DEPLOYMENT", "dall-e-3"))


@dataclass
class SearchConfig:
    endpoint: str = field(default_factory=lambda: os.getenv("AZURE_SEARCH_ENDPOINT", ""))
    key: str = field(default_factory=lambda: os.getenv("AZURE_SEARCH_KEY", ""))
    index: str = field(default_factory=lambda: os.getenv("AZURE_SEARCH_INDEX", "enterprise-knowledge"))


@dataclass
class LanguageConfig:
    endpoint: str = field(default_factory=lambda: os.getenv("AZURE_LANGUAGE_ENDPOINT", ""))
    key: str = field(default_factory=lambda: os.getenv("AZURE_LANGUAGE_KEY", ""))


@dataclass
class SpeechConfig:
    key: str = field(default_factory=lambda: os.getenv("AZURE_SPEECH_KEY", ""))
    region: str = field(default_factory=lambda: os.getenv("AZURE_SPEECH_REGION", "eastus"))
    voice: str = field(default_factory=lambda: os.getenv("AZURE_SPEECH_VOICE", "en-US-AvaMultilingualNeural"))


@dataclass
class TranslatorConfig:
    key: str = field(default_factory=lambda: os.getenv("AZURE_TRANSLATOR_KEY", ""))
    region: str = field(default_factory=lambda: os.getenv("AZURE_TRANSLATOR_REGION", "eastus"))
    endpoint: str = field(default_factory=lambda: os.getenv(
        "AZURE_TRANSLATOR_ENDPOINT", "https://api.cognitive.microsofttranslator.com"
    ))


@dataclass
class DocumentIntelligenceConfig:
    endpoint: str = field(default_factory=lambda: os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT", ""))
    key: str = field(default_factory=lambda: os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY", ""))


@dataclass
class ContentUnderstandingConfig:
    endpoint: str = field(default_factory=lambda: os.getenv("AZURE_CONTENT_UNDERSTANDING_ENDPOINT", ""))
    key: str = field(default_factory=lambda: os.getenv("AZURE_CONTENT_UNDERSTANDING_KEY", ""))


@dataclass
class ContentSafetyConfig:
    endpoint: str = field(default_factory=lambda: os.getenv("AZURE_CONTENT_SAFETY_ENDPOINT", ""))
    key: str = field(default_factory=lambda: os.getenv("AZURE_CONTENT_SAFETY_KEY", ""))


@dataclass
class AppConfig:
    foundry: FoundryConfig = field(default_factory=FoundryConfig)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    language: LanguageConfig = field(default_factory=LanguageConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    translator: TranslatorConfig = field(default_factory=TranslatorConfig)
    document_intelligence: DocumentIntelligenceConfig = field(default_factory=DocumentIntelligenceConfig)
    content_understanding: ContentUnderstandingConfig = field(default_factory=ContentUnderstandingConfig)
    content_safety: ContentSafetyConfig = field(default_factory=ContentSafetyConfig)
    responsible_ai_enabled: bool = field(
        default_factory=lambda: os.getenv("RESPONSIBLE_AI_ENABLED", "true").lower() == "true"
    )
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))


_REQUIRED_FOR_RUNTIME = [
    "AZURE_FOUNDRY_ENDPOINT",
    "AZURE_FOUNDRY_PROJECT",
    "AZURE_SUBSCRIPTION_ID",
    "AZURE_RESOURCE_GROUP",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_SEARCH_ENDPOINT",
    "AZURE_LANGUAGE_ENDPOINT",
    "AZURE_SPEECH_KEY",
    "AZURE_TRANSLATOR_KEY",
    "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT",
    "AZURE_CONTENT_SAFETY_ENDPOINT",
]


def validate_config() -> None:
    """
    Call at application startup (not import time) to fail fast on missing vars.
    Tests never call this — they use mock configs instead.
    """
    missing = [k for k in _REQUIRED_FOR_RUNTIME if not os.getenv(k)]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {missing}\n"
            "Copy .env.sample to .env and fill in your Azure endpoints."
        )


def get_azure_credential() -> DefaultAzureCredential:
    """
    Returns DefaultAzureCredential.
    In production (Azure-hosted), uses managed identity automatically.
    Locally, falls back to az login / environment variables.
    """
    return DefaultAzureCredential()


def get_token_provider(scope: str = "https://cognitiveservices.azure.com/.default"):
    """Returns a bearer token provider for AAD-based auth (preferred over keys)."""
    return get_bearer_token_provider(get_azure_credential(), scope)


# Singleton config instance
config = AppConfig()
