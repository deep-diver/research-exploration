"""LLM provider implementations."""

from typing import Optional

from .base import BaseProvider, GenerationResult
from .gemini import GeminiProvider
from .openai import OpenAIProvider
from .anthropic import AnthropicProvider
from .zai import ZaiProvider
from .mistral import MistralProvider

__all__ = [
    "BaseProvider",
    "GenerationResult",
    "GeminiProvider",
    "OpenAIProvider",
    "AnthropicProvider",
    "ZaiProvider",
    "MistralProvider",
]

# Provider registry for easy access
PROVIDERS = {
    "gemini": GeminiProvider,
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "zai": ZaiProvider,
    "mistral": MistralProvider,
}


def get_provider(name: str, api_key: Optional[str] = None) -> BaseProvider:
    """Get a provider instance by name.

    If api_key is None, the provider will read from environment variables.
    """
    provider_class = PROVIDERS.get(name.lower())
    if provider_class is None:
        raise ValueError(f"Unknown provider: {name}. Available: {list(PROVIDERS.keys())}")
    return provider_class(api_key)
