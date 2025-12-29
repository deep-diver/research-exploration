"""OpenAI GPT provider."""

import os
from typing import Optional, Callable

from openai import OpenAI

from .base import BaseProvider, GenerationResult


class OpenAIProvider(BaseProvider):
    """OpenAI GPT provider."""

    MODELS = [
        # GPT-5 series (December 2025)
        "gpt-5.2",  # Best general-purpose, latest flagship
        "gpt-5.2-pro",  # Uses more compute for harder thinking
        "gpt-5.1",  # Previous flagship
        "gpt-5.1-codex-max",  # For coding/agentic coding tasks
        "gpt-5-mini",  # Cost-optimized reasoning and chat
        "gpt-5-nano",  # High-throughput tasks
        # o1 series (reasoning models with reasoning_effort)
        "o1-pro",
        "o1",
        "o4-mini",
        # GPT-4o series
        "gpt-4o",
        "gpt-4o-mini",
        # Web search models (Chat Completions API)
        "gpt-5-search-api",
        "gpt-4o-search-preview",
        "gpt-4o-mini-search-preview",
        # Older GPT-4 models
        "gpt-4-turbo",
        "gpt-4",
        # GPT-3.5 series
        "gpt-3.5-turbo",
    ]

    # Models that support reasoning_effort parameter
    # o1 series: low, medium, high
    REASONING_MODELS_O1 = {"o1-pro", "o1", "o4-mini"}

    # GPT-5 series: none, low, medium, high, xhigh
    REASONING_MODELS_GPT5 = {"gpt-5.2", "gpt-5.2-pro", "gpt-5.1", "gpt-5.1-codex-max", "gpt-5-mini", "gpt-5-nano"}

    # Models that require max_completion_tokens instead of max_tokens
    MAX_COMPLETION_TOKENS_MODELS = {"gpt-5.2", "gpt-5.2-pro", "gpt-5.1", "gpt-5.1-codex-max", "gpt-5-mini", "gpt-5-nano"}

    # Models that support web search in Chat Completions API
    WEB_SEARCH_MODELS = {"gpt-5-search-api", "gpt-4o-search-preview", "gpt-4o-mini-search-preview"}

    # Max output tokens per model
    MAX_OUTPUT_TOKENS = {
        # GPT-5 series
        "gpt-5.2": 128000,
        "gpt-5.2-pro": 128000,
        "gpt-5.1": 128000,
        "gpt-5.1-codex-max": 128000,
        "gpt-5-mini": 128000,
        "gpt-5-nano": 16384,
        # o1 series (reasoning models)
        "o1-pro": 100000,
        "o1": 100000,
        "o4-mini": 65536,
        # GPT-4o series
        "gpt-4o": 16384,
        "gpt-4o-mini": 16384,
        # Web search models
        "gpt-5-search-api": 128000,
        "gpt-4o-search-preview": 16384,
        "gpt-4o-mini-search-preview": 16384,
        # Older GPT-4 models
        "gpt-4-turbo": 4096,
        "gpt-4": 4096,
        # GPT-3.5 series
        "gpt-3.5-turbo": 4096,
    }

    def _get_max_tokens(self, model: str, max_tokens: Optional[int]) -> int:
        """Get max tokens for the model, using specified value or default."""
        if max_tokens is not None:
            return max_tokens
        return self.MAX_OUTPUT_TOKENS.get(model, 128000)

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the OpenAI provider.

        Args:
            api_key: The OpenAI API key. If None, reads from OPENAI_API_KEY env var.
        """
        if api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
        super().__init__(api_key)
        self._client = OpenAI(api_key=api_key)

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def default_model(self) -> str:
        return "gpt-5-mini"

    def available_models(self) -> list[str]:
        return self.MODELS.copy()

    def generate(self, prompt: str, model: Optional[str] = None,
                 temperature: float = 1.0, max_tokens: Optional[int] = None,
                 thinking_level: Optional[str] = None, enable_search: bool = False) -> GenerationResult:
        """Generate a response using OpenAI.

        Note: GPT-5 and o1 series models support reasoning_effort parameter.
        - o1 series: supports "low", "medium", "high"
        - GPT-5 series: supports "none", "low", "medium", "high", "xhigh"
        - For GPT-5 models, thinking_level maps: low->low, medium->medium, high->high
        - If thinking_level is not specified for GPT-5, defaults to "none"

        Web search: GPT-5.2 and later support web_search tool via Responses API.
        """
        model = model or self.default_model

        try:
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
            }
            # Use model-specific max tokens
            # GPT-5 models require max_completion_tokens instead of max_tokens
            max_tokens_value = self._get_max_tokens(model, max_tokens)
            if model in self.MAX_COMPLETION_TOKENS_MODELS:
                kwargs["max_completion_tokens"] = max_tokens_value
            else:
                kwargs["max_tokens"] = max_tokens_value

            # Enable web search if requested and model supports it
            # Note: Only specialized search models support web search in Chat Completions API
            if enable_search and model in self.WEB_SEARCH_MODELS:
                kwargs["tools"] = [{"type": "web_search"}]

            # Check if model supports reasoning_effort
            is_gpt5_model = model in self.REASONING_MODELS_GPT5
            is_o1_model = model in self.REASONING_MODELS_O1

            # GPT-5 and o1 models don't support custom temperature (only default 1.0)
            if not (is_gpt5_model or is_o1_model):
                kwargs["temperature"] = temperature

            if thinking_level and (is_gpt5_model or is_o1_model):
                # Map thinking_level to reasoning_effort
                # For o1: low, medium, high
                # For GPT-5: none, low, medium, high, xhigh
                if is_gpt5_model:
                    # GPT-5 supports more levels
                    effort_map = {
                        "low": "low",
                        "medium": "medium",
                        "high": "high",
                        "xhigh": "xhigh",
                    }
                    kwargs["reasoning_effort"] = effort_map.get(thinking_level.lower(), "low")
                else:  # o1 series
                    kwargs["reasoning_effort"] = thinking_level

            response = self._client.chat.completions.create(**kwargs)

            return GenerationResult(
                provider=self.provider_name,
                model=model,
                content=response.choices[0].message.content or "",
                thought_index=0,  # Will be set by caller
                tokens_used=response.usage.total_tokens if response.usage else None,
                thinking_level=thinking_level,
            )
        except Exception as e:
            return GenerationResult(
                provider=self.provider_name,
                model=model,
                content="",
                thought_index=0,
                error=str(e),
                thinking_level=thinking_level,
            )

    def generate_streaming(self, prompt: str, model: Optional[str] = None,
                          temperature: float = 1.0, max_tokens: Optional[int] = None,
                          thinking_level: Optional[str] = None, enable_search: bool = False,
                          callback: Optional[Callable[[str], None]] = None) -> GenerationResult:
        """Generate a response with streaming callback."""
        model = model or self.default_model

        try:
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
            }
            # Use model-specific max tokens
            max_tokens_value = self._get_max_tokens(model, max_tokens)
            if model in self.MAX_COMPLETION_TOKENS_MODELS:
                kwargs["max_completion_tokens"] = max_tokens_value
            else:
                kwargs["max_tokens"] = max_tokens_value

            # Enable web search if requested and model supports it
            if enable_search and model in self.WEB_SEARCH_MODELS:
                kwargs["tools"] = [{"type": "web_search"}]

            # Check if model supports reasoning_effort
            is_gpt5_model = model in self.REASONING_MODELS_GPT5
            is_o1_model = model in self.REASONING_MODELS_O1

            # GPT-5 and o1 models don't support custom temperature (only default 1.0)
            if not (is_gpt5_model or is_o1_model):
                kwargs["temperature"] = temperature

            if thinking_level and (is_gpt5_model or is_o1_model):
                # Map thinking_level to reasoning_effort
                if is_gpt5_model:
                    effort_map = {
                        "low": "low",
                        "medium": "medium",
                        "high": "high",
                        "xhigh": "xhigh",
                    }
                    kwargs["reasoning_effort"] = effort_map.get(thinking_level.lower(), "low")
                else:  # o1 series
                    kwargs["reasoning_effort"] = thinking_level

            content = ""
            tokens_used = None

            stream = self._client.chat.completions.create(**kwargs)
            for chunk in stream:
                delta = chunk.choices[0].delta
                if hasattr(delta, "content") and delta.content:
                    content += delta.content
                    if callback:
                        callback(delta.content)

                # Get usage from final chunk
                if hasattr(chunk, "usage") and chunk.usage:
                    tokens_used = chunk.usage.total_tokens

            return GenerationResult(
                provider=self.provider_name,
                model=model,
                content=content,
                thought_index=0,
                tokens_used=tokens_used,
                thinking_level=thinking_level,
            )
        except Exception as e:
            return GenerationResult(
                provider=self.provider_name,
                model=model,
                content="",
                thought_index=0,
                error=str(e),
                thinking_level=thinking_level,
            )
