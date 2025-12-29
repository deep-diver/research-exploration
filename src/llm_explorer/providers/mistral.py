"""Mistral AI provider."""

import os
from typing import Optional, Callable

from mistralai import Mistral

from .base import BaseProvider, GenerationResult


class MistralProvider(BaseProvider):
    """Mistral AI provider."""

    MODELS = [
        # Frontier models (v25.12 - December 2025)
        "mistral-large-3",
        "devstral-2",
        # Ministral 3 series (v25.12)
        "ministral-3-14b",
        "ministral-3-8b",
        "ministral-3-3b",
        # Other frontier models
        "mistral-medium-3-1",  # v25.08
        "mistral-small-3-2",  # v25.06
        # Reasoning models (v25.09)
        "magistral-medium-1-2",
        "magistral-small-1-2",
        # Specialist models
        "codestral",  # v25.08 - code model
    ]

    # Max output tokens per model
    MAX_OUTPUT_TOKENS = {
        # Frontier models (128K)
        "mistral-large-3": 128000,
        "mistral-medium-3-1": 128000,
        "mistral-small-3-2": 128000,
        # Ministral 3 series (128K)
        "ministral-3-14b": 128000,
        "ministral-3-8b": 128000,
        "ministral-3-3b": 128000,
        # Code model (256K)
        "codestral": 256000,
        # Reasoning models (40K)
        "magistral-medium-1-2": 40000,
        "magistral-small-1-2": 40000,
        # Devstral (128K)
        "devstral-2": 128000,
    }

    def _get_max_tokens(self, model: str, max_tokens: Optional[int]) -> int:
        """Get max tokens for the model, using specified value or default."""
        if max_tokens is not None:
            return max_tokens
        return self.MAX_OUTPUT_TOKENS.get(model, 128000)

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the Mistral AI provider.

        Args:
            api_key: The Mistral AI API key. If None, reads from MISTRAL_API_KEY env var.
        """
        if api_key is None:
            api_key = os.getenv("MISTRAL_API_KEY")
            if not api_key:
                raise ValueError("MISTRAL_API_KEY environment variable not set")
        super().__init__(api_key)
        self._client = Mistral(api_key=api_key)

    @property
    def provider_name(self) -> str:
        return "mistral"

    @property
    def default_model(self) -> str:
        return "mistral-small-3-2"

    def available_models(self) -> list[str]:
        return self.MODELS.copy()

    def generate(self, prompt: str, model: Optional[str] = None,
                 temperature: float = 1.0, max_tokens: Optional[int] = None,
                 thinking_level: Optional[str] = None, enable_search: bool = False) -> GenerationResult:
        """Generate a response using Mistral AI.

        Note: thinking_level is accepted for interface compatibility but not
        currently used by Mistral models (they have separate reasoning models).

        Web search: Mistral supports web_search tool via tools array.
        """
        model = model or self.default_model

        try:
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
            }
            # Use model-specific max tokens
            kwargs["max_tokens"] = self._get_max_tokens(model, max_tokens)

            # Enable web search if requested
            if enable_search:
                kwargs["tools"] = [
                    {
                        "type": "web_search",
                        "web_search": {}
                    }
                ]

            response = self._client.chat.complete(**kwargs)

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
                "temperature": temperature,
            }
            kwargs["max_tokens"] = self._get_max_tokens(model, max_tokens)

            # Enable web search if requested
            if enable_search:
                kwargs["tools"] = [
                    {
                        "type": "web_search",
                        "web_search": {}
                    }
                ]

            content = ""
            tokens_used = None

            stream = self._client.chat.stream(**kwargs)

            for chunk in stream:
                if chunk.data.choices and chunk.data.choices[0].delta.content:
                    text = chunk.data.choices[0].delta.content
                    content += text
                    if callback:
                        callback(text)

                if chunk.data.usage:
                    tokens_used = chunk.data.usage.total_tokens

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
