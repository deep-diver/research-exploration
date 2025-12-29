"""Z.ai GLM provider."""

import os
from typing import Optional, Callable

from zai import ZaiClient

from .base import BaseProvider, GenerationResult


class ZaiProvider(BaseProvider):
    """Z.ai GLM provider."""

    MODELS = [
        # Latest models (2025)
        "glm-4.7",  # Latest flagship (December 2025)
        "glm-4.6",  # Advanced agentic and reasoning
        "glm-4.5",  # Agent-oriented applications
        "glm-4.5-air",  # Lightweight version
        # Vision model
        "glm-4.6v",
    ]

    # Max output tokens per model
    MAX_OUTPUT_TOKENS = {
        # Latest models (128K max output)
        "glm-4.7": 128000,
        "glm-4.6": 128000,
        # Older models (96K max output)
        "glm-4.5": 96000,
        "glm-4.5-air": 96000,
        # Vision model
        "glm-4.6v": 128000,
    }

    def _get_max_tokens(self, model: str, max_tokens: Optional[int]) -> int:
        """Get max tokens for the model, using specified value or default."""
        if max_tokens is not None:
            return max_tokens
        return self.MAX_OUTPUT_TOKENS.get(model, 128000)

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the Z.ai provider.

        Args:
            api_key: The Z.ai API key. If None, reads from ZAI_API_KEY env var.
        """
        if api_key is None:
            api_key = os.getenv("ZAI_API_KEY")
            if not api_key:
                raise ValueError("ZAI_API_KEY environment variable not set")
        super().__init__(api_key)
        self._client = ZaiClient(api_key=api_key)

    @property
    def provider_name(self) -> str:
        return "zai"

    @property
    def default_model(self) -> str:
        return "glm-4.7"

    def available_models(self) -> list[str]:
        return self.MODELS.copy()

    def generate(self, prompt: str, model: Optional[str] = None,
                 temperature: float = 1.0, max_tokens: Optional[int] = None,
                 thinking_level: Optional[str] = None, enable_search: bool = False) -> GenerationResult:
        """Generate a response using Z.ai GLM.

        Note: thinking_level is accepted for interface compatibility but Z.ai
        uses its own "thinking" parameter which is enabled by default on GLM-4.7.

        Web search: Z.ai GLM supports web_search tool via tools array.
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
                        "web_search": {
                            "search_result": True
                        }
                    }
                ]

            # Z.ai has its own "thinking" parameter for GLM-4.7
            # If thinking_level is specified and model is glm-4.7, enable thinking
            if thinking_level and model == "glm-4.7":
                kwargs["thinking"] = {"type": "enabled"}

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
                "temperature": temperature,
                "stream": True,
            }
            kwargs["max_tokens"] = self._get_max_tokens(model, max_tokens)

            # Enable web search if requested
            if enable_search:
                kwargs["tools"] = [
                    {
                        "type": "web_search",
                        "web_search": {
                            "search_result": True
                        }
                    }
                ]

            # Z.ai has its own "thinking" parameter for GLM-4.7
            if thinking_level and model == "glm-4.7":
                kwargs["thinking"] = {"type": "enabled"}

            content = ""
            tokens_used = None

            stream = self._client.chat.completions.create(**kwargs)

            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    text = chunk.choices[0].delta.content
                    content += text
                    if callback:
                        callback(text)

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
