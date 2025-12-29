"""Google Gemini provider (using AI Studio, not Vertex AI)."""

import os
from typing import Optional, Callable

from google import genai
from google.genai import types

from .base import BaseProvider, GenerationResult


class GeminiProvider(BaseProvider):
    """Google Gemini provider using AI Studio API."""

    MODELS = [
        # Gemini 3 series (newest, December 2025)
        "gemini-3-pro-preview",
        "gemini-3-flash-preview",
        # Gemini 2.5 series (stable)
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        # Gemini 2.0 series
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        # Older models (still supported)
        "gemini-1.5-flash",
        "gemini-1.5-pro",
    ]

    # Max output tokens per model
    MAX_OUTPUT_TOKENS = {
        # Gemini 3 series (65K max output)
        "gemini-3-pro-preview": 65536,
        "gemini-3-flash-preview": 65536,
        # Gemini 2.5 series (65K max output)
        "gemini-2.5-pro": 65536,
        "gemini-2.5-flash": 65536,
        "gemini-2.5-flash-lite": 65536,
        # Gemini 2.0 series
        "gemini-2.0-flash": 8192,
        "gemini-2.0-flash-lite": 8192,
        # Older Gemini 1.5 series
        "gemini-1.5-flash": 8192,
        "gemini-1.5-pro": 8192,
    }

    def _get_max_tokens(self, model: str, max_tokens: Optional[int]) -> int:
        """Get max tokens for the model, using specified value or default."""
        if max_tokens is not None:
            return max_tokens
        return self.MAX_OUTPUT_TOKENS.get(model, 65536)

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the Gemini provider.

        Args:
            api_key: The Gemini API key from AI Studio. If None, reads from GEMINI_API_KEY env var.
        """
        if api_key is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY environment variable not set")
        super().__init__(api_key)
        self._client = genai.Client(api_key=api_key)

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def default_model(self) -> str:
        return "gemini-2.5-flash"

    def available_models(self) -> list[str]:
        return self.MODELS.copy()

    def generate(self, prompt: str, model: Optional[str] = None,
                 temperature: float = 1.0, max_tokens: Optional[int] = None,
                 thinking_level: Optional[str] = None, enable_search: bool = False) -> GenerationResult:
        """Generate a response using Gemini.

        Note: thinking_level is accepted for interface compatibility but Gemini
        uses specific thinking models (e.g., gemini-2.5-pro) instead.

        Web search: Gemini supports Google Search grounding via google_search config.
        """
        model = model or self.default_model

        try:
            config = types.GenerateContentConfig(
                temperature=temperature,
            )
            # Use model-specific max tokens
            config.max_output_tokens = self._get_max_tokens(model, max_tokens)

            # Enable Google Search grounding if requested
            if enable_search:
                config.tools = [types.Tool(google_search=types.GoogleSearch())]

            response = self._client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )

            return GenerationResult(
                provider=self.provider_name,
                model=model,
                content=response.text,
                thought_index=0,  # Will be set by caller
                tokens_used=response.usage_metadata.total_token_count if hasattr(response, 'usage_metadata') else None,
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
            config = types.GenerateContentConfig(
                temperature=temperature,
            )
            config.max_output_tokens = self._get_max_tokens(model, max_tokens)

            # Enable Google Search grounding if requested
            if enable_search:
                config.tools = [types.Tool(google_search=types.GoogleSearch())]

            content = ""
            tokens_used = None

            # Use streaming API
            response = self._client.models.generate_content_stream(
                model=model,
                contents=prompt,
                config=config,
            )

            for chunk in response:
                if hasattr(chunk, "text") and chunk.text:
                    text = chunk.text
                    content += text
                    if callback:
                        callback(text)

                # Get usage from final chunk
                if hasattr(chunk, 'usage_metadata') and chunk.usage_metadata:
                    tokens_used = chunk.usage_metadata.total_token_count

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
