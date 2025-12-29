"""Anthropic Claude provider."""

import os
from typing import Optional, Callable

from anthropic import Anthropic

from .base import BaseProvider, GenerationResult


class AnthropicProvider(BaseProvider):
    """Anthropic Claude provider."""

    MODELS = [
        # Claude 4 series (latest 2025)
        "claude-sonnet-4-5-20250929",
        "claude-haiku-4-5-20251001",
        "claude-opus-4-5-20251101",
        # Aliases (point to latest snapshot)
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
        "claude-opus-4-5",
    ]

    # Extended thinking budget in tokens for each thinking level
    THINKING_BUDGETS = {
        "low": 1000,
        "medium": 20000,
        "high": 50000,
    }

    # Max output tokens per model (all Claude 4.5 models support 64K output)
    MAX_OUTPUT_TOKENS = {
        "claude-sonnet-4-5-20250929": 64000,
        "claude-haiku-4-5-20251001": 64000,
        "claude-opus-4-5-20251101": 64000,
        "claude-sonnet-4-5": 64000,
        "claude-haiku-4-5": 64000,
        "claude-opus-4-5": 64000,
    }

    def _get_max_tokens(self, model: str, max_tokens: Optional[int]) -> int:
        """Get max tokens for the model, using specified value or default."""
        if max_tokens is not None:
            return max_tokens
        return self.MAX_OUTPUT_TOKENS.get(model, 64000)

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the Anthropic provider.

        Args:
            api_key: The Anthropic API key. If None, reads from ANTHROPIC_API_KEY env var.
        """
        if api_key is None:
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY environment variable not set")
        super().__init__(api_key)
        self._client = Anthropic(api_key=api_key)

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def default_model(self) -> str:
        return "claude-sonnet-4-5"

    def available_models(self) -> list[str]:
        return self.MODELS.copy()

    def generate(self, prompt: str, model: Optional[str] = None,
                 temperature: float = 1.0, max_tokens: Optional[int] = None,
                 thinking_level: Optional[str] = None, enable_search: bool = False) -> GenerationResult:
        """Generate a response using Anthropic Claude.

        Web search: Claude supports web_search tool via tool use API.
        Streaming: Required when max_tokens > 21,333 (with extended thinking).
        """
        model = model or self.default_model
        actual_max_tokens = self._get_max_tokens(model, max_tokens)

        try:
            kwargs = {
                "model": model,
                "max_tokens": actual_max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }

            # Enable streaming when max_tokens > 21,333 (required by Claude with extended thinking)
            if actual_max_tokens > 21333:
                kwargs["stream"] = True

            # Enable web search if requested
            if enable_search:
                kwargs["tools"] = [
                    {
                        "name": "web_search",
                        "description": "Search the web for current information",
                        "input_schema": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "The search query"}
                            },
                            "required": ["query"]
                        }
                    }
                ]

            # Add extended thinking if thinking_level is specified
            if thinking_level:
                thinking_budget = self.THINKING_BUDGETS.get(thinking_level.lower())
                if thinking_budget:
                    kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
                    # Add beta header for extended thinking
                    beta_headers = ["interleaved-thinking-2025-05-14"]
                    if "extra_headers" in kwargs:
                        kwargs["extra_headers"]["anthropic-beta"] = ",".join(beta_headers)
                    else:
                        kwargs["extra_headers"] = {"anthropic-beta": ",".join(beta_headers)}

            response = self._client.messages.create(**kwargs)

            # Handle streaming vs non-streaming responses
            content = ""
            input_tokens = None
            output_tokens = None

            if kwargs.get("stream"):
                # Accumulate text from streaming response
                # The response is a Stream object that yields events
                with response:
                    for event in response:
                        if hasattr(event, "type") and event.type == "content_block_delta":
                            if hasattr(event.delta, "text"):
                                content += event.delta.text
                        elif hasattr(event, "type") and event.type == "message_stop":
                            # Get usage from message_stop event
                            if hasattr(event, "message") and hasattr(event.message, "usage"):
                                input_tokens = event.message.usage.input_tokens
                                output_tokens = event.message.usage.output_tokens
            else:
                # Extract content from non-streaming response
                for block in response.content:
                    if hasattr(block, "text"):
                        content += block.text
                if response.usage:
                    input_tokens = response.usage.input_tokens
                    output_tokens = response.usage.output_tokens

            return GenerationResult(
                provider=self.provider_name,
                model=model,
                content=content,
                thought_index=0,  # Will be set by caller
                tokens_used=(input_tokens + output_tokens) if input_tokens and output_tokens else None,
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
        actual_max_tokens = self._get_max_tokens(model, max_tokens)

        try:
            kwargs = {
                "model": model,
                "max_tokens": actual_max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
            }

            # Enable web search if requested
            if enable_search:
                kwargs["tools"] = [
                    {
                        "name": "web_search",
                        "description": "Search the web for current information",
                        "input_schema": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "The search query"}
                            },
                            "required": ["query"]
                        }
                    }
                ]

            # Add extended thinking if thinking_level is specified
            if thinking_level:
                thinking_budget = self.THINKING_BUDGETS.get(thinking_level.lower())
                if thinking_budget:
                    kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
                    beta_headers = ["interleaved-thinking-2025-05-14"]
                    if "extra_headers" in kwargs:
                        kwargs["extra_headers"]["anthropic-beta"] = ",".join(beta_headers)
                    else:
                        kwargs["extra_headers"] = {"anthropic-beta": ",".join(beta_headers)}

            content = ""
            input_tokens = None
            output_tokens = None

            with self._client.messages.create(**kwargs) as stream:
                for event in stream:
                    if hasattr(event, "type") and event.type == "content_block_delta":
                        if hasattr(event.delta, "text"):
                            text = event.delta.text
                            content += text
                            if callback:
                                callback(text)
                    elif hasattr(event, "type") and event.type == "message_stop":
                        if hasattr(event, "message") and hasattr(event.message, "usage"):
                            input_tokens = event.message.usage.input_tokens
                            output_tokens = event.message.usage.output_tokens

            return GenerationResult(
                provider=self.provider_name,
                model=model,
                content=content,
                thought_index=0,
                tokens_used=(input_tokens + output_tokens) if input_tokens and output_tokens else None,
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
