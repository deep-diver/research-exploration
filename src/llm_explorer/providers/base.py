"""Base provider interface for LLM providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import Optional, Callable, Iterator
from enum import Enum


class StreamChunk(Enum):
    """Types of stream chunks."""
    CONTENT = "content"
    ERROR = "error"
    DONE = "done"


@dataclass
class GenerationResult:
    """Result of a generation request."""
    provider: str
    model: str
    content: str
    thought_index: int
    error: Optional[str] = None
    tokens_used: Optional[int] = None
    thinking_level: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)


class BaseProvider(ABC):
    """Base class for LLM providers."""

    def __init__(self, api_key: str):
        """Initialize the provider with an API key."""
        self.api_key = api_key

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the provider name."""
        pass

    @property
    @abstractmethod
    def default_model(self) -> str:
        """Return the default model for this provider."""
        pass

    @abstractmethod
    def generate(self, prompt: str, model: Optional[str] = None,
                 temperature: float = 1.0, max_tokens: Optional[int] = None,
                 thinking_level: Optional[str] = None, enable_search: bool = False) -> GenerationResult:
        """
        Generate a response for the given prompt.

        Args:
            prompt: The input prompt to send to the LLM.
            model: The model to use. If None, uses the default model.
            temperature: Sampling temperature (0.0 to 2.0).
            max_tokens: Maximum tokens to generate.
            thinking_level: Thinking level (low, medium, high, xhigh) for reasoning models.
            enable_search: Whether to enable web search tool.

        Returns:
            GenerationResult containing the response.
        """
        pass

    def generate_streaming(self, prompt: str, model: Optional[str] = None,
                          temperature: float = 1.0, max_tokens: Optional[int] = None,
                          thinking_level: Optional[str] = None, enable_search: bool = False,
                          callback: Optional[Callable[[str], None]] = None) -> GenerationResult:
        """
        Generate a response with streaming callback.

        Args:
            prompt: The input prompt to send to the LLM.
            model: The model to use. If None, uses the default model.
            temperature: Sampling temperature (0.0 to 2.0).
            max_tokens: Maximum tokens to generate.
            thinking_level: Thinking level (low, medium, high, xhigh) for reasoning models.
            enable_search: Whether to enable web search tool.
            callback: Optional callback function called with each content chunk.

        Returns:
            GenerationResult containing the complete response.
        """
        # Default implementation falls back to non-streaming
        return self.generate(prompt, model, temperature, max_tokens, thinking_level, enable_search)

    @abstractmethod
    def available_models(self) -> list[str]:
        """Return list of available models for this provider."""
        pass
