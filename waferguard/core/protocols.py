"""Structural protocols, LLM provider ABC, and ProviderFactory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel

from waferguard.domain.descriptors import CohortStats, VisionSignature

if TYPE_CHECKING:
    import torch

    from waferguard.config import Settings


@dataclass(slots=True, frozen=True)
class Message:
    """Chat message passed to an LLMProvider."""

    role: str
    content: str


@dataclass(slots=True, frozen=True)
class ToolSpec:
    """Declarative tool contract passed to an LLMProvider."""

    name: str
    description: str
    parameters_schema: dict[str, Any]


@dataclass(slots=True, frozen=True)
class ToolCall:
    """Tool invocation requested by an LLM."""

    name: str
    arguments: dict[str, Any]


@dataclass(slots=True, frozen=True)
class LLMResult:
    """Structured response returned by LLMProvider.complete."""

    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    parsed: BaseModel | None = None


class FeatureExtractor(Protocol):
    """Strategy interface for extracting tabular features from wafer map tensors."""

    name: str

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
        """Extract features from array of shape [N, 3, 64, 64]."""
        ...


class TelemetryStore(Protocol):
    """Async telemetry cohort store protocol."""

    async def cohort(
        self,
        chamber_id: str,
        center_ts: datetime,
        window: timedelta,
    ) -> CohortStats:
        """Compute cohort yield and sensor drift stats around center_ts."""
        ...


class VisionModel(Protocol):
    """Protocol for wafer-map vision inference engines."""

    def analyze(self, batch: torch.Tensor) -> list[VisionSignature]:
        """Score a batch tensor of shape [B, 3, 64, 64]."""
        ...


class Retriever(Protocol):
    """Hybrid SOP and 8D retrieval protocol."""

    def retrieve(
        self,
        query: str,
        module: str | None = None,
        k: int = 4,
    ) -> list[dict[str, Any]]:
        """Return top-k ranked SOP/8D sections."""
        ...


class LLMProvider(ABC):
    """Abstract base class for pluggable LLM backends."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        """Execute a completion request with optional tool specs and structured output."""


class ProviderFactory:
    """Factory + registration decorator for LLMProvider implementations."""

    _registry: ClassVar[dict[str, type[LLMProvider]]] = {}

    @classmethod
    def register(cls, key: str) -> Callable[[type[LLMProvider]], type[LLMProvider]]:
        """Register an LLMProvider subclass under a configuration key."""

        def _decorator(provider_cls: type[LLMProvider]) -> type[LLMProvider]:
            cls._registry[key] = provider_cls
            return provider_cls

        return _decorator

    @classmethod
    def create(cls, settings: Settings) -> LLMProvider:
        """Instantiate the configured LLMProvider."""
        key = settings.llm_provider
        if key not in cls._registry:
            available = ", ".join(sorted(cls._registry)) or "<none>"
            raise KeyError(f"Unknown LLM provider '{key}'. Registered: {available}")
        return cls._registry[key](settings)

    @classmethod
    def registered_keys(cls) -> tuple[str, ...]:
        """Return sorted registered provider keys."""
        return tuple(sorted(cls._registry))
