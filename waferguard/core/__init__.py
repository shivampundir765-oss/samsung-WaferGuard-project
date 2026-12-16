"""Core infrastructure: protocols, audit chain, decorators, concurrency."""

from waferguard.core.audit import AuditIntegrityError, HashChainAuditLog
from waferguard.core.concurrency import (
    extract_memmap_parallel,
    investigate_cohorts,
    run_in_process_pool,
)
from waferguard.core.decorators import (
    CircuitOpenError,
    circuit_breaker,
    immutable_audit_log,
    timed,
)
from waferguard.core.protocols import (
    FeatureExtractor,
    LLMProvider,
    LLMResult,
    Message,
    ProviderFactory,
    Retriever,
    TelemetryStore,
    ToolCall,
    ToolSpec,
    VisionModel,
)

__all__ = [
    "AuditIntegrityError",
    "CircuitOpenError",
    "FeatureExtractor",
    "HashChainAuditLog",
    "LLMProvider",
    "LLMResult",
    "Message",
    "ProviderFactory",
    "Retriever",
    "TelemetryStore",
    "ToolCall",
    "ToolSpec",
    "VisionModel",
    "circuit_breaker",
    "extract_memmap_parallel",
    "immutable_audit_log",
    "investigate_cohorts",
    "run_in_process_pool",
    "timed",
]
