# ADR-003: Hypothesis-Testing Loop with Non-Bypassable Deterministic Gates

- **Status:** Accepted
- **Context:** An unconstrained LLM over fab telemetry risks blaming inspection tools (`INSP-11`), hallucinating SOP IDs, skipping competing hypotheses, or issuing autonomous chamber holds.
- **Decision:** Enforce `DownstreamBlameGate`, `FalsificationGate`, `CitationValidator`, `InjectionGuard`, and HMAC-signed `ApprovalGate` in deterministic Python/Pydantic layers around `AgentToolkit` and FastAPI `/approve`, backed by `@circuit_breaker` fallback to rule-based ranking (`DEGRADED` mode) and a SHA-256 `HashChainAuditLog`.
- **Consequences:** Zero downstream-blame dossiers, 100% falsification rigor, tamper-evident logs, and safe graceful degradation if any LLM provider goes offline.
