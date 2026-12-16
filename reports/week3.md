# Week 3 Report — SOP/8D Hybrid RAG & Hypothesis-Testing Agent

## Summary
Built the section-level SOP/8D hybrid retriever (`FAISS IndexFlatIP` + `BM25Okapi`) and the `WaferGuardAgent` hypothesis-testing loop (`OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT`) protected by deterministic safety gates.

## Key Outcomes
- **Hybrid RAG:** `1.0` `Recall@3` on `eval_sets/sop_queries.jsonl`; P95 search latency `2.72 ms` (budget `< 150 ms`).
- **Safety Gates:** `DownstreamBlameGate` blocks `INSP`/`METRO`/`TEST`; `FalsificationGate` enforces $\ge 1$ competing chamber refuted with numeric telemetry; `CitationValidator` eliminates hallucinated or signature-mismatched SOP IDs; `ApprovalGate` requires signed HMAC tokens; `InjectionGuard` sanitizes all 5 adversarial prompts in `eval_sets/attacks.jsonl`.
- **60-Case Agent Evaluation:** `95.0%` Top-1 chamber accuracy, `100.0%` Top-3 accuracy, `100%` falsification rigor, `0%` downstream blame, `100%` citation validity, `0` unauthorised actions, `0.328 s` P95 TTVRC.

See [agent_eval_v1.md](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/agent_eval_v1.md) for failure analysis and annotated traces.
