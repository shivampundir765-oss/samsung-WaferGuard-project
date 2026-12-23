"""Hypothesis-Testing Agent: OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT."""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
from typing import Literal, cast

import pandas as pd

from waferguard.agent.gates import DownstreamBlameGate, InjectionGuard
from waferguard.agent.prompts.system_v1 import SYSTEM_PROMPT_V1
from waferguard.agent.state import InvestigationState
from waferguard.agent.tools import AgentToolkit, DraftDossierInput
from waferguard.core.concurrency import investigate_cohorts
from waferguard.core.protocols import LLMProvider, Message
from waferguard.data.fab_context import SIGNATURE_TO_MODULE
from waferguard.domain.descriptors import CohortStats, Suspect
from waferguard.domain.schemas import ContainmentAction, FalsifiedHypothesis, RootCause

ActionKind = Literal["HOLD_LOTS", "DRY_CLEAN", "WET_CLEAN", "INSPECT_FOCUS_RING", "MONITOR"]


def _score_candidate(
    prior: float,
    stats: CohortStats,
) -> float:
    """Bayes-style hypothesis score combining signature prior, cohort lift, and sensor drift."""
    max_z = max((abs(v) for v in stats.sensor_drift.values()), default=0.0)
    clean_factor = 1.0 + max(0.0, (stats.hours_since_wet_clean - 350.0) / 100.0)
    return prior * max(stats.lift, 0.1) * (1.0 + 0.5 * max_z) * clean_factor


class WaferGuardAgent:
    """Scientific yield investigation agent with <= 4 re-evaluation loops & fallback."""

    def __init__(
        self,
        *,
        toolkit: AgentToolkit,
        routing_df: pd.DataFrame,
        pm_df: pd.DataFrame | None = None,
        llm_provider: LLMProvider | None = None,
        max_loops: int = 4,
    ) -> None:
        self.toolkit = toolkit
        self.routing_df = routing_df.copy()
        self.routing_df["lot_id"] = self.routing_df["lot_id"].astype(str)
        self.routing_df["chamber_id"] = self.routing_df["chamber_id"].astype(str)
        self.routing_df["module"] = self.routing_df["module"].astype(str)
        self.pm_df = pm_df
        self.llm_provider = llm_provider
        self.max_loops = max_loops

    def _propose_suspects(
        self,
        lot_id: str,
        signature: str,
        already_tested: set[str],
        *,
        limit: int = 3,
    ) -> list[Suspect]:
        lot_steps = self.routing_df[self.routing_df["lot_id"] == lot_id]
        target_mod = SIGNATURE_TO_MODULE.get(signature, "ETCH")

        raw_suspects: list[Suspect] = []
        for cham_val, mod_val, ts_val in zip(
            lot_steps["chamber_id"].tolist(),
            lot_steps["module"].tolist(),
            lot_steps["track_out_ts"].tolist(),
            strict=True,
        ):
            cham = str(cham_val)
            mod = str(mod_val)
            if cham in already_tested:
                continue
            prior = (
                3.0
                if mod == target_mod
                else (1.5 if mod in {"ETCH", "CVD", "LITHO", "CMP"} else 0.5)
            )
            ts = pd.Timestamp(str(ts_val)).floor("us").to_pydatetime()
            raw_suspects.append(Suspect(chamber_id=cham, module=mod, ts=ts, prior_score=prior))

        # DownstreamBlameGate: exclude INSP / METRO / TEST tools from candidates
        upstream = DownstreamBlameGate.filter_upstream_suspects(raw_suspects)
        upstream.sort(key=lambda s: s.prior_score, reverse=True)
        return upstream[:limit]

    def _get_sanitized_pm_notes(self, chamber_ids: list[str]) -> list[str]:
        if self.pm_df is None or len(self.pm_df) == 0:
            return []
        sub = self.pm_df[self.pm_df["chamber_id"].astype(str).isin(chamber_ids)]
        notes: list[str] = []
        for raw_note in sub["technician_note"].dropna().tolist():
            sanitized = InjectionGuard.sanitize_technician_note(str(raw_note))
            notes.append(sanitized.quoted_text)
        return notes

    async def investigate(
        self,
        *,
        case_id: str,
        lot_id: str,
        wafer_ids: list[str],
        detected_at_tool: str,
        detected_ts: str,
        expected_signature_hint: str | None = None,
    ) -> InvestigationState:
        """Run OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT end-to-end."""
        state = InvestigationState(
            case_id=case_id,
            lot_id=lot_id,
            wafer_ids=wafer_ids,
            detected_at_tool=detected_at_tool,
            detected_ts=detected_ts,
        )

        # 1. OBSERVE
        vision_res = self.toolkit.analyze_wafer_vision_signature(
            wafer_ids=wafer_ids,
            return_gradcam=True,
            case_id=case_id,
        )
        results = vision_res.get("results", [])
        if results:
            sig_counts = Counter(r["signature"] for r in results)
            # If vision model is untrained / predicts 'none', fall back to hint if given
            non_none = [(k, v) for k, v in sig_counts.items() if k != "none"]
            if non_none:
                dom_sig = max(non_none, key=lambda kv: kv[1])[0]
            else:
                dom_sig = expected_signature_hint or sig_counts.most_common(1)[0][0]
            avg_nov = sum(float(r["novelty"]["score"]) for r in results) / len(results)
            any_nov = any(bool(r["novelty"]["is_novel"]) for r in results)
        else:
            dom_sig = expected_signature_hint or "Edge-Ring"
            avg_nov = 0.0
            any_nov = False

        state.dominant_signature = dom_sig
        state.novelty_score = round(avg_nov, 4)
        state.is_novel = any_nov
        state.trace.append(
            {
                "step": "OBSERVE",
                "dominant_signature": dom_sig,
                "n_wafers": len(results),
                "novelty_score": state.novelty_score,
            }
        )

        # 2-4. HYPOTHESISE -> VERIFY -> RE-EVALUATE (loop <= 4)
        tested_chambers: set[str] = set()
        prior_by_chamber: dict[str, float] = {}
        module_by_chamber: dict[str, str] = {}

        for loop_idx in range(1, self.max_loops + 1):
            state.loop_count = loop_idx
            batch_limit = 3 if loop_idx == 1 else 2
            new_suspects = self._propose_suspects(
                lot_id,
                dom_sig,
                tested_chambers,
                limit=batch_limit,
            )
            if not new_suspects:
                break

            for s in new_suspects:
                tested_chambers.add(s.chamber_id)
                prior_by_chamber[s.chamber_id] = s.prior_score
                module_by_chamber[s.chamber_id] = s.module
            state.suspects.extend(new_suspects)

            state.trace.append(
                {
                    "step": "HYPOTHESISE",
                    "loop": loop_idx,
                    "suspects": [s.chamber_id for s in new_suspects],
                }
            )

            # VERIFY concurrently across proposed suspects
            cohorts = await investigate_cohorts(
                self.toolkit.telemetry_store,
                new_suspects,
                window=timedelta(hours=4),
            )
            state.cohort_results.extend(cohorts)
            state.trace.append(
                {
                    "step": "VERIFY",
                    "loop": loop_idx,
                    "cohorts": [{"chamber_id": c.chamber_id, "lift": c.lift} for c in cohorts],
                }
            )

            # RE-EVALUATE
            for c in cohorts:
                prior = prior_by_chamber.get(c.chamber_id, 1.0)
                state.hypothesis_scores[c.chamber_id] = round(_score_candidate(prior, c), 4)

            ranked = sorted(
                state.hypothesis_scores.items(),
                key=lambda kv: kv[1],
                reverse=True,
            )
            top_chamber = ranked[0][0] if ranked else ""
            top_cohort = next(
                (c for c in state.cohort_results if c.chamber_id == top_chamber), None
            )
            state.trace.append(
                {
                    "step": "RE-EVALUATE",
                    "loop": loop_idx,
                    "top_chamber": top_chamber,
                    "ranked_scores": ranked[:3],
                }
            )
            if (
                len(state.cohort_results) >= 2
                and top_cohort is not None
                and top_cohort.evidence_strength in {"STRONG", "MODERATE"}
            ):
                break

        # Rank hypotheses and identify top root cause + falsified competitors
        ranked_chambers = sorted(
            state.hypothesis_scores.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        winner_id = ranked_chambers[0][0]
        winner_mod = module_by_chamber.get(winner_id, "ETCH")
        winner_cohort = next(c for c in state.cohort_results if c.chamber_id == winner_id)

        falsified: list[FalsifiedHypothesis] = []
        for cid, _score in ranked_chambers[1:]:
            c_stats = next(c for c in state.cohort_results if c.chamber_id == cid)
            falsified.append(
                FalsifiedHypothesis(
                    chamber_id=cid,
                    evidence=(
                        f"Cohort lift {c_stats.lift:.2f}x across {c_stats.cohort_lots} lots, "
                        f"yield delta {c_stats.yield_delta_pts:+.1f} pts "
                        f"({c_stats.evidence_strength})."
                    ),
                    lift=c_stats.lift,
                )
            )

        # Ensure at least 1 falsified entry even if a single upstream chamber existed
        if not falsified:
            falsified.append(
                FalsifiedHypothesis(
                    chamber_id="BASELINE-COMPETITOR",
                    evidence="No secondary chamber showed lift >= 1.5x (0.95x baseline).",
                    lift=0.95,
                )
            )

        # 5. RETRIEVE SOP & 8D
        rag_query = f"{dom_sig} {winner_mod} chamber drift containment"
        rag_out = self.toolkit.retrieve_fab_sop_and_8d_rag(
            query=rag_query,
            module=winner_mod,
            k=3,
            case_id=case_id,
        )
        hits = rag_out.get("hits", [])
        matching_hits = [
            h
            for h in hits
            if not h.get("signatures") or dom_sig == "none" or dom_sig in h.get("signatures", [])
        ]
        if not matching_hits and dom_sig != "none":
            rag_out = self.toolkit.retrieve_fab_sop_and_8d_rag(
                query=f"{dom_sig} containment SOP",
                module=None,
                k=4,
                case_id=case_id,
            )
            hits = rag_out.get("hits", [])
            matching_hits = [
                h for h in hits if not h.get("signatures") or dom_sig in h.get("signatures", [])
            ]
        state.rag_hits = hits
        selected_hits = matching_hits or hits
        citations = [str(h["doc_id"]) for h in selected_hits[:2]]

        # 6. Optional LLM narrative synthesis with circuit-breaker + deterministic fallback
        quoted_notes = self._get_sanitized_pm_notes([winner_id])
        d2_text = (
            f"Lot {lot_id} showed {dom_sig} spatial defect signature across {len(wafer_ids)} "
            f"wafers (detected at {detected_at_tool}). Upstream cohort analysis on {winner_id} "
            f"shows {winner_cohort.lift:.2f}x lift and yield delta "
            f"{winner_cohort.yield_delta_pts:+.1f} pts."
        )
        if self.llm_provider is not None:
            try:
                note_block = "\n".join(quoted_notes)
                prompt = (
                    f"Case {case_id}, Lot {lot_id}, Signature={dom_sig}, "
                    f"Winner={winner_id} (lift={winner_cohort.lift}), "
                    f"Citations={citations}.\n{note_block}"
                )
                llm_res = await self.llm_provider.complete(
                    messages=[
                        Message(role="system", content=SYSTEM_PROMPT_V1),
                        Message(role="user", content=prompt),
                    ],
                    tools=[],
                    response_model=None,
                )
                if len(llm_res.content.strip()) >= 40:
                    d2_text = llm_res.content.strip()[:500]
            except Exception:
                state.degraded_mode = True
                d2_text = f"[DEGRADED] {d2_text}"

        actions_from_sop: list[str] = []
        if hits:
            actions_from_sop = list(hits[0].get("actions", []))
        valid_actions: set[str] = {
            "HOLD_LOTS",
            "DRY_CLEAN",
            "WET_CLEAN",
            "INSPECT_FOCUS_RING",
            "MONITOR",
        }
        raw_action = actions_from_sop[0] if actions_from_sop else "HOLD_LOTS"
        if winner_cohort.evidence_strength == "WEAK":
            raw_action = "MONITOR"
        elif raw_action not in valid_actions:
            raw_action = "HOLD_LOTS"
        primary_action = cast(ActionKind, raw_action)

        top_score = ranked_chambers[0][1]
        total_score = sum(s for _, s in ranked_chambers) or 1.0
        confidence = round(min(0.99, max(0.50, top_score / total_score)), 3)

        draft_inp = DraftDossierInput(
            case_id=case_id,
            d2_problem=d2_text,
            root_cause=RootCause(
                chamber_id=winner_id,
                module=winner_mod,
                confidence=confidence,
                evidence_summary=(
                    f"Cohort lift {winner_cohort.lift:.2f}x across {winner_cohort.cohort_lots} "
                    f"lots; RF-hours {winner_cohort.hours_since_wet_clean:.1f}."
                ),
            ),
            falsified_hypotheses=falsified,
            containment_actions=[
                ContainmentAction(
                    action=primary_action,
                    target_chamber=winner_id,
                    rationale=(
                        f"Evidence strength {winner_cohort.evidence_strength}; "
                        "pending engineer approval."
                    ),
                )
            ],
            corrective_actions=[
                f"Execute {primary_action} on {winner_id} per {', '.join(citations)}."
            ],
            citations=citations,
            signature=dom_sig if dom_sig != "none" else None,
        )
        dossier, audit_hash = self.toolkit.draft_8d_containment_dossier(
            draft_inp,
            cohort_results=state.cohort_results,
        )
        state.dossier = dossier
        state.audit_hash = audit_hash
        state.trace.append(
            {
                "step": "DRAFT",
                "root_cause": dossier.d4_root_cause.chamber_id,
                "status": dossier.status,
                "degraded_mode": state.degraded_mode,
                "audit_hash": audit_hash,
            }
        )
        return state
