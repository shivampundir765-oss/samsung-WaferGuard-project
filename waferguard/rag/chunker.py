"""Section-level chunker for fab_8d_manuals.json (SOPs & historical 8D reports)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True, frozen=True)
class SOPChunk:
    """Single indexed SOP or 8D report section with fault-signature metadata."""

    chunk_id: str
    doc_id: str
    doc_type: str
    module: str
    title: str
    section_id: str
    text: str
    signatures: tuple[str, ...]
    sensors: tuple[str, ...]
    actions: tuple[str, ...]
    related_8d: tuple[str, ...]


def chunk_fab_manuals(manuals_path: Path) -> list[SOPChunk]:
    """Load fab_8d_manuals.json and emit one SOPChunk per section."""
    with manuals_path.open("r", encoding="utf-8") as fh:
        docs: list[dict[str, Any]] = json.load(fh)

    chunks: list[SOPChunk] = []
    for doc in docs:
        doc_id = str(doc["doc_id"])
        doc_type = str(doc.get("doc_type", "SOP"))
        module = str(doc.get("module", "GENERAL")).upper()
        title = str(doc.get("title", ""))
        related = tuple(str(x) for x in doc.get("related_8d", []))
        for sec in doc.get("sections", []):
            sec_id = str(sec["section_id"])
            chunks.append(
                SOPChunk(
                    chunk_id=sec_id,
                    doc_id=doc_id,
                    doc_type=doc_type,
                    module=module,
                    title=title,
                    section_id=sec_id,
                    text=str(sec["text"]),
                    signatures=tuple(str(s) for s in sec.get("signatures", [])),
                    sensors=tuple(str(s) for s in sec.get("sensors", [])),
                    actions=tuple(str(a) for a in sec.get("actions", [])),
                    related_8d=related,
                )
            )
    return chunks


def build_default_sop_corpus(out_path: Path) -> Path:
    """Create a starter fab_8d_manuals.json covering all 6 fault-signature families."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    corpus: list[dict[str, Any]] = [
        {
            "doc_id": "SOP-ETCH-114",
            "doc_type": "SOP",
            "module": "ETCH",
            "title": "Focus ring wear and edge uniformity limits",
            "sections": [
                {
                    "section_id": "SOP-ETCH-114.3",
                    "text": (
                        "If edge etch-rate non-uniformity exceeds 4% or RF forward power std "
                        "over 15 min exceeds 1.5% of setpoint above 350 RF_HOURS, hold lots, "
                        "schedule dry-clean and inspect focus ring."
                    ),
                    "signatures": ["Edge-Ring", "Edge-Loc"],
                    "sensors": ["RF_FWD_PWR_W", "RF_REFL_PWR_W", "RF_HOURS"],
                    "actions": ["HOLD_LOTS", "DRY_CLEAN", "INSPECT_FOCUS_RING"],
                }
            ],
            "related_8d": ["8D-2025-0317"],
        },
        {
            "doc_id": "8D-2025-0317",
            "doc_type": "8D",
            "module": "ETCH",
            "title": "Edge-Ring excursion traced to worn ETCH focus ring at 412 RF-hours",
            "sections": [
                {
                    "section_id": "8D-2025-0317.4",
                    "text": (
                        "Root cause confirmed on poly etch chamber: RF_FWD_PWR_W instability "
                        "and high RF_HOURS caused Edge-Ring pattern. Replaced focus ring and ran "
                        "wet clean."
                    ),
                    "signatures": ["Edge-Ring"],
                    "sensors": ["RF_FWD_PWR_W", "RF_HOURS"],
                    "actions": ["WET_CLEAN", "INSPECT_FOCUS_RING"],
                }
            ],
            "related_8d": [],
        },
        {
            "doc_id": "SOP-CVD-208",
            "doc_type": "SOP",
            "module": "CVD",
            "title": "Showerhead thermal drift and centre deposition uniformities",
            "sections": [
                {
                    "section_id": "SOP-CVD-208.2",
                    "text": (
                        "SHOWERHEAD_TEMP_C drift > 5 C from setpoint or post-PM pressure step "
                        "produces Center thickness bullseye signature. Hold lots and wet clean."
                    ),
                    "signatures": ["Center"],
                    "sensors": ["SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr"],
                    "actions": ["HOLD_LOTS", "WET_CLEAN"],
                },
                {
                    "section_id": "SOP-CVD-208.5",
                    "text": (
                        "Poor post-PM seasoning within 6 h of PM end causes pressure z-spikes "
                        "and localised particle cluster Loc defects."
                    ),
                    "signatures": ["Loc"],
                    "sensors": ["CHMBR_PRESS_mTorr"],
                    "actions": ["DRY_CLEAN", "MONITOR"],
                },
            ],
            "related_8d": ["8D-2025-0411"],
        },
        {
            "doc_id": "8D-2025-0411",
            "doc_type": "8D",
            "module": "CVD",
            "title": "Center bullseye excursion from CVD showerhead heater drift",
            "sections": [
                {
                    "section_id": "8D-2025-0411.4",
                    "text": (
                        "CVD oxide chamber SHOWERHEAD_TEMP_C drifted +11 C causing Center "
                        "signature across 6 cohort lots."
                    ),
                    "signatures": ["Center"],
                    "sensors": ["SHOWERHEAD_TEMP_C"],
                    "actions": ["HOLD_LOTS", "WET_CLEAN"],
                }
            ],
            "related_8d": [],
        },
        {
            "doc_id": "SOP-LITHO-089",
            "doc_type": "SOP",
            "module": "LITHO",
            "title": "Bake-plate zone Z2 thermal deviation control",
            "sections": [
                {
                    "section_id": "SOP-LITHO-089.1",
                    "text": (
                        "When HOTPLATE_Z2_C deviates from Z1/Z3 average by > 0.6 C, annular "
                        "CD shift produces Donut signature. Hold lots and recalibrate bake plate."
                    ),
                    "signatures": ["Donut"],
                    "sensors": ["HOTPLATE_Z2_C", "HOTPLATE_Z1_C", "HOTPLATE_Z3_C"],
                    "actions": ["HOLD_LOTS", "MONITOR"],
                }
            ],
            "related_8d": ["8D-2025-0192"],
        },
        {
            "doc_id": "8D-2025-0192",
            "doc_type": "8D",
            "module": "LITHO",
            "title": "Donut signature caused by bake-plate middle zone offset",
            "sections": [
                {
                    "section_id": "8D-2025-0192.4",
                    "text": (
                        "HOTPLATE_Z2_C drifted +1.2 C relative to Z1/Z3 producing Donut failure "
                        "ring at mid-radius."
                    ),
                    "signatures": ["Donut"],
                    "sensors": ["HOTPLATE_Z2_C"],
                    "actions": ["HOLD_LOTS", "MONITOR"],
                }
            ],
            "related_8d": [],
        },
        {
            "doc_id": "SOP-CMP-301",
            "doc_type": "SOP",
            "module": "CMP",
            "title": "CMP downforce and robot-arm vibration scratch prevention",
            "sections": [
                {
                    "section_id": "SOP-CMP-301.2",
                    "text": (
                        "CMP_DOWNFORCE_psi spikes or ROBOT_ARM_VIB_g bursts cause linear Scratch "
                        "defects across wafer radius. Hold lots and inspect pad/handler."
                    ),
                    "signatures": ["Scratch"],
                    "sensors": ["CMP_DOWNFORCE_psi", "ROBOT_ARM_VIB_g"],
                    "actions": ["HOLD_LOTS", "DRY_CLEAN"],
                }
            ],
            "related_8d": ["8D-2025-0504"],
        },
        {
            "doc_id": "8D-2025-0504",
            "doc_type": "8D",
            "module": "CMP",
            "title": "Scratch line excursion from CMP head downforce transient",
            "sections": [
                {
                    "section_id": "8D-2025-0504.4",
                    "text": (
                        "Elevated CMP_DOWNFORCE_psi and ROBOT_ARM_VIB_g bursts confirmed as "
                        "root cause of Scratch excursion."
                    ),
                    "signatures": ["Scratch"],
                    "sensors": ["CMP_DOWNFORCE_psi", "ROBOT_ARM_VIB_g"],
                    "actions": ["HOLD_LOTS", "DRY_CLEAN"],
                }
            ],
            "related_8d": [],
        },
    ]
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(corpus, fh, indent=2)
    return out_path
