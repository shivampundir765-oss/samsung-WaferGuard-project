"""Locust load test for 20 concurrent excursion investigations against WaferGuard API."""

from __future__ import annotations

import json
import time
from pathlib import Path

from locust import HttpUser, between, task


def _load_sample_cases() -> list[dict[str, object]]:
    path = Path("eval_sets/investigations.jsonl")
    if not path.exists():
        return [
            {
                "lot_id": "LOT-10003",
                "wafer_ids": ["LOT-10003-W01", "LOT-10003-W02"],
                "detected_at_tool": "INSP-11",
                "detected_ts": "2026-10-02T04:00:00+00:00",
            }
        ]
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


_CASES = _load_sample_cases()


class YieldEngineerUser(HttpUser):
    """Simulates a fab shift engineer submitting and polling excursion triages."""

    wait_time = between(0.2, 1.0)
    _idx = 0

    @task(3)
    def run_excursion_triage(self) -> None:
        case = _CASES[self._idx % len(_CASES)]
        self._idx += 1
        res = self.client.post(
            "/v1/excursions",
            json={
                "lot_id": case["lot_id"],
                "wafer_ids": list(case["wafer_ids"])[:4],  # type: ignore[arg-type]
                "detected_at_tool": case["detected_at_tool"],
                "detected_ts": case["detected_ts"],
            },
            name="POST /v1/excursions",
        )
        if res.status_code != 202:
            return
        case_id = res.json()["case_id"]
        for _ in range(20):
            poll = self.client.get(f"/v1/excursions/{case_id}", name="GET /v1/excursions/{id}")
            if poll.status_code == 200 and poll.json().get("status") != "INVESTIGATING":
                break
            time.sleep(0.1)

    @task(1)
    def check_health(self) -> None:
        self.client.get("/v1/health", name="GET /v1/health")
