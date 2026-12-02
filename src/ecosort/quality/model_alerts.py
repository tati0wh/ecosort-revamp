"""Alertas de qualidade do modelo vindos dos testes do dbt (etapa 7)."""

from __future__ import annotations

import json
from pathlib import Path


def quality_alerts(run_results_path: Path) -> list[str]:
    """Testes do dbt que terminaram em alerta (warn), lidos do run_results.json.

    Os alertas de qualidade do modelo não param o pipeline (os dados estão
    certos; o modelo é que piorou), mas não podem passar despercebidos no meio
    do log do dbt. Por isso são listados de novo, no fim, com destaque.
    """
    if not run_results_path.exists():
        return []
    results = json.loads(run_results_path.read_text(encoding="utf-8")).get("results", [])
    return sorted(
        f"{r['unique_id'].split('.')[-1]} ({r.get('failures') or 0} linha(s))"
        for r in results
        if r.get("status") == "warn"
    )
