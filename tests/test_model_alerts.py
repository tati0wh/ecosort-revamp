"""Leitura dos alertas de qualidade do modelo (src/ecosort/quality/model_alerts.py)."""

from __future__ import annotations

import json

from ecosort.quality.model_alerts import quality_alerts


def test_lista_so_os_testes_em_alerta(tmp_path):
    run_results = tmp_path / "run_results.json"
    run_results.write_text(
        json.dumps(
            {
                "results": [
                    {"unique_id": "test.ecosort_dbt.alerta_bateria_sem_revisao", "status": "warn", "failures": 1},
                    {"unique_id": "test.ecosort_dbt.alerta_acuracia_teste", "status": "pass", "failures": 0},
                    {"unique_id": "model.ecosort_dbt.fct_qualidade_modelo", "status": "success", "failures": None},
                ]
            }
        ),
        encoding="utf-8",
    )

    assert quality_alerts(run_results) == ["alerta_bateria_sem_revisao (1 linha(s))"]


def test_sem_arquivo_nao_ha_alertas(tmp_path):
    assert quality_alerts(tmp_path / "nao-existe.json") == []
