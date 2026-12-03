from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import duckdb

from ecosort.config import Settings, get_settings
from ecosort.quality.model_alerts import quality_alerts
from ecosort.storage import ensure_buckets, upload_directory

# src/ecosort/transformation/build_gold.py -> raiz do projeto (no Docker: /app).
DBT_PROJECT_DIR = Path(__file__).resolve().parents[3] / "dbt"

GOLD_MODELS = [
    "fct_residuos_por_classe",
    "fct_taxa_reciclabilidade",
    "fct_volume_por_turno",
    "fct_serie_temporal",
    # Etapa 7: qualidade do modelo e revisão humana.
    "fct_fila_revisao",
    "fct_qualidade_modelo",
    "fct_matriz_confusao",
    "fct_monitoramento_diario",
]


def run_dbt_gold(settings: Settings | None = None) -> dict:
    settings = settings or get_settings()
    ensure_buckets(settings)
    settings.duckdb_path.parent.mkdir(parents=True, exist_ok=True)

    if settings.duckdb_path.exists():
        settings.duckdb_path.unlink()

    print("[dbt] Executando dbt build...")
    silver_path = (settings.silver_dir / "parquet" / "residuos").as_posix()
    subprocess.run(
        [
            "dbt", "build",
            "--project-dir", str(DBT_PROJECT_DIR),
            "--profiles-dir", str(DBT_PROJECT_DIR),
            "--vars", json.dumps({"silver_path": silver_path}),
        ],
        check=True,
    )

    export_dir = settings.gold_dir / "parquet"
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(settings.duckdb_path))
    try:
        for model in GOLD_MODELS:
            out_path = export_dir / f"{model}.parquet"
            con.execute(f"COPY (SELECT * FROM {model}) TO '{out_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        con.close()

    upload_directory(settings.storage_bucket_gold, "parquet", export_dir, settings)
    print(f"[dbt] Gold exportada para {export_dir} e DuckDB em {settings.duckdb_path}")
    alerts = quality_alerts(DBT_PROJECT_DIR / "target" / "run_results.json")
    for alert in alerts:
        print(f"[qualidade] ATENÇÃO, alerta do modelo: {alert}")
    return {
        "duckdb_path": str(settings.duckdb_path),
        "gold_parquet_dir": str(export_dir),
        "models": GOLD_MODELS,
        "alertas": alerts,
    }


if __name__ == "__main__":
    print(run_dbt_gold())
