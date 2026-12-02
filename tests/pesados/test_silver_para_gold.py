"""De ponta a ponta: Bronze -> Silver (Spark) -> Great Expectations -> dbt -> Gold.

Usa as mesmas funções do pipeline, sem Delta Lake e sem object storage.
"""

from __future__ import annotations

import os
import random
import sys
from datetime import UTC, datetime

import pytest

for modulo in ["pyspark", "pandas", "great_expectations", "dbt", "duckdb"]:
    pytest.importorskip(modulo)

import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
from dbt.cli.main import dbtRunner  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402

from ecosort.ingestion import batch_ingestion as bi  # noqa: E402
from ecosort.ingestion.kafka_consumer import bronze_frame  # noqa: E402
from ecosort.ml.classifier import Prediction  # noqa: E402
from ecosort.processing.spark_jobs import build_silver_frame  # noqa: E402
from ecosort.quality.validate_silver import run_expectations  # noqa: E402
from ecosort.streaming.events import InventoryItem, apply_prediction, simulate_camera_event, to_bronze_record  # noqa: E402
from ecosort.transformation.build_gold import DBT_PROJECT_DIR  # noqa: E402

pytestmark = pytest.mark.pesado

T1 = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)


def _stream_df(spark, tmp_path, eventos):
    """Grava os eventos em Parquet e lê com o Spark: o mesmo caminho da produção."""
    path = tmp_path / f"stream_{len(list(tmp_path.glob('stream_*')))}.parquet"
    bronze_frame(eventos).to_parquet(path, index=False)
    return spark.read.parquet(str(path))


@pytest.fixture(scope="module")
def spark():
    os.environ["PYSPARK_PYTHON"] = sys.executable
    session = (
        SparkSession.builder.master("local[1]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture
def silver_dir(spark, settings, tmp_path, make_image):
    """Silver de exemplo: 3 imagens no batch (sem previsão) e 4 eventos de streaming."""
    for nome in ["plastic/p1.jpg", "plastic/p2.jpg", "battery/b1.jpg"]:
        make_image(tmp_path / "ds" / "garbage-dataset" / nome)
    planned = bi.plan_batch(tmp_path / "ds", settings, "batch_1", T1)
    bi.write_metadata([p.record for p in planned], tmp_path / "bronze_batch.parquet")
    batch_df = spark.read.parquet(str(tmp_path / "bronze_batch.parquet"))

    rng = random.Random(0)
    eventos = []
    for i, classe in enumerate(["glass", "glass", "trash", "plastic"]):
        event = simulate_camera_event(InventoryItem(classe, f"garbage-dataset/{classe}/x{i}.jpg"), rng, T1)
        event = apply_prediction(event, Prediction(classe, 0.9, {classe: 0.9}), "teste-v1", T1)
        eventos.append(to_bronze_record(event, topic="t", partition=0, offset=i, ingested_at=T1))
    eventos[3]["predicted_class"] = "glass"  # um erro de classificação
    stream_df = _stream_df(spark, tmp_path, eventos)

    out = tmp_path / "silver" / "parquet" / "residuos"
    build_silver_frame(batch_df, stream_df).write.partitionBy("true_class").parquet(str(out))
    return out


def test_silver_passa_no_great_expectations(silver_dir):
    df = pd.read_parquet(silver_dir)

    resultados = run_expectations(df)

    falhas = [r.expectation_config.expectation_type for r in resultados if not r.success]
    assert falhas == []
    assert len(df) == 7


def test_great_expectations_barra_classe_desconhecida(silver_dir):
    df = pd.read_parquet(silver_dir)
    df["true_class"] = df["true_class"].astype(str)
    df.loc[0, "true_class"] = "isopor"

    resultados = run_expectations(df)

    assert not all(r.success for r in resultados)


def test_dbt_build_gera_a_gold_com_as_regras_da_seed(silver_dir, tmp_path, monkeypatch):
    duckdb_path = tmp_path / "ecosort.duckdb"
    monkeypatch.setenv("ECOSORT_DUCKDB_PATH", str(duckdb_path))
    monkeypatch.setenv("DBT_SEND_ANONYMOUS_USAGE_STATS", "false")

    result = dbtRunner().invoke(
        [
            "build",
            "--project-dir", str(DBT_PROJECT_DIR),
            "--profiles-dir", str(DBT_PROJECT_DIR),
            "--target-path", str(tmp_path / "dbt_target"),
            "--log-path", str(tmp_path / "dbt_logs"),
            "--vars", f'{{"silver_path": "{silver_dir.as_posix()}"}}',
        ]
    )
    assert result.success, result.exception

    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        por_classe = {
            row[0]: row[1:]
            for row in con.execute(
                "select class_label, recyclable, destino, total_itens, total_classificados from fct_residuos_por_classe"
            ).fetchall()
        }
        taxa = con.execute("select total_itens, total_reciclaveis from fct_taxa_reciclabilidade").fetchone()
        erros = con.execute(
            "select count(*) from int_residuos_classificados where is_correct = false"
        ).fetchone()[0]
    finally:
        con.close()

    # 3 plastic (2 batch + 1 streaming), 2 glass, 1 battery, 1 trash.
    assert por_classe["Plastic"] == (True, "coleta_seletiva", 3, 1)
    assert por_classe["Battery"] == (False, "logistica_reversa", 1, 0)
    assert por_classe["Trash"] == (False, "aterro", 1, 1)
    assert taxa == (7, 5)  # plastic e glass são recicláveis
    assert erros == 1
