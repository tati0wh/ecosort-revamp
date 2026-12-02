"""De ponta a ponta: Bronze -> Silver (Spark) -> Great Expectations -> dbt -> Gold.

Usa as mesmas funções do pipeline, sem Delta Lake e sem object storage.
"""

from __future__ import annotations

import json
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
    """Silver de exemplo: 3 imagens no batch (sem previsão) e 5 eventos de streaming.

    Os eventos cobrem cada caso da revisão humana (seed parametros_revisao:
    confiança < 0,80; P(bateria) >= 0,05 com outra classe prevista).
    """
    for nome in ["plastic/p1.jpg", "plastic/p2.jpg", "battery/b1.jpg"]:
        make_image(tmp_path / "ds" / "garbage-dataset" / nome)
    planned = bi.plan_batch(tmp_path / "ds", settings, "batch_1", T1)
    bi.write_metadata([p.record for p in planned], tmp_path / "bronze_batch.parquet")
    batch_df = spark.read.parquet(str(tmp_path / "bronze_batch.parquet"))

    casos = [
        # (classe real, classe prevista, confiança, P(bateria))
        ("glass", "glass", 0.90, 0.00),  # acerto confiante: segue direto
        ("glass", "glass", 0.60, 0.00),  # acerto, mas confiança baixa: revisão
        ("trash", "trash", 0.85, 0.15),  # confiante, mas pode ser bateria: revisão
        ("plastic", "glass", 0.90, 0.00),  # erro confiante: passa sem revisão
        ("battery", "trash", 0.95, 0.01),  # bateria errada e confiante: escapa (alerta!)
    ]
    rng = random.Random(0)
    eventos = []
    for i, (real, prevista, conf, p_bat) in enumerate(casos):
        event = simulate_camera_event(InventoryItem(real, f"garbage-dataset/{real}/x{i}.jpg", "test"), rng, T1)
        probs = {prevista: conf, "battery": p_bat} if prevista != "battery" else {"battery": conf}
        event = apply_prediction(event, Prediction(prevista, conf, probs), "teste-v1", T1)
        eventos.append(to_bronze_record(event, topic="t", partition=0, offset=i, ingested_at=T1))
    stream_df = _stream_df(spark, tmp_path, eventos)

    out = tmp_path / "silver" / "parquet" / "residuos"
    build_silver_frame(batch_df, stream_df).write.partitionBy("true_class").parquet(str(out))
    return out


def test_silver_passa_no_great_expectations(silver_dir):
    df = pd.read_parquet(silver_dir)

    resultados = run_expectations(df)

    falhas = [r.expectation_config.expectation_type for r in resultados if not r.success]
    assert falhas == []
    assert len(df) == 8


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

    # 3 plastic (2 batch + 1 streaming), 2 glass, 2 battery (1 batch + 1 streaming), 1 trash.
    assert por_classe["Plastic"] == (True, "coleta_seletiva", 3, 1)
    assert por_classe["Battery"] == (False, "logistica_reversa", 2, 1)
    assert por_classe["Trash"] == (False, "aterro", 1, 1)
    assert taxa == (8, 5)  # plastic e glass são recicláveis
    assert erros == 2


def _dbt_build(silver_dir, tmp_path, monkeypatch, extra_vars=None):
    duckdb_path = tmp_path / "ecosort.duckdb"
    monkeypatch.setenv("ECOSORT_DUCKDB_PATH", str(duckdb_path))
    monkeypatch.setenv("DBT_SEND_ANONYMOUS_USAGE_STATS", "false")
    variaveis = {"silver_path": silver_dir.as_posix(), **(extra_vars or {})}
    result = dbtRunner().invoke(
        [
            "build",
            "--project-dir", str(DBT_PROJECT_DIR),
            "--profiles-dir", str(DBT_PROJECT_DIR),
            "--target-path", str(tmp_path / "dbt_target"),
            "--log-path", str(tmp_path / "dbt_logs"),
            "--vars", json.dumps(variaveis),
        ]
    )
    assert result.success, result.exception  # alertas (warn) não fazem o build falhar
    alertas = sorted(r.node.name for r in result.result.results if r.status == "warn")
    return duckdb.connect(str(duckdb_path), read_only=True), alertas


def test_fila_de_revisao_aplica_as_regras_da_seed(silver_dir, tmp_path, monkeypatch):
    con, _ = _dbt_build(silver_dir, tmp_path, monkeypatch)
    try:
        fila = con.execute(
            "select predicted_class, confianca, revisao_motivo, prioridade from fct_fila_revisao"
        ).fetchall()
    finally:
        con.close()

    # Possível bateria primeiro (prioridade 1), depois confiança baixa.
    assert fila == [("trash", 0.85, "possivel_bateria", 1), ("glass", 0.6, "confianca_baixa", 2)]


def test_qualidade_do_modelo_no_conjunto_de_teste(silver_dir, tmp_path, monkeypatch):
    con, alertas = _dbt_build(silver_dir, tmp_path, monkeypatch)
    try:
        q = con.execute(
            """select previsoes, acuracia, taxa_revisao, aceitas_automaticamente, acuracia_automatica,
                      erros_sem_revisao, baterias_erradas, baterias_sem_revisao,
                      reciclavel_previsto_nao_reciclavel, nao_reciclavel_previsto_reciclavel
               from fct_qualidade_modelo where source_type = 'streaming'"""
        ).fetchone()
        diagonal = con.execute(
            "select sum(total) from fct_matriz_confusao where true_class = predicted_class"
        ).fetchone()[0]
    finally:
        con.close()

    # 5 previsões, 3 acertos; 2 foram para revisão; das 3 aceitas, 1 acerto.
    assert q == (5, 0.6, 0.4, 3, 0.3333, 2, 1, 1, 0, 0)
    assert diagonal == 3
    # A bateria prevista como lixo, confiante, escapou da revisão: alerta mesmo
    # com amostra pequena. Os alertas de acurácia esperam amostra mínima (100).
    assert alertas == ["alerta_bateria_sem_revisao"]


def test_alertas_de_acuracia_disparam_com_amostra_suficiente(silver_dir, tmp_path, monkeypatch):
    _, alertas = _dbt_build(silver_dir, tmp_path, monkeypatch, {"amostra_minima": 1})

    assert alertas == ["alerta_acuracia_automatica", "alerta_acuracia_teste", "alerta_bateria_sem_revisao"]
