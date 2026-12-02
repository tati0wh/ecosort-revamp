"""Bronze -> Silver com Spark de verdade (src/ecosort/processing/spark_jobs.py).

Testes "pesados": precisam de PySpark, pandas e Java. Rodam no CI (job
"Spark, Great Expectations e dbt") e dentro do Docker. No Windows, sem
PySpark instalado, são pulados.
"""

from __future__ import annotations

import os
import random
import sys
from datetime import UTC, datetime

import pytest

pytest.importorskip("pyspark")
pytest.importorskip("pandas")

from pyspark.sql import SparkSession  # noqa: E402

from ecosort import dataset  # noqa: E402
from ecosort.contract import SILVER_COLUMNS, SIMULATED_MODEL_VERSION  # noqa: E402
from ecosort.ingestion import batch_ingestion as bi  # noqa: E402
from ecosort.ingestion.kafka_consumer import bronze_frame  # noqa: E402
from ecosort.ml.classifier import Prediction  # noqa: E402
from ecosort.processing.spark_jobs import SILVER_TYPES, build_silver_frame, deduplicate, to_silver  # noqa: E402
from ecosort.streaming.events import InventoryItem, apply_prediction, simulate_camera_event, to_bronze_record  # noqa: E402

pytestmark = pytest.mark.pesado

T1 = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)


def _stream_df(spark, tmp_path, eventos):
    """Grava os eventos em Parquet e lê com o Spark: o mesmo caminho da produção."""
    path = tmp_path / f"stream_{len(list(tmp_path.glob('stream_*')))}.parquet"
    bronze_frame(eventos).to_parquet(path, index=False)
    return spark.read.parquet(str(path))
T2 = datetime(2026, 11, 27, 10, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def spark():
    # Os workers do Spark precisam usar o mesmo Python do teste.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    session = (
        SparkSession.builder.master("local[1]")
        .appName("ecosort-testes")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture
def sem_storage(monkeypatch):
    """Troca o envio ao object storage por funções que não fazem nada."""
    from ecosort import storage

    enviados = []
    monkeypatch.setattr(storage, "ensure_buckets", lambda settings=None: None)
    monkeypatch.setattr(storage, "upload_file", lambda bucket, key, path, settings=None: enviados.append(key))
    return enviados


def _eventos(n: int, seed: int = 0) -> list[dict]:
    """Eventos já classificados (acerto: previsto = plastic), como o gravador da Bronze recebe."""
    rng = random.Random(seed)
    item = InventoryItem("plastic", "garbage-dataset/plastic/p1.jpg")
    pred = Prediction("plastic", 0.9, {"plastic": 0.9, "glass": 0.1})
    return [
        to_bronze_record(
            apply_prediction(simulate_camera_event(item, rng, T1), pred, "teste-v1", T1),
            topic="residuos-classificados", partition=0, offset=i, ingested_at=T1,
        )
        for i in range(n)
    ]


def _batch_df(spark, settings, tmp_path, make_image):
    make_image(tmp_path / "ds" / "garbage-dataset" / "Plastic" / "p1.jpg")
    make_image(tmp_path / "ds" / "garbage-dataset" / "glass" / "g1.jpg")
    planned = bi.plan_batch(tmp_path / "ds", settings, "batch_1", T1)
    path = tmp_path / "bronze_batch.parquet"
    bi.write_metadata([p.record for p in planned], path)
    return spark.read.parquet(str(path))


def test_batch_segue_o_contrato(spark, settings, tmp_path, make_image):
    silver = to_silver(_batch_df(spark, settings, tmp_path, make_image), "batch")

    assert silver.columns == list(SILVER_COLUMNS)
    assert dict(silver.dtypes) == SILVER_TYPES
    rows = {r["true_class"]: r for r in silver.collect()}
    assert set(rows) == {"plastic", "glass"}  # "Plastic" foi normalizado
    plastic = rows["plastic"]
    assert plastic["record_id"] == plastic["image_id"]
    assert plastic["predicted_class"] is None
    assert plastic["confidence"] is None
    assert plastic["is_correct"] is None
    # Comparação em texto, no fuso da sessão Spark (UTC): o collect() converteria
    # para o fuso local da máquina.
    ts = silver.selectExpr("cast(event_timestamp as string) as ts").first()["ts"]
    assert ts == "2026-11-26 10:00:00"


def test_streaming_segue_o_contrato(spark, tmp_path):
    df = _stream_df(spark, tmp_path, _eventos(3))

    silver = to_silver(df, "streaming")

    assert silver.columns == list(SILVER_COLUMNS)
    row = silver.collect()[0]
    assert row["record_id"] == row["event_id"]
    assert row["true_class"] == row["predicted_class"] == "plastic"
    assert row["model_version"] == "teste-v1"
    assert row["is_correct"] is True
    assert row["confidence"] == 0.9
    assert row["class_probabilities"] is not None


def test_previsao_simulada_antiga_e_descartada_na_silver(spark, tmp_path):
    # Eventos gravados antes da etapa 6b traziam uma previsão sorteada.
    # O evento continua na Silver; a previsão falsa não.
    eventos = _eventos(2)
    eventos[0].update(model_version=SIMULATED_MODEL_VERSION, class_probabilities=None, confidence=0.8)

    rows = {r["model_version"]: r for r in to_silver(_stream_df(spark, tmp_path, eventos), "streaming").collect()}

    antigo, novo = rows[None], rows["teste-v1"]
    assert antigo["true_class"] == "plastic"
    assert antigo["predicted_class"] is None and antigo["confidence"] is None and antigo["is_correct"] is None
    assert novo["predicted_class"] == "plastic" and novo["is_correct"] is True


def test_is_correct_detecta_erro_de_classificacao(spark, tmp_path):
    eventos = _eventos(1)
    eventos[0]["predicted_class"] = "Glass"

    row = to_silver(_stream_df(spark, tmp_path, eventos), "streaming").collect()[0]

    assert row["predicted_class"] == "glass"
    assert row["is_correct"] is False


def test_deduplicate_mantem_a_ingestao_mais_recente(spark):
    rows = [
        {"record_id": "a", "ingestion_timestamp": datetime(2026, 1, 1), "batch_id": "b1", "valor": 1},
        {"record_id": "a", "ingestion_timestamp": datetime(2026, 1, 2), "batch_id": "b2", "valor": 2},
        {"record_id": "b", "ingestion_timestamp": datetime(2026, 1, 1), "batch_id": "b1", "valor": 3},
    ]

    result = {r["record_id"]: r["valor"] for r in deduplicate(spark.createDataFrame(rows)).collect()}

    assert result == {"a": 2, "b": 3}


def test_evento_relido_aparece_uma_vez(spark, tmp_path):
    # Garantia "pelo menos uma vez": o mesmo evento pode chegar duas vezes à Bronze.
    eventos = _eventos(4)
    df = _stream_df(spark, tmp_path, eventos + eventos[:2])

    assert build_silver_frame(None, df).count() == 4


def test_rodar_a_ingestao_batch_duas_vezes_nao_duplica_a_silver(spark, settings, sem_storage):
    # O bug do projeto original: cada execução somava todas as imagens de novo.
    com_amostra = settings.__class__(**{**settings.__dict__, "allow_sample_data": True})
    dataset.create_sample_dataset(com_amostra)

    primeira = bi.run_batch_ingestion(com_amostra, now=T1)
    segunda = bi.run_batch_ingestion(com_amostra, now=T2)

    assert primeira["records"] == segunda["records"] == 50
    assert primeira["new_images"] == 50
    assert segunda["new_images"] == 0
    assert segunda["uploaded_images"] == 0  # nada reenviado ao storage

    bronze = spark.read.parquet(str(com_amostra.bronze_dir / "batch_metadata"))
    assert bronze.count() == 100  # a Bronze guarda o histórico das duas execuções

    silver = build_silver_frame(bronze, None)
    assert silver.count() == 50  # a Silver tem uma linha por imagem
    assert silver.select("batch_id").distinct().collect()[0]["batch_id"] == segunda["batch_id"]
