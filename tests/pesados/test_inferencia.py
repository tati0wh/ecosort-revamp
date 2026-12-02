"""Inferência batch (src/ecosort/ml/inference.py) e junção das previsões na Silver."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from datetime import UTC, datetime

import pytest

pytest.importorskip("pandas")
pytest.importorskip("onnxruntime")

from ecosort import dataset  # noqa: E402
from ecosort.ingestion import batch_ingestion as bi  # noqa: E402
from ecosort.ml import inference  # noqa: E402
from ecosort.ml.classifier import Classifier, ensure_model, read_release  # noqa: E402

pytestmark = pytest.mark.pesado

T1 = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)
T2 = datetime(2026, 11, 27, 10, 0, tzinfo=UTC)


@pytest.fixture
def ambiente(settings, tiny_release, monkeypatch):
    """Dataset de amostra já ingerido na Bronze, com o modelo minúsculo configurado."""
    from ecosort import storage

    monkeypatch.setattr(storage, "ensure_buckets", lambda settings=None: None)
    monkeypatch.setattr(storage, "upload_file", lambda *args, **kwargs: None)
    s = replace(settings, allow_sample_data=True, model_release_path=tiny_release)
    dataset.create_sample_dataset(s)
    bi.run_batch_ingestion(s, now=T1)
    return s


def _classificador(s, version=None):
    release = read_release(s.model_release_path)
    model = ensure_model(release, s.model_cache_dir)
    return Classifier(model, release.labels_path, version or release.model_version)


def test_classifica_todas_as_imagens_na_primeira_vez(ambiente):
    import pandas as pd

    result = inference.classify_batch(ambiente)

    assert result["classified"] == 50
    df = pd.read_parquet(result["output"])
    assert list(df.columns) == inference.PREDICTION_COLUMNS
    assert df["model_version"].unique().tolist() == ["minusculo-v1"]
    probs = json.loads(df["class_probabilities"].iloc[0])
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)


def test_segunda_execucao_nao_reclassifica(ambiente):
    inference.classify_batch(ambiente)
    bi.run_batch_ingestion(ambiente, now=T2)  # nova carga das mesmas imagens

    assert inference.classify_batch(ambiente)["classified"] == 0


def test_imagem_nova_e_a_unica_classificada(ambiente, make_image):
    inference.classify_batch(ambiente)
    make_image(ambiente.kaggle_dataset_dir / "glass" / "nova.jpg")
    bi.run_batch_ingestion(ambiente, now=T2)

    assert inference.classify_batch(ambiente)["classified"] == 1


def test_modelo_novo_reclassifica_tudo(ambiente):
    inference.classify_batch(ambiente)

    result = inference.classify_batch(ambiente, classifier=_classificador(ambiente, version="minusculo-v2"))

    assert result["classified"] == 50
    assert "minusculo-v2" in result["output"]


def test_silver_junta_as_previsoes_da_versao_atual(ambiente):
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    from ecosort.processing.spark_jobs import _read_if_exists, build_silver_frame

    inference.classify_batch(ambiente)
    inference.classify_batch(ambiente, classifier=_classificador(ambiente, version="outra-versao"))

    os.environ["PYSPARK_PYTHON"] = sys.executable
    spark = (
        SparkSession.builder.master("local[1]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "1")
        .getOrCreate()
    )
    try:
        batch = _read_if_exists(spark, ambiente.bronze_dir / "batch_metadata")
        preds = _read_if_exists(spark, ambiente.bronze_dir / "predictions")  # as duas versões juntas
        silver = build_silver_frame(batch, None, preds, "minusculo-v1").collect()
    finally:
        spark.stop()

    assert len(silver) == 50  # uma linha por imagem, mesmo com duas versões de previsão
    assert {r["model_version"] for r in silver} == {"minusculo-v1"}
    assert all(r["predicted_class"] and r["class_probabilities"] for r in silver)
    assert all(r["is_correct"] is not None for r in silver)
