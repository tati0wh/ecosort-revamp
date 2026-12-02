"""Teste de integração: câmeras, classificador e gravador contra um Redpanda de verdade.

Só roda se a variável ECOSORT_TEST_KAFKA_BOOTSTRAP apontar para um broker:
- no CI, um Redpanda é iniciado só para este teste (localhost:9092);
- na sua máquina, com a stack no ar: localhost:29092.

Cada teste usa um tópico e um grupo com nome aleatório, para não interferir
nos dados do pipeline nem em outras execuções.
"""

from __future__ import annotations

import json
import os
import random
import uuid
from dataclasses import replace

import pytest
from PIL import Image

from ecosort.ingestion.kafka_consumer import consume_events
from ecosort.ingestion.kafka_producer import produce_events
from ecosort.streaming import transport
from ecosort.streaming.classifier_service import classify_stream
from ecosort.streaming.events import InventoryItem, encode_event

BOOTSTRAP = os.getenv("ECOSORT_TEST_KAFKA_BOOTSTRAP")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not BOOTSTRAP, reason="defina ECOSORT_TEST_KAFKA_BOOTSTRAP para rodar contra um broker"),
]

INVENTARIO = [
    InventoryItem("paper", "garbage-dataset/paper/p1.jpg"),
    InventoryItem("metal", "garbage-dataset/metal/m1.jpg"),
]


class SinkEmMemoria:
    def __init__(self):
        self.rows: list[dict] = []

    def __call__(self, rows, settings):
        self.rows.extend(rows)
        return "memoria"


@pytest.fixture
def broker_settings(settings):
    sufixo = uuid.uuid4().hex[:8]
    return replace(
        settings,
        kafka_bootstrap_servers=BOOTSTRAP,
        kafka_topic=f"teste-eventos-{sufixo}",
        kafka_consumer_group=f"teste-grupo-{sufixo}",
        kafka_classified_topic=f"teste-classificados-{sufixo}",
        kafka_dlq_topic=f"teste-dlq-{sufixo}",
        kafka_classifier_group=f"teste-classificador-{sufixo}",
    )


def _produzir(settings, count, seed):
    return produce_events(
        count=count, settings=settings, rng=random.Random(seed), inventory=INVENTARIO, sleep=lambda _: None
    )


def _consumir(settings, count, timeout):
    """Gravador da Bronze lendo direto o tópico das câmeras (sem o classificador)."""
    sink = SinkEmMemoria()
    direto = replace(settings, kafka_classified_topic=settings.kafka_topic)
    resultado = consume_events(count=count, timeout_seconds=timeout, settings=direto, sink=sink, poll_seconds=0.5)
    return resultado, sink.rows


def test_ensure_topic_cria_uma_vez(broker_settings):
    assert transport.ensure_topic(BOOTSTRAP, broker_settings.kafka_topic) is True
    assert transport.ensure_topic(BOOTSTRAP, broker_settings.kafka_topic) is False


def test_ida_e_volta_e_offset_confirmado(broker_settings):
    assert _produzir(broker_settings, count=10, seed=1) == 10

    resultado, rows = _consumir(broker_settings, count=10, timeout=40)
    assert resultado["events"] == 10
    assert len({r["event_id"] for r in rows}) == 10
    assert {r["kafka_topic"] for r in rows} == {broker_settings.kafka_topic}

    # O offset foi confirmado: o mesmo grupo não relê as mensagens antigas.
    resultado, _ = _consumir(broker_settings, count=1, timeout=8)
    assert resultado["events"] == 0

    # Mensagens novas continuam chegando a partir de onde o grupo parou.
    _produzir(broker_settings, count=3, seed=2)
    resultado, novas = _consumir(broker_settings, count=3, timeout=40)
    assert resultado["events"] == 3
    assert not {r["event_id"] for r in novas} & {r["event_id"] for r in rows}


CORES = {"battery": (220, 10, 10), "biological": (10, 220, 10), "cardboard": (10, 10, 220)}


@pytest.fixture
def classificador(tiny_release, tmp_path):
    pytest.importorskip("onnxruntime")
    from ecosort.ml import classifier as C

    release = C.read_release(tiny_release)
    return C.Classifier(C.ensure_model(release, tmp_path / "cache"), release.labels_path, release.model_version)


def _ler_topico(settings, topic, timeout=20):
    consumer = transport.make_consumer(BOOTSTRAP, f"leitor-{uuid.uuid4().hex[:8]}")
    consumer.subscribe([topic])
    mensagens = []
    try:
        for _ in range(int(timeout / 0.5)):
            msg = consumer.poll(0.5)
            if msg is not None and not msg.error():
                mensagens.append(json.loads(msg.value()))
            elif mensagens:
                break
    finally:
        consumer.close()
    return mensagens


def test_cameras_classificador_e_gravador_de_ponta_a_ponta(broker_settings, classificador):
    # Dataset de teste: fotos de uma cor só, que o modelo minúsculo reconhece.
    inventario = []
    for classe, cor in CORES.items():
        relativo = f"standardized_384/{classe}/{classe}.jpg"
        path = broker_settings.kaggle_dataset_dir / relativo
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), cor).save(path)
        inventario.append(InventoryItem(classe, relativo, "test"))

    produce_events(count=9, settings=broker_settings, rng=random.Random(3), inventory=inventario, sleep=lambda _: None)
    # Um evento apontando para uma foto que não existe: deve ir para a fila de erros.
    produtor = transport.make_producer(BOOTSTRAP)
    ruim = {"event_id": "foto-sumida", "image_path": "standardized_384/battery/nao-existe.jpg", "true_class": "battery"}
    produtor.produce(broker_settings.kafka_topic, key=b"foto-sumida", value=encode_event(ruim))
    assert produtor.flush(10) == 0

    resultado = classify_stream(
        settings=broker_settings, classifier=classificador, timeout_seconds=60, idle_seconds=5, poll_seconds=0.5
    )
    assert resultado["classified"] == 9
    assert resultado["failed"] == 1

    sink = SinkEmMemoria()
    gravados = consume_events(
        settings=broker_settings, sink=sink, timeout_seconds=60, idle_seconds=5, poll_seconds=0.5
    )
    assert gravados["events"] == 9
    assert {r["kafka_topic"] for r in sink.rows} == {broker_settings.kafka_classified_topic}
    assert all(r["predicted_class"] == r["true_class"] for r in sink.rows)  # o modelo acertou as cores
    assert {r["model_version"] for r in sink.rows} == {"minusculo-v1"}

    [erro] = _ler_topico(broker_settings, broker_settings.kafka_dlq_topic)
    assert erro["event"]["event_id"] == "foto-sumida"
    assert erro["error"].startswith("FileNotFoundError")

    # Offsets confirmados: rodar o classificador de novo não reclassifica nada.
    de_novo = classify_stream(
        settings=broker_settings, classifier=classificador, timeout_seconds=20, idle_seconds=3, poll_seconds=0.5
    )
    assert de_novo["classified"] == de_novo["failed"] == 0
