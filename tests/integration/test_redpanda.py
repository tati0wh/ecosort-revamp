"""Teste de integração: produtor e consumidor contra um Redpanda de verdade.

Só roda se a variável ECOSORT_TEST_KAFKA_BOOTSTRAP apontar para um broker:
- no CI, um Redpanda é iniciado só para este teste (localhost:9092);
- na sua máquina, com a stack no ar: localhost:29092.

Cada teste usa um tópico e um grupo com nome aleatório, para não interferir
nos dados do pipeline nem em outras execuções.
"""

from __future__ import annotations

import os
import random
import uuid
from dataclasses import replace

import pytest

from ecosort.ingestion.kafka_consumer import consume_events
from ecosort.ingestion.kafka_producer import produce_events
from ecosort.streaming import transport
from ecosort.streaming.events import InventoryItem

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
    )


def _produzir(settings, count, seed):
    return produce_events(
        count=count, settings=settings, rng=random.Random(seed), inventory=INVENTARIO, sleep=lambda _: None
    )


def _consumir(settings, count, timeout):
    sink = SinkEmMemoria()
    resultado = consume_events(count=count, timeout_seconds=timeout, settings=settings, sink=sink, poll_seconds=0.5)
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
