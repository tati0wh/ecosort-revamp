"""Consumidor de eventos (src/ecosort/ingestion/kafka_consumer.py), com broker falso.

O ponto central é a garantia "pelo menos uma vez": o offset só é confirmado
(commit) depois que o lote foi gravado na Bronze.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime

import pytest

from ecosort.ingestion.kafka_consumer import consume_events
from ecosort.streaming.events import InventoryItem, encode_event, simulate_camera_event
from fakes import FakeClock, FakeConsumer, FakeMessage

ITEM = InventoryItem("glass", "garbage-dataset/glass/g1.jpg")


def _mensagens(n: int, partition: int = 0) -> list[FakeMessage]:
    rng = random.Random(0)
    now = datetime(2026, 11, 26, tzinfo=UTC)
    return [FakeMessage(encode_event(simulate_camera_event(ITEM, rng, now)), offset_=i, partition_=partition) for i in range(n)]


class SinkFalso:
    """Guarda os lotes recebidos em vez de gravar Parquet e enviar ao storage."""

    def __init__(self, falha: bool = False):
        self.lotes: list[list[dict]] = []
        self.falha = falha

    def __call__(self, rows, settings):
        if self.falha:
            raise OSError("disco cheio")
        self.lotes.append(list(rows))
        return f"lote-{len(self.lotes)}"


def _consumir(settings, consumer, sink, count=None, timeout=30, clock=None):
    return consume_events(
        count=count,
        timeout_seconds=timeout,
        settings=settings,
        consumer=consumer,
        sink=sink,
        clock=clock or FakeClock(step=0.01),
        poll_seconds=0,
    )


def test_para_ao_atingir_count_e_faz_um_commit_depois_de_gravar(settings):
    consumer = FakeConsumer(_mensagens(5))
    sink = SinkFalso()

    resultado = _consumir(settings, consumer, sink, count=3)

    assert resultado == {"events": 3, "output": "lote-1"}
    assert len(sink.lotes) == 1 and len(sink.lotes[0]) == 3
    assert consumer.commits == 1
    assert len(consumer.messages) == 2  # o resto fica para a próxima execução


def test_registros_tem_linhagem_do_broker(settings):
    consumer = FakeConsumer(_mensagens(2, partition=1))
    sink = SinkFalso()

    _consumir(settings, consumer, sink, count=2)

    registro = sink.lotes[0][1]
    assert registro["kafka_partition"] == 1
    assert registro["kafka_offset"] == 1
    assert registro["kafka_topic"] == "residuos-eventos"
    assert registro["record_id"] == registro["event_id"]


def test_falha_ao_gravar_nao_confirma_offset(settings):
    # Se a gravação falha, o commit NÃO acontece: as mensagens serão lidas
    # de novo na próxima execução em vez de se perderem.
    consumer = FakeConsumer(_mensagens(3))

    with pytest.raises(OSError, match="disco cheio"):
        _consumir(settings, consumer, SinkFalso(falha=True), count=3)

    assert consumer.commits == 0


def test_para_no_timeout_e_grava_o_que_recebeu(settings):
    consumer = FakeConsumer(_mensagens(2))
    sink = SinkFalso()

    resultado = _consumir(settings, consumer, sink, count=10, timeout=5, clock=FakeClock(step=1))

    assert resultado["events"] == 2
    assert consumer.commits == 1


def test_sem_mensagens_nao_grava_nem_confirma(settings):
    consumer = FakeConsumer([])
    sink = SinkFalso()

    resultado = _consumir(settings, consumer, sink, count=5, timeout=3, clock=FakeClock(step=1))

    assert resultado == {"events": 0, "output": None}
    assert sink.lotes == []
    assert consumer.commits == 0


def test_mensagem_com_erro_do_broker_e_ignorada(settings):
    mensagens = _mensagens(2)
    mensagens.insert(1, FakeMessage(None, offset_=99, error_="PARTITION_EOF"))
    consumer = FakeConsumer(mensagens)
    sink = SinkFalso()

    resultado = _consumir(settings, consumer, sink, count=2)

    assert resultado["events"] == 2
    assert [r["kafka_offset"] for r in sink.lotes[0]] == [0, 1]


def test_consumidor_injetado_nao_e_fechado(settings):
    # Quem criou o consumidor é responsável por fechá-lo.
    consumer = FakeConsumer(_mensagens(1))
    _consumir(settings, consumer, SinkFalso(), count=1)
    assert consumer.closed is False


def test_para_quando_o_topico_fica_ocioso(settings):
    consumer = FakeConsumer(_mensagens(2))
    sink = SinkFalso()

    resultado = consume_events(
        timeout_seconds=30,
        settings=settings,
        consumer=consumer,
        sink=sink,
        clock=FakeClock(step=0.1),
        poll_seconds=0,
        idle_seconds=1,
        startup_seconds=0,
    )

    assert resultado["events"] == 2
    assert consumer.polls < 20  # parou pela ociosidade, bem antes do timeout de 30 s
    assert consumer.commits == 1
