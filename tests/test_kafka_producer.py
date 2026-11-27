"""Produtor de eventos (src/ecosort/ingestion/kafka_producer.py), com broker falso."""

from __future__ import annotations

import random

import pytest

from ecosort.ingestion.kafka_producer import produce_events
from ecosort.streaming.events import InventoryItem, decode_event
from fakes import FakeProducer

INVENTARIO = [
    InventoryItem("plastic", "garbage-dataset/plastic/p1.jpg"),
    InventoryItem("battery", "garbage-dataset/battery/b1.jpg"),
]


def _produzir(settings, producer, count=5, seed=1):
    return produce_events(
        count=count,
        settings=settings,
        producer=producer,
        rng=random.Random(seed),
        inventory=INVENTARIO,
        sleep=lambda _: None,  # não espera de verdade entre eventos
    )


def test_publica_a_quantidade_pedida_no_topico_certo(settings):
    producer = FakeProducer()

    enviados = _produzir(settings, producer, count=5)

    assert enviados == 5
    assert len(producer.messages) == 5
    assert {m["topic"] for m in producer.messages} == {settings.kafka_topic}


def test_chave_e_o_event_id_e_o_valor_e_json(settings):
    producer = FakeProducer()

    _produzir(settings, producer, count=3)

    for message in producer.messages:
        event = decode_event(message["value"])
        assert message["key"] == event["event_id"].encode()
        assert event["image_path"] in {item.image_path for item in INVENTARIO}


def test_mesma_semente_gera_os_mesmos_eventos(settings):
    a, b = FakeProducer(), FakeProducer()

    _produzir(settings, a, seed=10)
    _produzir(settings, b, seed=10)

    ids_a = [decode_event(m["value"])["event_id"] for m in a.messages]
    ids_b = [decode_event(m["value"])["event_id"] for m in b.messages]
    assert ids_a == ids_b


def test_count_zero_nao_publica_nada(settings):
    producer = FakeProducer()
    assert _produzir(settings, producer, count=0) == 0
    assert producer.messages == []


def test_erro_de_entrega_falha_em_vez_de_perder_eventos_em_silencio(settings):
    producer = FakeProducer(delivery_error="BROKER_INDISPONIVEL")

    with pytest.raises(RuntimeError, match="falharam na entrega"):
        _produzir(settings, producer)


def test_mensagens_sem_confirmacao_no_flush_falham(settings):
    producer = FakeProducer(pending_on_flush=2)

    with pytest.raises(RuntimeError, match="não foram confirmados"):
        _produzir(settings, producer)


def test_cameras_usam_so_o_split_de_teste(settings, tmp_path):
    from dataclasses import replace

    from ecosort.ingestion.kafka_producer import camera_image_paths

    manifesto = tmp_path / "split_manifest.csv"
    manifesto.write_text(
        "image_path,image_id,true_class,content_sha256,width,height,status,split,duplicate_of\n"
        "ds/plastic/1.jpg,i1,plastic,h1,6,6,ok,train,\n"
        "ds/plastic/2.jpg,i2,plastic,h2,6,6,ok,test,\n"
        "ds/plastic/3.jpg,i3,plastic,h1,6,6,duplicada,,ds/plastic/1.jpg\n",
        encoding="utf-8",
    )

    assert camera_image_paths(replace(settings, split_manifest_path=manifesto)) == {"ds/plastic/2.jpg"}
    assert camera_image_paths(replace(settings, split_manifest_path=tmp_path / "nao-existe.csv")) is None
