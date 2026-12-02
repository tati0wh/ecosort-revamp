"""Lógica pura dos eventos de câmera (src/ecosort/streaming/events.py)."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime

import pytest

from ecosort.contract import image_id_from_path
from ecosort.ml.classifier import Prediction
from ecosort.streaming import events
from ecosort.streaming.events import InventoryItem

AGORA = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)
ITEM = InventoryItem("plastic", "garbage-dataset/plastic/p1.jpg")


def test_build_inventory_lista_imagens_com_caminho_relativo(tmp_path, make_image):
    make_image(tmp_path / "garbage-dataset" / "plastic" / "a.jpg")
    make_image(tmp_path / "garbage-dataset" / "Battery" / "b.png")
    (tmp_path / "garbage-dataset" / "plastic" / "leia-me.txt").write_text("x")

    inventory = events.build_inventory(tmp_path)

    assert inventory == [
        InventoryItem("battery", "garbage-dataset/Battery/b.png"),
        InventoryItem("plastic", "garbage-dataset/plastic/a.jpg"),
    ]


def test_build_inventory_vazio_falha(tmp_path):
    with pytest.raises(RuntimeError, match="vazio"):
        events.build_inventory(tmp_path)


def test_evento_tem_o_contrato_esperado():
    event = events.simulate_camera_event(ITEM, random.Random(42), AGORA)

    assert set(event) == {
        "event_id", "camera_id", "timestamp", "image_path", "image_id", "true_class", "split",
        "route_id", "turno_simulado", "source_type",
    }
    assert event["timestamp"] == "2026-11-26T12:00:00+00:00"
    assert event["image_path"] == ITEM.image_path
    assert event["true_class"] == "plastic"
    assert event["image_id"] == image_id_from_path(ITEM.image_path)
    assert event["camera_id"] in events.CAMERAS
    assert event["turno_simulado"] in events.TURNOS
    assert event["route_id"] in {f"ROTA-{n:02d}" for n in range(1, events.N_ROTAS + 1)}
    assert event["source_type"] == "streaming"


def test_camera_nao_publica_previsao():
    # Até a etapa 6a, a "previsão" era a classe verdadeira com confiança sorteada.
    # Agora a câmera só fotografa; quem classifica é o serviço do modelo.
    event = events.simulate_camera_event(ITEM, random.Random(1), AGORA)
    assert not {"predicted_class", "confidence", "model_version", "class_probabilities"} & set(event)


def test_apply_prediction_acrescenta_a_previsao_sem_alterar_o_evento():
    event = events.simulate_camera_event(ITEM, random.Random(1), AGORA)
    original = dict(event)
    pred = Prediction("glass", 0.8123456789, {"glass": 0.812346, "plastic": 0.187654})

    classified = events.apply_prediction(event, pred, "modelo-v1", AGORA)

    assert event == original  # o evento recebido não é modificado
    assert {k: classified[k] for k in original} == original
    assert classified["predicted_class"] == "glass"
    assert classified["confidence"] == 0.812346
    assert json.loads(classified["class_probabilities"]) == {"glass": 0.812346, "plastic": 0.187654}
    assert classified["model_version"] == "modelo-v1"
    assert classified["classified_at"] == AGORA.isoformat()


def test_failed_event_guarda_o_evento_original_e_o_motivo():
    event = events.simulate_camera_event(ITEM, random.Random(1), AGORA)

    falha = events.failed_event(event, "FileNotFoundError: x", "modelo-v1", AGORA)

    assert falha == {"event": event, "error": "FileNotFoundError: x", "model_version": "modelo-v1", "failed_at": AGORA.isoformat()}


def test_mesma_semente_gera_o_mesmo_evento():
    a = events.simulate_camera_event(ITEM, random.Random(7), AGORA)
    b = events.simulate_camera_event(ITEM, random.Random(7), AGORA)
    c = events.simulate_camera_event(ITEM, random.Random(8), AGORA)

    assert a == b
    assert a["event_id"] != c["event_id"]


def test_aliases_viram_a_classe_normalizada():
    event = events.simulate_camera_event(InventoryItem("batteries", "x/b.jpg"), random.Random(1), AGORA)
    assert event["true_class"] == "battery"


def test_mesma_imagem_tem_o_mesmo_image_id_em_eventos_diferentes():
    a = events.simulate_camera_event(ITEM, random.Random(1), AGORA)
    b = events.simulate_camera_event(ITEM, random.Random(2), AGORA)
    assert a["event_id"] != b["event_id"]
    assert a["image_id"] == b["image_id"]


def test_serializacao_ida_e_volta_preserva_acentos():
    event = events.simulate_camera_event(ITEM, random.Random(3), AGORA)
    event["observacao"] = "garrafa amassada, rótulo de papelão"

    payload = events.encode_event(event)

    assert isinstance(payload, bytes)
    assert events.decode_event(payload) == event
    assert events.event_key(event) == event["event_id"].encode()


def test_to_bronze_record_acrescenta_linhagem_sem_alterar_o_original():
    event = events.simulate_camera_event(ITEM, random.Random(5), AGORA)
    original = dict(event)

    record = events.to_bronze_record(event, topic="residuos-eventos", partition=2, offset=41, ingested_at=AGORA)

    assert event == original  # não altera o dicionário recebido
    assert record["kafka_topic"] == "residuos-eventos"
    assert record["kafka_partition"] == 2
    assert record["kafka_offset"] == 41
    assert record["ingestion_timestamp"] == AGORA.isoformat()
    assert record["event_timestamp"] == event["timestamp"]
    assert record["record_id"] == event["event_id"]
    assert record["image_id"] == event["image_id"]
    assert record["source_type"] == "streaming"


def test_inventario_filtrado_pelo_split(tmp_path, make_image):
    for nome in ["a.jpg", "b.jpg", "c.jpg"]:
        make_image(tmp_path / "plastic" / nome)

    inventory = events.build_inventory(tmp_path, allowed_paths={"plastic/b.jpg"}, split_label="test")

    assert [i.image_path for i in inventory] == ["plastic/b.jpg"]
    assert inventory[0].split == "test"


def test_filtro_que_nao_bate_com_o_dataset_e_ignorado(tmp_path, make_image, capsys):
    # Caso da amostra sintética: o manifesto é do dataset real.
    make_image(tmp_path / "plastic" / "a.jpg")

    inventory = events.build_inventory(tmp_path, allowed_paths={"garbage-dataset/plastic/real.jpg"})

    assert [i.image_path for i in inventory] == ["plastic/a.jpg"]
    assert "usando todas" in capsys.readouterr().out
