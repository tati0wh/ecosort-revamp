"""Classificador em tempo real (src/ecosort/streaming/classifier_service.py).

Usa o modelo minúsculo de teste (que "classifica" pela cor dominante:
vermelho -> battery, verde -> biological, azul -> cardboard) e um broker falso.
O ponto central é a ordem: publicar, esperar o broker confirmar, e só então
confirmar a leitura (commit). E um evento ruim não pode travar os outros.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime

import pytest
from PIL import Image

from ecosort.ml import classifier as C
from ecosort.streaming.classifier_service import classify_events, classify_stream
from ecosort.streaming.events import InventoryItem, encode_event, simulate_camera_event
from fakes import FakeClock, FakeConsumer, FakeMessage, FakeProducer

pytest.importorskip("onnxruntime")

AGORA = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
CORES = {"battery": (220, 10, 10), "biological": (10, 220, 10), "cardboard": (10, 10, 220)}


@pytest.fixture
def clf(tiny_release, tmp_path):
    release = C.read_release(tiny_release)
    return C.Classifier(C.ensure_model(release, tmp_path / "cache"), release.labels_path, release.model_version)


def _foto(settings, classe, nome):
    """Cria a foto no dataset e devolve o evento de câmera que aponta para ela."""
    relativo = f"standardized_384/{classe}/{nome}.jpg"
    path = settings.kaggle_dataset_dir / relativo
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), CORES[classe]).save(path)
    return simulate_camera_event(InventoryItem(classe, relativo, "test"), random.Random(nome), AGORA)


def _mensagens(eventos):
    return [FakeMessage(encode_event(e), offset_=i) for i, e in enumerate(eventos)]


def _publicadas(producer, topic):
    return [json.loads(m["value"]) for m in producer.messages if m["topic"] == topic]


def _classificar(settings, consumer, producer, clf, **kwargs):
    kwargs.setdefault("clock", FakeClock(step=0.01))
    kwargs.setdefault("timeout_seconds", 30)
    return classify_stream(
        settings=settings, consumer=consumer, producer=producer, classifier=clf, poll_seconds=0, **kwargs
    )


def test_classify_events_classifica_as_fotos_e_separa_as_que_falham(settings, clf):
    bateria = _foto(settings, "battery", "b1")
    papelao = _foto(settings, "cardboard", "c1")
    sumida = dict(bateria, event_id="sumida", image_path="standardized_384/battery/nao-existe.jpg")
    invasora = dict(bateria, event_id="invasora", image_path="../../../etc/passwd")

    ok, falhas = classify_events([bateria, sumida, papelao, invasora], clf, settings.kaggle_dataset_dir, AGORA)

    assert [(e["event_id"], e["predicted_class"]) for e in ok] == [
        (bateria["event_id"], "battery"),
        (papelao["event_id"], "cardboard"),
    ]
    assert all(e["model_version"] == "minusculo-v1" and e["confidence"] > 0.5 for e in ok)
    motivos = {f["event"]["event_id"]: f["error"] for f in falhas}
    assert motivos["sumida"].startswith("FileNotFoundError")
    assert "fora da pasta do dataset" in motivos["invasora"]


def test_publica_classificados_e_erros_e_so_entao_confirma(settings, clf):
    eventos = [_foto(settings, "battery", "b1"), _foto(settings, "biological", "g1")]
    eventos.append(dict(eventos[0], event_id="sumida", image_path="standardized_384/battery/x.jpg"))
    consumer, producer = FakeConsumer(_mensagens(eventos)), FakeProducer()

    resultado = _classificar(settings, consumer, producer, clf, count=3)

    assert resultado == {"classified": 2, "failed": 1, "model_version": "minusculo-v1"}
    classificados = _publicadas(producer, settings.kafka_classified_topic)
    assert [e["predicted_class"] for e in classificados] == ["battery", "biological"]
    assert [e["true_class"] for e in classificados] == ["battery", "biological"]  # o gabarito segue junto
    erros = _publicadas(producer, settings.kafka_dlq_topic)
    assert [e["event"]["event_id"] for e in erros] == ["sumida"]
    assert consumer.commits == 1


def test_classifica_em_lotes_pequenos(settings, clf):
    eventos = [_foto(settings, "battery", f"b{i}") for i in range(5)]
    consumer, producer = FakeConsumer(_mensagens(eventos)), FakeProducer()

    resultado = _classificar(settings, consumer, producer, clf, count=5, batch_size=2)

    assert resultado["classified"] == 5
    assert consumer.commits == 3  # lotes de 2, 2 e 1: um commit por lote


@pytest.mark.parametrize(
    "producer",
    [FakeProducer(delivery_error="broker recusou"), FakeProducer(pending_on_flush=1)],
    ids=["erro-na-entrega", "sem-confirmacao"],
)
def test_publicacao_nao_confirmada_nao_confirma_a_leitura(settings, clf, producer):
    consumer = FakeConsumer(_mensagens([_foto(settings, "battery", "b1")]))

    with pytest.raises(RuntimeError, match="não confirmad"):
        _classificar(settings, consumer, producer, clf, count=1)

    assert consumer.commits == 0  # o evento será lido e classificado de novo


def test_mensagem_ilegivel_vai_para_a_fila_de_erros(settings, clf):
    consumer = FakeConsumer([FakeMessage(b"\xff isto nao e json", offset_=0)])
    producer = FakeProducer()

    resultado = _classificar(settings, consumer, producer, clf, count=1)

    assert resultado["failed"] == 1
    [erro] = _publicadas(producer, settings.kafka_dlq_topic)
    assert erro["error"].startswith("mensagem ilegível")
    assert consumer.commits == 1  # registrada na fila de erros, não trava o tópico


def test_para_quando_o_topico_fica_ocioso(settings, clf):
    consumer, producer = FakeConsumer([]), FakeProducer()

    resultado = _classificar(
        settings, consumer, producer, clf, idle_seconds=1, startup_seconds=0, clock=FakeClock(step=0.1)
    )

    assert resultado["classified"] == 0
    assert consumer.polls < 20  # parou pela ociosidade, bem antes do timeout de 30 s
    assert consumer.commits == 0
    assert producer.messages == []


class ConsumidorLento(FakeConsumer):
    """Imita o rebalance: as primeiras leituras voltam vazias, depois chegam as mensagens."""

    def __init__(self, messages, vazias):
        super().__init__(messages)
        self.vazias = vazias

    def poll(self, timeout=None):
        self.polls += 1
        if self.vazias:
            self.vazias -= 1
            return None
        return self.messages.pop(0) if self.messages else None


def test_espera_a_partida_antes_de_contar_ociosidade(settings, clf):
    # 30 leituras vazias (~3 s no relógio falso) antes da primeira mensagem:
    # com ociosidade de 1 s e sem tempo de partida, o serviço desistiria cedo.
    consumer = ConsumidorLento(_mensagens([_foto(settings, "battery", "b1")]), vazias=30)

    resultado = _classificar(
        settings, consumer, FakeProducer(), clf, idle_seconds=1, startup_seconds=5, clock=FakeClock(step=0.1)
    )

    assert resultado["classified"] == 1
