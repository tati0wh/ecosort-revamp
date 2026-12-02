"""Lógica dos eventos de câmera, separada do transporte.

Nada aqui importa Kafka: as funções recebem e devolvem dicionários e bytes.
Isso permite testar a geração e o enriquecimento dos eventos sem broker,
e trocar o transporte (Kafka, Redpanda, arquivo, fila em memória) sem
mexer nas regras.
"""

from __future__ import annotations

import json
import random
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ecosort.class_map import normalize_class
from ecosort.contract import SIMULATED_MODEL_VERSION, image_id_from_path
from ecosort.dataset import IMAGE_SUFFIXES, find_class_directories

CAMERAS = ("CAM-01", "CAM-02", "CAM-03")
TURNOS = ("MANHA", "TARDE", "NOITE")
N_ROTAS = 5


@dataclass(frozen=True)
class InventoryItem:
    """Uma imagem do dataset que uma câmera pode "ver"."""

    class_name: str  # classe verdadeira (pasta do dataset), já normalizada
    image_path: str  # caminho relativo à raiz do dataset, sempre com "/"
    split: str | None = None  # split do manifesto, quando o inventário foi filtrado por ele


def build_inventory(
    dataset_root: Path, allowed_paths: set[str] | None = None, split_label: str | None = None
) -> list[InventoryItem]:
    """Lista as imagens disponíveis para a simulação das câmeras.

    `allowed_paths` restringe o inventário (por exemplo, às imagens do split
    de teste). Se nenhum caminho permitido existir no dataset, como acontece
    com a amostra sintética, o filtro é ignorado com um aviso.
    """
    inventory: list[InventoryItem] = []
    for class_name, class_dir in sorted(find_class_directories(dataset_root).items()):
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                inventory.append(InventoryItem(class_name, image_path.relative_to(dataset_root).as_posix()))
    if allowed_paths is not None:
        filtered = [InventoryItem(i.class_name, i.image_path, split_label) for i in inventory if i.image_path in allowed_paths]
        if filtered:
            inventory = filtered
        else:
            print("[inventario] Nenhuma imagem do manifesto existe neste dataset (amostra sintética?); usando todas.")
    if not inventory:
        raise RuntimeError("Inventário de imagens vazio; execute a ingestão batch ou configure o dataset.")
    return inventory


def simulate_camera_event(item: InventoryItem, rng: random.Random, now: datetime) -> dict:
    """Monta o evento que uma câmera publicaria ao fotografar um resíduo.

    O evento segue o contrato da Silver (`ecosort.contract`): a verdade
    (`true_class`, o gabarito do dataset) fica separada da previsão
    (`predicted_class`, `confidence`, `model_version`).

    ATENÇÃO: a previsão ainda é simulada, como no projeto original: é a
    própria classe verdadeira, com confiança sorteada. Por isso o
    `model_version` é "simulacao-v0". O modelo real substitui isso na etapa 6.
    O `rng` e o `now` vêm de fora para o teste conseguir reproduzir o evento.
    """
    true_class = normalize_class(item.class_name)
    return {
        "event_id": str(uuid.UUID(int=rng.getrandbits(128), version=4)),
        "camera_id": rng.choice(CAMERAS),
        "timestamp": now.isoformat(),
        "image_path": item.image_path,
        "image_id": image_id_from_path(item.image_path),
        "true_class": true_class,
        "split": item.split,
        "predicted_class": true_class,
        "confidence": round(rng.uniform(0.72, 0.99), 4),
        "model_version": SIMULATED_MODEL_VERSION,
        "route_id": f"ROTA-{rng.randint(1, N_ROTAS):02d}",
        "turno_simulado": rng.choice(TURNOS),
        "source_type": "streaming",
    }


def event_key(event: dict) -> bytes:
    """Chave da mensagem: o id do evento (define a partição no broker)."""
    return event["event_id"].encode("utf-8")


def encode_event(event: dict) -> bytes:
    return json.dumps(event, ensure_ascii=False).encode("utf-8")


def decode_event(payload: bytes) -> dict:
    return json.loads(payload.decode("utf-8"))


def to_bronze_record(event: dict, *, topic: str, partition: int, offset: int, ingested_at: datetime) -> dict:
    """Enriquece o evento consumido com metadados de origem para a camada Bronze.

    Tópico, partição e offset identificam a mensagem de forma única no broker:
    é a linhagem que permite rastrear qualquer linha da Bronze até a origem.
    """
    record = dict(event)
    record["kafka_topic"] = topic
    record["kafka_partition"] = partition
    record["kafka_offset"] = offset
    record["ingestion_timestamp"] = ingested_at.isoformat()
    record["event_timestamp"] = event.get("timestamp")
    record["source_type"] = event.get("source_type") or "streaming"
    record["record_id"] = event["event_id"]  # cada evento é uma observação única
    return record
