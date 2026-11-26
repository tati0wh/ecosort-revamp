"""Produtor: simula as câmeras de esteira publicando eventos no Redpanda.

A regra de montagem dos eventos está em `ecosort.streaming.events` e o
acesso ao broker em `ecosort.streaming.transport`. Aqui só ligamos as
duas coisas. Os parâmetros `producer`, `rng`, `inventory` e `sleep`
existem para os testes passarem versões falsas (injeção de dependência).
"""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Callable
from datetime import UTC, datetime

from ecosort.config import Settings, get_settings
from ecosort.dataset import download_kaggle_dataset
from ecosort.streaming.events import InventoryItem, build_inventory, encode_event, event_key, simulate_camera_event


def produce_events(
    count: int | None = None,
    continuous: bool = False,
    settings: Settings | None = None,
    *,
    producer=None,
    rng: random.Random | None = None,
    inventory: list[InventoryItem] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    flush_timeout: float = 10.0,
) -> int:
    settings = settings or get_settings()
    inventory = inventory or build_inventory(download_kaggle_dataset(settings))
    rng = rng or random.Random()

    if producer is None:
        from ecosort.streaming import transport

        transport.ensure_topic(settings.kafka_bootstrap_servers, settings.kafka_topic)
        producer = transport.make_producer(settings.kafka_bootstrap_servers)

    # O envio é assíncrono: o broker confirma cada mensagem depois, nesta função.
    delivery_errors: list = []

    def on_delivery(err, msg) -> None:
        if err is not None:
            delivery_errors.append(err)

    sent = 0
    try:
        while continuous or sent < (count or 0):
            event = simulate_camera_event(rng.choice(inventory), rng, datetime.now(UTC))
            producer.produce(settings.kafka_topic, key=event_key(event), value=encode_event(event), on_delivery=on_delivery)
            producer.poll(0)  # processa confirmações pendentes sem bloquear
            sent += 1
            if sent % 10 == 0:
                print(f"[producer] {sent} eventos publicados em {settings.kafka_topic}")
            sleep(0.25 if continuous else 0.05)
    finally:
        # flush espera o broker confirmar tudo; devolve quantas ficaram sem confirmação.
        pending = producer.flush(flush_timeout)

    if pending:
        raise RuntimeError(f"{pending} eventos não foram confirmados pelo broker em {flush_timeout}s.")
    if delivery_errors:
        raise RuntimeError(f"{len(delivery_errors)} eventos falharam na entrega: {delivery_errors[0]}")
    return sent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    count = args.count if args.count is not None else settings.stream_events_on_pipeline
    sent = produce_events(count=count, continuous=args.continuous, settings=settings)
    print(f"[producer] finalizado com {sent} eventos.")


if __name__ == "__main__":
    main()
