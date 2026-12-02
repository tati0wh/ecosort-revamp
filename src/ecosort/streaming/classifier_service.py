"""Classificador em tempo real: lê as fotos das câmeras e publica a previsão.

Fluxo (etapa 6b):

    câmeras ──► residuos-eventos ──► [este serviço] ──► residuos-classificados ──► gravador da Bronze
                                            │
                                            └──► residuos-eventos-dlq (eventos que não deu para classificar)

Garantias:
- "Pelo menos uma vez": o offset de leitura só é confirmado (commit) depois
  que o broker confirmou a publicação de todo o lote, inclusive na fila de
  erros. Se algo falhar no meio, nada é confirmado e o lote é relido e
  classificado de novo; o resultado repetido tem o mesmo `event_id`, e a
  Silver fica com uma linha só.
- Um evento ruim não trava o serviço: foto inexistente, ilegível ou fora da
  pasta do dataset vai para a fila de erros (dead-letter queue) com o motivo,
  e o serviço segue com os outros.
- Mesmo modelo e mesmo pré-processamento do batch (`ecosort.ml.classifier`).

Os parâmetros `consumer`, `producer`, `classifier` e `clock` existem para os
testes passarem versões falsas (injeção de dependência).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from ecosort.config import Settings, get_settings
from ecosort.streaming.events import apply_prediction, decode_event, encode_event, event_key, failed_event


def _load_image(event: dict, classifier, dataset_root: Path) -> np.ndarray:
    """Abre a foto do evento e devolve o array pronto para o modelo."""
    relative = event.get("image_path")
    if not relative:
        raise ValueError("evento sem image_path")
    root = dataset_root.resolve()
    path = (root / relative).resolve()
    # O caminho vem de uma mensagem: não deixamos ler arquivos fora do dataset.
    if not path.is_relative_to(root):
        raise ValueError(f"caminho fora da pasta do dataset: {relative}")
    if not path.is_file():
        raise FileNotFoundError(f"imagem não encontrada: {relative}")
    with Image.open(path) as img:
        return classifier.preprocess(img)


def classify_events(events: list[dict], classifier, dataset_root: Path, now: datetime) -> tuple[list[dict], list[dict]]:
    """Classifica um lote de eventos. Devolve (classificados, falhas).

    As fotos que abrem são classificadas juntas, numa chamada só ao modelo
    (mais rápido do que uma por vez). As que não abrem viram falhas.
    """
    arrays, ok_events, failures = [], [], []
    for event in events:
        try:
            arrays.append(_load_image(event, classifier, dataset_root))
            ok_events.append(event)
        except Exception as exc:  # qualquer problema com a foto vai para a fila de erros
            failures.append(failed_event(event, f"{type(exc).__name__}: {exc}", classifier.model_version, now))
    classified = []
    if arrays:
        predictions = classifier.predict_arrays(np.stack(arrays))
        classified = [
            apply_prediction(event, pred, classifier.model_version, now)
            for event, pred in zip(ok_events, predictions, strict=True)
        ]
    return classified, failures


def classify_stream(
    count: int | None = None,
    continuous: bool = False,
    timeout_seconds: int | None = None,
    settings: Settings | None = None,
    *,
    consumer=None,
    producer=None,
    classifier=None,
    clock: Callable[[], float] = time.monotonic,
    batch_size: int = 32,
    flush_seconds: float = 2.0,
    poll_seconds: float = 1.0,
    idle_seconds: float | None = None,
    startup_seconds: float = 10.0,
    flush_timeout: float = 10.0,
) -> dict:
    """Lê eventos, classifica e publica, em lotes pequenos.

    Modo contínuo: roda até ser interrompido (serviço do docker-compose).
    Modo não contínuo (pipeline e testes): para ao atingir `count` eventos,
    ao passar `timeout_seconds`, ou quando o tópico fica `idle_seconds` sem
    mensagens novas (contados depois dos `startup_seconds` iniciais).
    """
    settings = settings or get_settings()
    timeout_seconds = timeout_seconds or settings.stream_seconds

    if classifier is None:
        from ecosort.ml.classifier import Classifier

        classifier = Classifier.from_settings(settings)

    own_consumer = consumer is None
    if own_consumer or producer is None:
        from ecosort.streaming import transport

        for topic in (settings.kafka_topic, settings.kafka_classified_topic, settings.kafka_dlq_topic):
            transport.ensure_topic(settings.kafka_bootstrap_servers, topic)
        if own_consumer:
            consumer = transport.make_consumer(settings.kafka_bootstrap_servers, settings.kafka_classifier_group)
            consumer.subscribe([settings.kafka_topic])
        if producer is None:
            producer = transport.make_producer(settings.kafka_bootstrap_servers)

    dataset_root = settings.kaggle_dataset_dir
    pending: list[dict] = []
    totals = {"classified": 0, "failed": 0}
    start = last_flush = clock()
    # A ociosidade só começa a contar depois da partida: entrar no grupo e
    # receber as partições (rebalance) leva alguns segundos num broker de verdade.
    last_message = start + startup_seconds

    def flush() -> None:
        nonlocal pending, last_flush
        events = [e for e in pending if "_undecodable" not in e]
        classified, failures = classify_events(events, classifier, dataset_root, datetime.now(UTC))
        for bad in (e for e in pending if "_undecodable" in e):
            failures.append(failed_event(bad, bad["_undecodable"], classifier.model_version, datetime.now(UTC)))

        delivery_errors: list = []

        def on_delivery(err, msg) -> None:
            if err is not None:
                delivery_errors.append(err)

        for event in classified:
            producer.produce(
                settings.kafka_classified_topic, key=event_key(event), value=encode_event(event), on_delivery=on_delivery
            )
        for failure in failures:
            key = failure["event"].get("event_id", "") if isinstance(failure["event"], dict) else ""
            producer.produce(
                settings.kafka_dlq_topic, key=key.encode("utf-8"), value=encode_event(failure), on_delivery=on_delivery
            )
        not_confirmed = producer.flush(flush_timeout)
        if not_confirmed or delivery_errors:
            # Sem commit: o lote será lido e classificado de novo.
            raise RuntimeError(
                f"[classificador] publicação não confirmada ({not_confirmed} pendentes, "
                f"{len(delivery_errors)} erros); offsets não confirmados."
            )
        consumer.commit(asynchronous=False)  # só depois de o broker confirmar as publicações
        totals["classified"] += len(classified)
        totals["failed"] += len(failures)
        if failures:
            print(f"[classificador] {len(failures)} eventos na fila de erros ({settings.kafka_dlq_topic}).")
        pending = []
        last_flush = clock()

    try:
        while True:
            now = clock()
            if not continuous:
                if count and totals["classified"] + totals["failed"] + len(pending) >= count:
                    break
                if now - start >= timeout_seconds:
                    break
                if idle_seconds is not None and now - last_message >= idle_seconds:
                    break

            msg = consumer.poll(poll_seconds)
            if msg is not None:
                if msg.error():
                    print(f"[classificador] erro do broker ignorado: {msg.error()}")
                else:
                    last_message = clock()
                    try:
                        pending.append(decode_event(msg.value()))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raw = msg.value()[:200].decode("utf-8", errors="replace") if msg.value() else ""
                        pending.append({"_undecodable": f"mensagem ilegível: {exc}", "raw": raw})

            if pending and (len(pending) >= batch_size or clock() - last_flush >= flush_seconds):
                flush()

        if pending:
            flush()
    finally:
        if own_consumer:
            consumer.close()

    print(
        f"[classificador] {totals['classified']} eventos classificados com {classifier.model_version}; "
        f"{totals['failed']} na fila de erros."
    )
    return {**totals, "model_version": classifier.model_version}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    print(classify_stream(count=args.count, continuous=args.continuous, settings=settings))


if __name__ == "__main__":
    main()
