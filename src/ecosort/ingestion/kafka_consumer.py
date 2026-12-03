"""Consumidor: lê os eventos já classificados do Redpanda e grava lotes na Bronze.

Desde a etapa 6b ele lê o tópico classificado (`KAFKA_CLASSIFIED_TOPIC`),
onde o serviço `ecosort.streaming.classifier_service` publica cada foto das
câmeras com a previsão do modelo.

Garantia "pelo menos uma vez" (at-least-once): o offset só é confirmado
(commit) depois que o lote foi gravado. Se o processo cair entre a gravação
e o commit, as mensagens são lidas de novo na próxima execução; a Silver
remove as duplicatas pelo `event_id`. O contrário (commit antes de gravar)
poderia perder eventos.

Os parâmetros `consumer`, `sink` e `clock` existem para os testes passarem
versões falsas (injeção de dependência).
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from datetime import UTC, datetime

from ecosort.config import Settings, get_settings
from ecosort.streaming.events import decode_event, to_bronze_record

Sink = Callable[[list[dict], Settings], str]


def bronze_frame(rows: list[dict]):
    """DataFrame dos eventos com tipos explícitos para o Parquet.

    Uma coluna de texto toda vazia (como `split` com a amostra sintética) seria
    gravada sem tipo e lida pelo Spark como `int`, o que quebraria a junção com
    cargas em que ela é texto. Por isso as colunas de texto viram `string`.
    """
    import pandas as pd

    df = pd.DataFrame(rows)
    text_columns = [c for c in df.columns if df[c].dtype == object]
    return df.astype({c: "string" for c in text_columns})


def write_bronze_batch(rows: list[dict], settings: Settings) -> str:
    """Grava um lote em Parquet na Bronze local e envia ao object storage."""
    # Imports aqui dentro: pandas e boto3 só são necessários quando há gravação
    # de verdade, e os testes de unidade não precisam instalá-los.
    from ecosort.storage import ensure_buckets, upload_file

    # Microssegundos no nome: dois lotes no mesmo segundo não se sobrescrevem.
    run_id = datetime.now(UTC).strftime("stream_%Y%m%dT%H%M%S%fZ")
    out_dir = settings.bronze_dir / "stream_events" / f"run_id={run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "events.parquet"
    bronze_frame(rows).to_parquet(out_path, index=False)
    ensure_buckets(settings)
    upload_file(settings.storage_bucket_bronze, f"stream_events/run_id={run_id}/events.parquet", out_path, settings)
    return str(out_path)


def consume_events(
    count: int | None = None,
    continuous: bool = False,
    timeout_seconds: int | None = None,
    settings: Settings | None = None,
    *,
    consumer=None,
    sink: Sink = write_bronze_batch,
    clock: Callable[[], float] = time.monotonic,
    batch_size: int = 100,
    flush_seconds: float = 10.0,
    poll_seconds: float = 1.0,
    idle_seconds: float | None = None,
    startup_seconds: float = 10.0,
) -> dict:
    settings = settings or get_settings()
    timeout_seconds = timeout_seconds or settings.stream_seconds

    own_consumer = consumer is None
    if own_consumer:
        from ecosort.streaming import transport

        transport.ensure_topic(settings.kafka_bootstrap_servers, settings.kafka_classified_topic)
        consumer = transport.make_consumer(settings.kafka_bootstrap_servers, settings.kafka_consumer_group)
        consumer.subscribe([settings.kafka_classified_topic])

    deadline = clock() + timeout_seconds
    last_flush = clock()
    # A ociosidade só começa a contar depois da partida: entrar no grupo e
    # receber as partições (rebalance) leva alguns segundos num broker de verdade.
    last_message = last_flush + startup_seconds
    pending: list[dict] = []
    total = 0
    outputs: list[str] = []

    def flush() -> None:
        nonlocal pending, total, last_flush
        outputs.append(sink(pending, settings))
        consumer.commit(asynchronous=False)  # só depois de gravar
        total += len(pending)
        pending = []
        last_flush = clock()

    try:
        while True:
            if not continuous and count and total + len(pending) >= count:
                break
            if not continuous and clock() >= deadline:
                break
            if not continuous and idle_seconds is not None and clock() - last_message >= idle_seconds:
                break

            msg = consumer.poll(poll_seconds)
            if msg is not None:
                if msg.error():
                    print(f"[consumer] erro do broker ignorado: {msg.error()}")
                else:
                    last_message = clock()
                    event = decode_event(msg.value())
                    pending.append(
                        to_bronze_record(
                            event,
                            topic=msg.topic(),
                            partition=msg.partition(),
                            offset=msg.offset(),
                            ingested_at=datetime.now(UTC),
                        )
                    )

            if continuous and pending and (len(pending) >= batch_size or clock() - last_flush >= flush_seconds):
                flush()

        if pending:
            flush()
    finally:
        if own_consumer:
            consumer.close()

    print(f"[consumer] {total} eventos consumidos.")
    return {"events": total, "output": outputs[-1] if outputs else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    count = args.count if args.count is not None else settings.stream_events_on_pipeline
    print(consume_events(count=count, continuous=args.continuous, settings=settings))


if __name__ == "__main__":
    main()
