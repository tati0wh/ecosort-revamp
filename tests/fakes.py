"""Versões falsas do produtor e do consumidor do broker.

Imitam só os métodos de `confluent_kafka.Producer`/`Consumer` que o projeto usa.
Permitem testar o produtor e o consumidor sem Redpanda rodando.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class FakeProducer:
    def __init__(self, delivery_error=None, pending_on_flush: int = 0):
        self.messages: list[dict] = []
        self.delivery_error = delivery_error
        self.pending_on_flush = pending_on_flush
        self._callbacks = []

    def produce(self, topic, key=None, value=None, on_delivery=None):
        self.messages.append({"topic": topic, "key": key, "value": value})
        self._callbacks.append(on_delivery)

    def poll(self, timeout):
        # O broker de verdade confirma as mensagens depois; aqui confirmamos no poll.
        for callback in self._callbacks:
            callback(self.delivery_error, None)
        self._callbacks.clear()
        return 0

    def flush(self, timeout=None):
        self.poll(0)
        return self.pending_on_flush


@dataclass
class FakeMessage:
    payload: bytes | None
    offset_: int
    partition_: int = 0
    topic_: str = "residuos-eventos"
    error_: object = None

    def value(self):
        return self.payload

    def topic(self):
        return self.topic_

    def partition(self):
        return self.partition_

    def offset(self):
        return self.offset_

    def error(self):
        return self.error_


@dataclass
class FakeConsumer:
    """Entrega as mensagens da lista, uma por poll; depois devolve None (fila vazia)."""

    messages: list = field(default_factory=list)
    commits: int = 0
    polls: int = 0
    closed: bool = False

    def poll(self, timeout=None):
        self.polls += 1
        return self.messages.pop(0) if self.messages else None

    def commit(self, asynchronous=True):
        self.commits += 1

    def close(self):
        self.closed = True


class FakeClock:
    """Relógio controlado: cada leitura avança `step` segundos."""

    def __init__(self, step: float = 1.0):
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now
