"""Adaptador do broker de mensagens (Redpanda, compatível com o protocolo Kafka).

É a única parte do projeto que importa `confluent_kafka`. O produtor e o
consumidor recebem os objetos criados aqui, e os testes de unidade passam
objetos falsos com os mesmos métodos no lugar deles.
"""

from __future__ import annotations

from confluent_kafka import Consumer, KafkaError, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic


def make_producer(bootstrap_servers: str) -> Producer:
    return Producer(
        {
            "bootstrap.servers": bootstrap_servers,
            # Idempotência: se o produtor reenviar uma mensagem depois de uma
            # falha de rede, o broker descarta a cópia em vez de gravar duas.
            "enable.idempotence": True,
            "acks": "all",
            # Junta mensagens por até 20 ms antes de enviar (menos requisições).
            "linger.ms": 20,
        }
    )


def make_consumer(bootstrap_servers: str, group_id: str) -> Consumer:
    return Consumer(
        {
            "bootstrap.servers": bootstrap_servers,
            # Grupo fixo: o broker guarda até onde este grupo já leu (offset).
            # Na próxima execução, a leitura continua dali, sem reler o tópico inteiro.
            "group.id": group_id,
            # Se o grupo nunca leu nada, começa do início do tópico.
            "auto.offset.reset": "earliest",
            # O commit do offset é manual: só depois de gravar na Bronze.
            "enable.auto.commit": False,
        }
    )


def ensure_topic(bootstrap_servers: str, topic: str, partitions: int = 3, timeout: float = 15.0) -> bool:
    """Cria o tópico se ele não existir. Devolve True se criou agora.

    Criar explicitamente (em vez de depender da criação automática) deixa
    o número de partições documentado no código.
    """
    admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    futures = admin.create_topics([NewTopic(topic, num_partitions=partitions, replication_factor=1)])
    try:
        futures[topic].result(timeout=timeout)
        return True
    except KafkaException as exc:
        if exc.args and exc.args[0].code() == KafkaError.TOPIC_ALREADY_EXISTS:
            return False
        raise
