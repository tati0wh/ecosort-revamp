"""Streaming de eventos das câmeras de esteira.

- `events`: lógica pura (montar, serializar e enriquecer eventos). Não conhece Kafka.
- `transport`: adaptador para o broker (Redpanda/Kafka) via confluent-kafka.
"""
