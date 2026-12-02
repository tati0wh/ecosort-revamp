"""Contrato de dados da camada Silver.

Um contrato diz, para quem produz e para quem consome os dados, quais
colunas existem, o que cada uma significa e o que pode ser nulo. Os testes
de Spark, as expectativas do Great Expectations e os testes do dbt seguem
esta mesma lista.

A separação mais importante é entre VERDADE e PREVISÃO:
- `true_class`: a classe real do resíduo (o gabarito, vindo da pasta do dataset);
- `predicted_class`: o que o classificador disse, com `confidence` e `model_version`.
Sem as duas colunas separadas, não dá para medir se o classificador acerta.
"""

from __future__ import annotations

import hashlib
import uuid

SOURCE_TYPES = ("batch", "streaming")
SPLITS = ("train", "val", "test")

# Versão que marcava a previsão sorteada do streaming até a etapa 6a. Desde a
# 6b o streaming é classificado pelo modelo; eventos antigos com esta versão
# ainda podem estar na Bronze, e a Silver descarta a previsão deles.
SIMULATED_MODEL_VERSION = "simulacao-v0"

# Colunas da Silver, na ordem em que são gravadas.
SILVER_COLUMNS: dict[str, str] = {
    "record_id": "Chave única da linha: image_id no batch, event_id no streaming.",
    "image_id": "Identificador estável da imagem (hash do caminho relativo no dataset).",
    "event_id": "Id do evento de câmera (só streaming).",
    "source_type": "Origem: batch ou streaming.",
    "true_class": "Classe real do resíduo (gabarito), normalizada.",
    "split": "train, val ou test (ml/split_manifest.csv). Métricas do modelo só valem no test.",
    "predicted_class": "Classe prevista pelo classificador, normalizada. Nula se não houve classificação.",
    "confidence": "Confiança da previsão, entre 0 e 1. Nula se não houve classificação.",
    "class_probabilities": "JSON com a probabilidade de cada classe (soma 1). Nulo se não houve classificação.",
    "model_version": "Versão do classificador que fez a previsão. Nula se não houve classificação.",
    "is_correct": "predicted_class == true_class. Nulo se não houve classificação.",
    "camera_id": "Câmera que fotografou (só streaming).",
    "route_id": "Rota de coleta (simulada).",
    "turno_simulado": "Turno de operação (simulado).",
    "image_path": "Caminho da imagem relativo à raiz do dataset.",
    "bronze_image_path": "Cópia da imagem na Bronze (só batch).",
    "file_size_kb": "Tamanho do arquivo de imagem (só batch).",
    "event_timestamp": "Quando o resíduo foi observado (no batch, igual à ingestão).",
    "ingestion_timestamp": "Quando o registro entrou na Bronze.",
    "batch_id": "Execução da ingestão batch que gerou o registro.",
    "processed_at": "Quando o Spark processou o registro.",
}


def image_id_from_path(relative_path: str) -> str:
    """Id estável de uma imagem a partir do caminho relativo (com "/").

    A mesma imagem gera sempre o mesmo id, em qualquer execução e em
    qualquer origem (batch ou streaming). É isso que permite deduplicar
    e cruzar registros da mesma imagem.
    """
    digest = hashlib.sha1(relative_path.encode("utf-8")).hexdigest()
    return str(uuid.UUID(digest[:32]))
