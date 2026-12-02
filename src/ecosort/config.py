from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "sim"}


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


# Cada campo lê o ambiente quando Settings() é criado, e não quando o módulo é
# importado. Antes, `campo: tipo = os.getenv(...)` congelava o valor no import.
def _env_str(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name, default))


def _env_path(name: str, default: str):
    return field(default_factory=lambda: Path(os.getenv(name, default)))


def _env_bool(name: str, default: bool):
    return field(default_factory=lambda: _bool(name, default))


def _env_int(name: str, default: int):
    return field(default_factory=lambda: _int(name, default))


# Manifesto versionado no Git (gerado por `python -m ecosort.ml.prepare_dataset`).
# src/ecosort/config.py -> raiz do projeto (no Docker: /app).
DEFAULT_SPLIT_MANIFEST = Path(__file__).resolve().parents[2] / "ml" / "split_manifest.csv"
# Ponteiro para o modelo em uso (URL do GitHub Release, SHA-256 e versão).
DEFAULT_MODEL_RELEASE = Path(__file__).resolve().parents[2] / "ml" / "modelo" / "release.json"


@dataclass(frozen=True)
class Settings:
    data_dir: Path = _env_path("ECOSORT_DATA_DIR", "/data")
    lakehouse_dir: Path = _env_path("ECOSORT_LAKEHOUSE_DIR", "/data/lakehouse")
    duckdb_path: Path = _env_path("ECOSORT_DUCKDB_PATH", "/data/duckdb/ecosort.duckdb")

    kaggle_dataset: str = _env_str("KAGGLE_DATASET", "sumn2u/garbage-classification-v2")
    kaggle_dataset_dir: Path = _env_path("KAGGLE_DATASET_DIR", "/data/raw/garbage-classification-v2")
    allow_sample_data: bool = _env_bool("ECOSORT_ALLOW_SAMPLE_DATA", True)
    max_images_per_class: int = _env_int("ECOSORT_MAX_IMAGES_PER_CLASS", 0)
    upload_images_to_minio: bool = _env_bool("ECOSORT_UPLOAD_IMAGES_TO_MINIO", True)
    split_manifest_path: Path = _env_path("ECOSORT_SPLIT_MANIFEST", str(DEFAULT_SPLIT_MANIFEST))
    model_release_path: Path = _env_path("ECOSORT_MODEL_RELEASE", str(DEFAULT_MODEL_RELEASE))
    model_cache_dir: Path = _env_path("ECOSORT_MODEL_CACHE_DIR", "/data/models")
    inference_batch_size: int = _env_int("ECOSORT_INFERENCE_BATCH_SIZE", 32)

    minio_endpoint: str = _env_str("MINIO_ENDPOINT", "seaweedfs:8333")
    minio_external_endpoint: str = _env_str("MINIO_EXTERNAL_ENDPOINT", "http://localhost:8333")
    minio_access_key: str = _env_str("MINIO_ACCESS_KEY", "ecosort")
    minio_secret_key: str = _env_str("MINIO_SECRET_KEY", "ecosort123")
    minio_bucket_bronze: str = _env_str("MINIO_BUCKET_BRONZE", "bronze")
    minio_bucket_silver: str = _env_str("MINIO_BUCKET_SILVER", "silver")
    minio_bucket_gold: str = _env_str("MINIO_BUCKET_GOLD", "gold")

    kafka_bootstrap_servers: str = _env_str("KAFKA_BOOTSTRAP_SERVERS", "redpanda:9092")
    kafka_topic: str = _env_str("KAFKA_TOPIC", "residuos-eventos")
    kafka_consumer_group: str = _env_str("KAFKA_CONSUMER_GROUP", "ecosort-bronze-writer")
    # Etapa 6b: as câmeras publicam em kafka_topic; o classificador lê de lá e
    # publica em kafka_classified_topic (lido pelo gravador da Bronze). Eventos
    # que não dá para classificar vão para kafka_dlq_topic.
    kafka_classified_topic: str = _env_str("KAFKA_CLASSIFIED_TOPIC", "residuos-classificados")
    kafka_dlq_topic: str = _env_str("KAFKA_DLQ_TOPIC", "residuos-eventos-dlq")
    kafka_classifier_group: str = _env_str("KAFKA_CLASSIFIER_GROUP", "ecosort-classifier")
    # No pipeline (modo não contínuo), cada etapa do streaming para quando o
    # tópico fica este tempo sem mensagens novas.
    stream_idle_seconds: int = _env_int("ECOSORT_STREAM_IDLE_SECONDS", 5)
    stream_events_on_pipeline: int = _env_int("ECOSORT_STREAM_EVENTS_ON_PIPELINE", 25)
    stream_seconds: int = _env_int("ECOSORT_STREAM_SECONDS", 20)

    spark_master: str = _env_str("SPARK_MASTER", "local[*]")
    spark_driver_memory: str = _env_str("SPARK_DRIVER_MEMORY", "2g")

    @property
    def bronze_dir(self) -> Path:
        return self.lakehouse_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.lakehouse_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.lakehouse_dir / "gold"

    @property
    def ge_docs_dir(self) -> Path:
        return self.lakehouse_dir / "great_expectations" / "data_docs"


def get_settings() -> Settings:
    settings = Settings()
    for path in [
        settings.data_dir,
        settings.kaggle_dataset_dir,
        settings.bronze_dir,
        settings.silver_dir,
        settings.gold_dir,
        settings.ge_docs_dir,
        settings.duckdb_path.parent,
    ]:
        path.mkdir(parents=True, exist_ok=True)
    return settings
