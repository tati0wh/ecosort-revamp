"""Ingestão batch: registra cada imagem do dataset na camada Bronze.

Idempotência (rodar duas vezes não duplica nada que importe):
- Metadados: cada execução grava seu próprio Parquet (`batch_id=...`). A Bronze
  é um histórico só de acréscimo; a Silver mantém uma linha por `record_id`.
- Imagens: são guardadas uma única vez, num caminho que depende só do
  conteúdo (`images/<classe>/<image_id><extensão>`), e não da execução. Se o
  arquivo já existe, não é copiado nem reenviado ao storage.

No projeto original, cada execução copiava e reenviava todas as imagens para
uma pasta nova, e a Silver não conseguia remover as linhas repetidas.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ecosort.class_map import normalize_class
from ecosort.config import Settings, get_settings
from ecosort.contract import image_id_from_path
from ecosort.dataset import IMAGE_SUFFIXES, download_kaggle_dataset, find_class_directories

TURNOS = ("MANHA", "TARDE", "NOITE")


@dataclass(frozen=True)
class PlannedImage:
    source: Path  # arquivo original no dataset
    bronze_copy: Path  # onde ele fica na Bronze
    record: dict  # linha de metadados


def bronze_image_path(settings: Settings, true_class: str, image_id: str, suffix: str) -> Path:
    return settings.bronze_dir / "images" / true_class / f"{image_id}{suffix.lower()}"


def load_splits(settings: Settings) -> dict[str, str]:
    """Caminho da imagem -> split, a partir do manifesto (vazio se não houver manifesto)."""
    if not settings.split_manifest_path.exists():
        return {}
    from ecosort.ml.manifest import read_manifest

    return {e["image_path"]: e["split"] for e in read_manifest(settings.split_manifest_path) if e["split"]}


def plan_batch(
    dataset_root: Path, settings: Settings, batch_id: str, ingested_at: datetime, splits: dict[str, str] | None = None
) -> list[PlannedImage]:
    """Monta as linhas de metadados sem gravar nada (fácil de testar)."""
    splits = splits or {}
    class_dirs = find_class_directories(dataset_root)
    if not class_dirs:
        raise RuntimeError(f"Nenhuma pasta de classe esperada foi encontrada em {dataset_root}.")

    planned: list[PlannedImage] = []
    for class_name, class_dir in sorted(class_dirs.items()):
        images = sorted(p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if settings.max_images_per_class > 0:
            images = images[: settings.max_images_per_class]

        true_class = normalize_class(class_name)
        for idx, image_path in enumerate(images):
            rel_path = image_path.relative_to(dataset_root).as_posix()
            image_id = image_id_from_path(rel_path)
            copy_path = bronze_image_path(settings, true_class, image_id, image_path.suffix)
            record = {
                "record_id": image_id,
                "image_id": image_id,
                "true_class": true_class,
                "split": splits.get(rel_path),
                # A previsão não é feita na ingestão: a inferência é uma etapa
                # separada (ecosort.ml.inference), com cache por versão do modelo.
                # Aqui ela fica vazia (o original gravava confiança 1.0 inventada).
                "predicted_class": None,
                "confidence": None,
                "model_version": None,
                "image_path": rel_path,
                "bronze_image_path": copy_path.as_posix(),
                "file_size_kb": round(image_path.stat().st_size / 1024, 3),
                "ingestion_timestamp": ingested_at.isoformat(),
                "event_timestamp": ingested_at.isoformat(),
                "batch_id": batch_id,
                "source_type": "batch",
                "route_id": f"ROTA-{(idx % 5) + 1:02d}",
                "turno_simulado": TURNOS[idx % 3],
            }
            planned.append(PlannedImage(image_path, copy_path, record))

    if not planned:
        raise RuntimeError("Nenhuma imagem foi localizada para ingestão batch.")
    return planned


def copy_new_images(planned: list[PlannedImage]) -> list[Path]:
    """Copia para a Bronze só as imagens que ainda não estão lá. Devolve as novas."""
    new_files: list[Path] = []
    for item in planned:
        if item.bronze_copy.exists():
            continue
        item.bronze_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item.source, item.bronze_copy)
        new_files.append(item.bronze_copy)
    return new_files


def write_metadata(records: list[dict], path: Path) -> None:
    """Grava os metadados em Parquet com tipos explícitos.

    Colunas sempre vazias (como a previsão, por enquanto) precisam de tipo
    declarado; sem isso o Parquet as grava como tipo "nulo" e o Spark não
    consegue juntá-las com as do streaming.
    """
    import pandas as pd  # import tardio: os testes de unidade não precisam do pandas

    df = pd.DataFrame(records).astype(
        {"predicted_class": "string", "model_version": "string", "confidence": "float64", "split": "string"}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def run_batch_ingestion(settings: Settings | None = None, *, now: datetime | None = None) -> dict:
    from ecosort.storage import ensure_buckets, upload_file

    settings = settings or get_settings()
    ensure_buckets(settings)
    dataset_root = download_kaggle_dataset(settings)

    ingested_at = now or datetime.now(UTC)
    batch_id = ingested_at.strftime("batch_%Y%m%dT%H%M%S%fZ")
    planned = plan_batch(dataset_root, settings, batch_id, ingested_at, load_splits(settings))

    new_images = copy_new_images(planned)
    parquet_path = settings.bronze_dir / "batch_metadata" / f"batch_id={batch_id}" / "metadata.parquet"
    write_metadata([p.record for p in planned], parquet_path)

    upload_file(settings.storage_bucket_bronze, f"batch_metadata/batch_id={batch_id}/metadata.parquet", parquet_path, settings)
    uploaded_images = 0
    if settings.upload_images_to_storage:
        for image in new_images:
            key = image.relative_to(settings.bronze_dir).as_posix()
            upload_file(settings.storage_bucket_bronze, key, image, settings)
            uploaded_images += 1

    print(f"[batch] {len(planned)} registros em {parquet_path}; {len(new_images)} imagens novas na Bronze")
    return {
        "batch_id": batch_id,
        "records": len(planned),
        "new_images": len(new_images),
        "uploaded_images": uploaded_images,
        "classes": sorted({p.record["true_class"] for p in planned}),
        "parquet_path": str(parquet_path),
        "dataset_root": str(dataset_root),
    }


if __name__ == "__main__":
    print(run_batch_ingestion())
