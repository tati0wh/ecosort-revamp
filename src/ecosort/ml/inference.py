"""Inferência batch: classifica as imagens da Bronze com o modelo em uso.

A inferência é tratada como mais uma transformação do pipeline, com as mesmas
regras das outras:
- Idempotente: só classifica imagens que ainda não têm previsão da versão
  atual do modelo. Rodar de novo não refaz nada; trocar de modelo (outro
  `model_version` no release.json) reclassifica tudo automaticamente.
- Só acréscimo na Bronze: cada execução grava um Parquet novo em
  `bronze/predictions/<model_version>/`. Previsões antigas continuam lá
  (dá para comparar versões); a Silver escolhe as da versão atual.
- Linhagem: cada previsão leva `model_version` e `predicted_at`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from ecosort.config import Settings, get_settings
from ecosort.ml.classifier import Classifier, read_release

PREDICTION_COLUMNS = ["image_id", "predicted_class", "confidence", "class_probabilities", "model_version", "predicted_at"]


def predictions_dir(settings: Settings, model_version: str) -> Path:
    return settings.bronze_dir / "predictions" / model_version


def images_to_classify(settings: Settings, model_version: str):
    """Imagens da Bronze (batch) sem previsão desta versão do modelo."""
    import pandas as pd

    metadata_dir = settings.bronze_dir / "batch_metadata"
    files = sorted(metadata_dir.rglob("*.parquet")) if metadata_dir.exists() else []
    if not files:
        return pd.DataFrame(columns=["image_id", "bronze_image_path"])
    images = (
        pd.concat([pd.read_parquet(f, columns=["image_id", "bronze_image_path"]) for f in files])
        .drop_duplicates("image_id")
        .sort_values("image_id")
    )
    done_dir = predictions_dir(settings, model_version)
    done_files = sorted(done_dir.glob("*.parquet")) if done_dir.exists() else []
    if done_files:
        done = set(pd.concat([pd.read_parquet(f, columns=["image_id"]) for f in done_files])["image_id"])
        images = images[~images["image_id"].isin(done)]
    return images.reset_index(drop=True)


def classify_batch(settings: Settings | None = None, *, classifier: Classifier | None = None) -> dict:
    import pandas as pd

    settings = settings or get_settings()
    model_version = classifier.model_version if classifier else read_release(settings.model_release_path).model_version
    pending = images_to_classify(settings, model_version)
    if pending.empty:
        print(f"[inferencia] Nenhuma imagem nova para {model_version}.")
        return {"model_version": model_version, "classified": 0, "output": None}

    classifier = classifier or Classifier.from_settings(settings)
    print(f"[inferencia] Classificando {len(pending)} imagens com {model_version}...")
    predictions = classifier.predict_paths(
        [Path(p) for p in pending["bronze_image_path"]], batch_size=settings.inference_batch_size
    )

    predicted_at = datetime.now(UTC)
    rows = pd.DataFrame(
        {
            "image_id": pending["image_id"],
            "predicted_class": [p.predicted_class for p in predictions],
            "confidence": [p.confidence for p in predictions],
            # JSON em texto: funciona igual no pandas, no Spark e no DuckDB (json_extract).
            "class_probabilities": [json.dumps(p.probabilities, sort_keys=True) for p in predictions],
            "model_version": model_version,
            "predicted_at": predicted_at.isoformat(),
        },
        columns=PREDICTION_COLUMNS,
    )
    out = predictions_dir(settings, model_version) / f"{predicted_at:%Y%m%dT%H%M%S%fZ}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out, index=False)
    print(f"[inferencia] {len(rows)} previsões gravadas em {out}")
    return {"model_version": model_version, "classified": len(rows), "output": str(out)}


if __name__ == "__main__":
    print(classify_batch())
