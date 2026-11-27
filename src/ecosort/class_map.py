"""Classes de resíduo e regras de negócio associadas.

A fonte da verdade é a seed do dbt `dbt/seeds/classes_residuos.csv`
(classe, nome de exibição, se é reciclável e o destino do resíduo).
O Python lê o mesmo arquivo que o dbt carrega no banco: se a regra mudar,
muda num lugar só e vale para as duas partes do pipeline.

Aqui ficam só os apelidos (aliases), que são normalização de texto e não
regra de negócio.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

# src/ecosort/class_map.py -> raiz do projeto (no Docker: /app).
_DEFAULT_SEED = Path(__file__).resolve().parents[2] / "dbt" / "seeds" / "classes_residuos.csv"
SEED_PATH = Path(os.getenv("ECOSORT_CLASSES_SEED", str(_DEFAULT_SEED)))

ALIASES = {
    "organic": "biological",
    "batteries": "battery",
    "garbage": "trash",
    "shoe": "shoes",
    "clothing": "clothes",
}


def _load_seed(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    classes = {}
    for row in rows:
        classes[row["classe"]] = {
            "nome_exibicao": row["nome_exibicao"],
            "reciclavel": row["reciclavel"].strip().lower() == "true",
            "destino": row["destino"],
        }
    return classes


CLASSES = _load_seed(SEED_PATH)
EXPECTED_CLASSES = set(CLASSES)
RECYCLABLE_CLASSES = {c for c, info in CLASSES.items() if info["reciclavel"]}
NON_RECYCLABLE_CLASSES = EXPECTED_CLASSES - RECYCLABLE_CLASSES
DISPLAY_LABELS = {c: info["nome_exibicao"] for c, info in CLASSES.items()}


def normalize_class(label: str | None) -> str:
    if label is None:
        return "unknown"
    value = str(label).strip().lower().replace(" ", "_").replace("-", "_")
    return ALIASES.get(value, value)


def display_class(label: str | None) -> str:
    normalized = normalize_class(label)
    return DISPLAY_LABELS.get(normalized, str(label or "Unknown").strip().title())


def is_recyclable(label: str | None) -> bool:
    return normalize_class(label) in RECYCLABLE_CLASSES


def destination(label: str | None) -> str | None:
    info = CLASSES.get(normalize_class(label))
    return info["destino"] if info else None


def expected_display_classes() -> list[str]:
    return [DISPLAY_LABELS[c] for c in sorted(EXPECTED_CLASSES)]
