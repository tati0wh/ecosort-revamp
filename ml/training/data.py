"""Dados do treino: manifesto, classes e pesos. Python puro (testável sem torch).

A ordem das classes vem da seed do dbt (`dbt/seeds/classes_residuos.csv`), a
mesma fonte de regra de negócio do pipeline. O índice de cada classe na saída
do modelo é a posição dela nessa lista, e essa lista vai junto com o modelo
(`labels.json`): quem usa o modelo não precisa adivinhar qual neurônio é qual classe.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    image_path: str  # relativo à raiz do dataset
    label: int  # índice da classe
    true_class: str
    split: str


def read_classes(seed_csv: Path) -> list[str]:
    with seed_csv.open(encoding="utf-8", newline="") as f:
        return [row["classe"] for row in csv.DictReader(f)]


def read_samples(manifest_csv: Path, classes: list[str]) -> list[Sample]:
    """Imagens utilizáveis (status ok, com split) do manifesto."""
    index = {c: i for i, c in enumerate(classes)}
    samples = []
    with manifest_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] != "ok" or row["split"] not in SPLITS:
                continue
            if row["true_class"] not in index:
                raise ValueError(f"classe {row['true_class']!r} do manifesto não existe na seed")
            samples.append(Sample(row["image_path"], index[row["true_class"]], row["true_class"], row["split"]))
    return samples


def by_split(samples: list[Sample]) -> dict[str, list[Sample]]:
    return {split: [s for s in samples if s.split == split] for split in SPLITS}


def find_dataset_root(search_root: Path, example_path: str, max_depth: int = 4) -> Path:
    """Acha a pasta a partir da qual os caminhos do manifesto existem.

    No Kaggle, o dataset fica montado em algum lugar dentro de /kaggle/input,
    e o caminho exato pode mudar. Em vez de fixar, procuramos a pasta onde
    `example_path` (um caminho do manifesto) existe.
    """
    if (search_root / example_path).is_file():
        return search_root
    frontier = [search_root]
    for _ in range(max_depth):
        next_frontier = []
        for folder in frontier:
            for child in sorted(p for p in folder.iterdir() if p.is_dir()):
                if (child / example_path).is_file():
                    return child
                next_frontier.append(child)
        frontier = next_frontier
    raise FileNotFoundError(f"Nenhuma pasta em {search_root} contém {example_path}")


def class_counts(samples: list[Sample], n_classes: int) -> list[int]:
    counts = Counter(s.label for s in samples)
    return [counts.get(i, 0) for i in range(n_classes)]


def class_weights(counts: list[int]) -> list[float]:
    """Peso de cada classe na função de perda, para compensar o desbalanceamento.

    Usamos 1/sqrt(frequência) em vez de 1/frequência: compensa as classes
    pequenas (trash tem 4x menos imagens que clothes) sem exagerar, o que
    deixaria o modelo instável. Normalizado para a média ser 1.
    """
    if any(c == 0 for c in counts):
        raise ValueError("todas as classes precisam ter ao menos uma imagem de treino")
    raw = [1 / math.sqrt(c) for c in counts]
    mean = sum(raw) / len(raw)
    return [w / mean for w in raw]
