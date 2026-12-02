from __future__ import annotations

import os
import random
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Iterable

from PIL import Image, ImageDraw

from ecosort.class_map import EXPECTED_CLASSES, display_class, normalize_class
from ecosort.config import Settings, get_settings

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Arquivo que marca a pasta como amostra sintética (e não o dataset real).
SAMPLE_MARKER = "_AMOSTRA_SINTETICA.txt"


def _has_kaggle_credentials() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.exists() or bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))


def _count_images(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


# O dataset do Kaggle traz as mesmas fotos em três versões: original/,
# standardized_256/ e standardized_384/. O manifesto (ml/split_manifest.csv) e o
# modelo usam standardized_384; a escolha é explícita para não depender da ordem
# em que o sistema de arquivos lista as pastas.
DATASET_VARIANT = "standardized_384"


def _search_root(dataset_dir: Path, variant: str | None) -> Path:
    if variant and (dataset_dir / variant).is_dir():
        return dataset_dir / variant
    return dataset_dir


def _candidate_dataset_dirs(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return [root, *sorted(p for p in root.rglob("*") if p.is_dir())]


def find_class_directories(dataset_dir: Path, variant: str | None = DATASET_VARIANT) -> Dict[str, Path]:
    """Mapeia cada classe para a sua pasta de imagens.

    Se ``dataset_dir/variant`` existir, só ela é considerada. Se uma classe
    aparecer em mais de uma pasta, falha: escolher uma em silêncio faria o
    pipeline ler imagens diferentes das do manifesto sem erro nenhum.
    """
    found: Dict[str, list[Path]] = {}
    for candidate in _candidate_dataset_dirs(_search_root(dataset_dir, variant)):
        normalized = normalize_class(candidate.name)
        if normalized in EXPECTED_CLASSES:
            if any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in candidate.rglob("*")):
                found.setdefault(normalized, []).append(candidate)
    ambiguous = {c: dirs for c, dirs in found.items() if len(dirs) > 1}
    if ambiguous:
        detalhes = "; ".join(f"{c}: {', '.join(str(d) for d in dirs)}" for c, dirs in sorted(ambiguous.items()))
        raise ValueError(f"Classe encontrada em mais de uma pasta ({detalhes}). Ajuste DATASET_VARIANT ou a pasta do dataset.")
    return {c: dirs[0] for c, dirs in found.items()}


def count_dataset_images(dataset_dir: Path) -> int:
    """Conta só as imagens que o pipeline vai usar (as das pastas de classe)."""
    return sum(_count_images(d) for d in find_class_directories(dataset_dir).values())


def create_sample_dataset(settings: Settings | None = None, images_per_class: int = 5) -> Path:
    settings = settings or get_settings()
    root = settings.kaggle_dataset_dir
    root.mkdir(parents=True, exist_ok=True)
    (root / SAMPLE_MARKER).write_text(
        "Imagens sintéticas geradas sem credenciais do Kaggle. "
        "Com credenciais, esta pasta é apagada e o dataset real é baixado.\n",
        encoding="utf-8",
    )
    random.seed(216)
    for class_name in sorted(EXPECTED_CLASSES):
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(images_per_class):
            img_path = class_dir / f"sample_{class_name}_{idx:03d}.jpg"
            if img_path.exists():
                continue
            img = Image.new("RGB", (224, 224), color=(random.randint(40, 220), random.randint(40, 220), random.randint(40, 220)))
            draw = ImageDraw.Draw(img)
            draw.text((16, 96), display_class(class_name), fill=(255, 255, 255))
            img.save(img_path, format="JPEG", quality=85)
    return root


def download_kaggle_dataset(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    target = settings.kaggle_dataset_dir
    target.mkdir(parents=True, exist_ok=True)

    is_sample = (target / SAMPLE_MARKER).exists()
    if is_sample and _has_kaggle_credentials():
        # Antes, a amostra sintética "parecia" o dataset e o download real nunca acontecia.
        print("[dataset] Amostra sintética encontrada e credenciais disponíveis: trocando pelo dataset real.")
        shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

    existing = count_dataset_images(target)
    if existing > 0:
        print(f"[dataset] Dataset já encontrado em {_search_root(target, DATASET_VARIANT)} com {existing} imagens.")
        return target

    if _has_kaggle_credentials():
        print(f"[dataset] Baixando dataset Kaggle: {settings.kaggle_dataset}")
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                settings.kaggle_dataset,
                "-p",
                str(target),
                "--unzip",
            ],
            check=True,
        )
        found = count_dataset_images(target)
        if found == 0:
            raise RuntimeError(f"Download Kaggle concluído, mas nenhuma imagem foi encontrada em {target}.")
        print(f"[dataset] Download concluído com {found} imagens.")
        return target

    if settings.allow_sample_data:
        print("[dataset] Credenciais Kaggle não encontradas. Gerando amostra sintética para validar a arquitetura.")
        return create_sample_dataset(settings)

    raise RuntimeError(
        "Dataset Kaggle não encontrado e credenciais Kaggle ausentes. "
        "Coloque kaggle/kaggle.json ou configure KAGGLE_USERNAME/KAGGLE_KEY."
    )


def reset_dataset(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    if settings.kaggle_dataset_dir.exists():
        shutil.rmtree(settings.kaggle_dataset_dir)
