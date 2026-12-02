"""Fixtures compartilhadas pelos testes.

Os testes desta pasta são de unidade: não precisam de Docker, Spark, Kafka
nem do dataset do Kaggle. Tudo o que tocam em disco fica numa pasta
temporária criada pelo pytest (`tmp_path`), apagada no fim.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from ecosort.config import Settings


def _make_image(path: Path, size: tuple[int, int] = (8, 8)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(120, 160, 90)).save(path, format="JPEG")
    return path


@pytest.fixture
def make_image():
    """Função que cria uma imagem JPEG mínima, para os testes terem um arquivo real."""
    return _make_image


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings apontando para uma pasta temporária, sem amostra sintética."""
    lakehouse = tmp_path / "lakehouse"
    return Settings(
        data_dir=tmp_path,
        lakehouse_dir=lakehouse,
        duckdb_path=tmp_path / "duckdb" / "ecosort.duckdb",
        kaggle_dataset_dir=tmp_path / "raw" / "garbage-classification-v2",
        allow_sample_data=False,
        model_cache_dir=tmp_path / "models",
    )


@pytest.fixture
def no_kaggle_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Garante que o teste não enxergue credenciais reais do Kaggle da máquina."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)


FIXTURES = Path(__file__).parent / "fixtures"
TINY_MODEL = FIXTURES / "classificador_minusculo.onnx"
TINY_MODEL_SHA256 = "e74371294059f4eeab19a84856a90c1a9f645ede1cd009ff3e1c332454a4e4c8"


@pytest.fixture
def tiny_release(tmp_path):
    """release.json apontando para o modelo minúsculo (URL file://, sem internet)."""
    import json
    import shutil

    folder = tmp_path / "release"
    folder.mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / "ml" / "modelo" / "labels.json", folder / "labels.json")
    release = folder / "release.json"
    release.write_text(
        json.dumps(
            {
                "model_version": "minusculo-v1",
                "url": TINY_MODEL.resolve().as_uri(),
                "sha256": TINY_MODEL_SHA256,
                "labels": "labels.json",
            }
        ),
        encoding="utf-8",
    )
    return release
