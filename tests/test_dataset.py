"""Descoberta e preparação do dataset (src/ecosort/dataset.py)."""

from __future__ import annotations

import pytest
from PIL import Image

from ecosort import dataset
from ecosort.class_map import EXPECTED_CLASSES


def test_find_class_directories_reconhece_pastas_e_aliases(tmp_path, make_image):
    make_image(tmp_path / "garbage-dataset" / "Plastic" / "a.jpg")
    make_image(tmp_path / "garbage-dataset" / "batteries" / "b.png")
    make_image(tmp_path / "garbage-dataset" / "organic" / "sub" / "c.jpeg")  # imagem em subpasta

    found = dataset.find_class_directories(tmp_path)

    assert set(found) == {"plastic", "battery", "biological"}
    assert found["plastic"].name == "Plastic"


def test_find_class_directories_ignora_pastas_sem_imagem_e_desconhecidas(tmp_path, make_image):
    (tmp_path / "glass").mkdir()  # pasta vazia
    (tmp_path / "metal").mkdir()
    (tmp_path / "metal" / "leia-me.txt").write_text("não é imagem")
    make_image(tmp_path / "isopor" / "x.jpg")  # classe fora do mapa

    assert dataset.find_class_directories(tmp_path) == {}


def test_find_class_directories_pasta_inexistente(tmp_path):
    assert dataset.find_class_directories(tmp_path / "nao-existe") == {}


def test_count_images_conta_so_extensoes_de_imagem(tmp_path, make_image):
    make_image(tmp_path / "paper" / "1.jpg")
    make_image(tmp_path / "paper" / "2.JPG")
    (tmp_path / "paper" / "notas.csv").write_text("a,b")

    assert dataset._count_images(tmp_path) == 2


def test_create_sample_dataset_gera_5_imagens_por_classe(settings):
    root = dataset.create_sample_dataset(settings)

    found = dataset.find_class_directories(root)
    assert set(found) == EXPECTED_CLASSES
    for class_dir in found.values():
        imagens = sorted(class_dir.glob("*.jpg"))
        assert len(imagens) == 5
        with Image.open(imagens[0]) as img:
            assert img.size == (224, 224)


def test_create_sample_dataset_e_idempotente(settings):
    dataset.create_sample_dataset(settings)
    dataset.create_sample_dataset(settings)

    assert dataset._count_images(settings.kaggle_dataset_dir) == 5 * len(EXPECTED_CLASSES)


def test_download_usa_dataset_existente_sem_chamar_o_kaggle(settings, monkeypatch, make_image):
    make_image(settings.kaggle_dataset_dir / "glass" / "g.jpg")

    def falha(*args, **kwargs):
        raise AssertionError("não deveria chamar o Kaggle")

    monkeypatch.setattr(dataset.subprocess, "run", falha)

    assert dataset.download_kaggle_dataset(settings) == settings.kaggle_dataset_dir


def test_download_sem_credenciais_e_sem_amostra_falha(settings, no_kaggle_credentials):
    with pytest.raises(RuntimeError, match="credenciais Kaggle ausentes"):
        dataset.download_kaggle_dataset(settings)


def test_download_sem_credenciais_com_amostra_gera_amostra(settings, no_kaggle_credentials):
    from dataclasses import replace

    com_amostra = replace(settings, allow_sample_data=True)

    root = dataset.download_kaggle_dataset(com_amostra)

    assert set(dataset.find_class_directories(root)) == EXPECTED_CLASSES


def test_download_com_credenciais_chama_o_cli_do_kaggle(settings, no_kaggle_credentials, monkeypatch, make_image):
    monkeypatch.setenv("KAGGLE_USERNAME", "usuario")
    monkeypatch.setenv("KAGGLE_KEY", "chave-falsa")
    chamadas = []

    def kaggle_falso(cmd, check):
        chamadas.append(cmd)
        make_image(settings.kaggle_dataset_dir / "garbage-dataset" / "paper" / "p.jpg")

    monkeypatch.setattr(dataset.subprocess, "run", kaggle_falso)

    dataset.download_kaggle_dataset(settings)

    assert chamadas[0][:4] == ["kaggle", "datasets", "download", "-d"]
    assert settings.kaggle_dataset in chamadas[0]


def test_amostra_sintetica_e_trocada_pelo_dataset_real_quando_ha_credenciais(settings, no_kaggle_credentials, monkeypatch, make_image):
    # Antes, a amostra "parecia" o dataset e o download real nunca acontecia.
    from dataclasses import replace

    dataset.create_sample_dataset(replace(settings, allow_sample_data=True))
    assert (settings.kaggle_dataset_dir / dataset.SAMPLE_MARKER).exists()

    monkeypatch.setenv("KAGGLE_USERNAME", "usuario")
    monkeypatch.setenv("KAGGLE_KEY", "chave-falsa")

    def kaggle_falso(cmd, check):
        make_image(settings.kaggle_dataset_dir / "garbage-dataset" / "paper" / "real.jpg")

    monkeypatch.setattr(dataset.subprocess, "run", kaggle_falso)

    root = dataset.download_kaggle_dataset(settings)

    imagens = sorted(p.name for p in root.rglob("*.jpg"))
    assert imagens == ["real.jpg"]  # a amostra sintética foi apagada


def _tres_versoes(root, make_image):
    """Imita o dataset do Kaggle: as mesmas classes em três pastas de versão."""
    for versao in ["original", "standardized_256", "standardized_384"]:
        make_image(root / versao / "paper" / "p1.jpg")
        make_image(root / versao / "glass" / "g1.jpg")


def test_dataset_com_tres_versoes_usa_so_a_versao_do_manifesto(tmp_path, make_image):
    _tres_versoes(tmp_path, make_image)

    found = dataset.find_class_directories(tmp_path)

    assert found == {
        "paper": tmp_path / "standardized_384" / "paper",
        "glass": tmp_path / "standardized_384" / "glass",
    }
    assert dataset.count_dataset_images(tmp_path) == 2  # e não 6


def test_classe_em_duas_pastas_falha_em_vez_de_escolher_em_silencio(tmp_path, make_image):
    _tres_versoes(tmp_path, make_image)

    with pytest.raises(ValueError, match="mais de uma pasta"):
        dataset.find_class_directories(tmp_path, variant=None)


def test_manifesto_versionado_usa_a_mesma_versao_do_dataset():
    from ecosort.config import DEFAULT_SPLIT_MANIFEST
    from ecosort.ml.manifest import read_manifest

    caminhos = [e["image_path"] for e in read_manifest(DEFAULT_SPLIT_MANIFEST)]

    assert caminhos
    assert all(c.startswith(f"{dataset.DATASET_VARIANT}/") for c in caminhos)
