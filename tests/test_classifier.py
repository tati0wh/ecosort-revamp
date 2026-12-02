"""Classificador ONNX (src/ecosort/ml/classifier.py), com um modelo minúsculo de teste."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ecosort import class_map
from ecosort.ml import classifier as C

pytest.importorskip("onnxruntime")

REPO_RELEASE = Path(__file__).resolve().parents[1] / "ml" / "modelo" / "release.json"
TINY_MODEL_SHA256 = "e74371294059f4eeab19a84856a90c1a9f645ede1cd009ff3e1c332454a4e4c8"


def _imagem(path, cor):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (384, 384), cor).save(path)
    return path


@pytest.fixture
def clf(tiny_release, tmp_path):
    release = C.read_release(tiny_release)
    model_path = C.ensure_model(release, tmp_path / "cache")
    return C.Classifier(model_path, release.labels_path, release.model_version)


def test_release_do_repositorio_e_coerente():
    release = C.read_release(REPO_RELEASE)
    metrics = json.loads((REPO_RELEASE.parent / "metrics.json").read_text(encoding="utf-8"))
    labels = json.loads(release.labels_path.read_text(encoding="utf-8"))

    assert release.model_version == metrics["model_version"]  # o ponteiro aponta para o modelo avaliado
    assert len(release.sha256) == 64
    assert release.url.startswith("https://github.com/tati0wh/ecosort-revamp/releases/download/")
    assert labels["classes"] == sorted(class_map.EXPECTED_CLASSES)  # mesma ordem da seed


def test_ensure_model_baixa_confere_e_guarda_no_cache(tiny_release, tmp_path, monkeypatch):
    release = C.read_release(tiny_release)

    path = C.ensure_model(release, tmp_path / "cache")
    assert path.name == "minusculo-v1.onnx"
    assert C.file_sha256(path) == TINY_MODEL_SHA256

    def sem_rede(*args, **kwargs):
        raise AssertionError("não deveria baixar de novo")

    monkeypatch.setattr(urllib.request, "urlopen", sem_rede)
    assert C.ensure_model(release, tmp_path / "cache") == path  # usa o cache


def test_ensure_model_recusa_arquivo_com_hash_diferente(tiny_release, tmp_path):
    data = json.loads(tiny_release.read_text(encoding="utf-8"))
    data["sha256"] = "0" * 64
    tiny_release.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(RuntimeError, match="recusado"):
        C.ensure_model(C.read_release(tiny_release), tmp_path / "cache")

    assert list((tmp_path / "cache").iterdir()) == []  # nada corrompido fica no cache


def test_ensure_model_substitui_cache_corrompido(tiny_release, tmp_path):
    release = C.read_release(tiny_release)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "minusculo-v1.onnx").write_bytes(b"corrompido")

    path = C.ensure_model(release, cache)

    assert C.file_sha256(path) == TINY_MODEL_SHA256


def test_preprocess_redimensiona_e_normaliza(clf):
    array = clf.preprocess(Image.new("RGB", (384, 384), (255, 0, 0)))

    assert array.shape == (3, 224, 224)
    assert array.dtype == np.float32
    assert array[0, 0, 0] == pytest.approx((1.0 - 0.485) / 0.229)  # canal R cheio
    assert array[1, 0, 0] == pytest.approx((0.0 - 0.456) / 0.224)  # canal G vazio


def test_previsoes_e_probabilidades(clf, tmp_path):
    paths = [
        _imagem(tmp_path / "v.png", (250, 10, 10)),
        _imagem(tmp_path / "g.png", (10, 250, 10)),
        _imagem(tmp_path / "a.png", (10, 10, 250)),
        _imagem(tmp_path / "v2.png", (240, 20, 20)),
        _imagem(tmp_path / "g2.png", (20, 240, 20)),
    ]

    predictions = clf.predict_paths(paths, batch_size=2)  # 3 lotes: 2 + 2 + 1

    assert [p.predicted_class for p in predictions] == ["battery", "biological", "cardboard", "battery", "biological"]
    for p in predictions:
        assert set(p.probabilities) == set(clf.classes)
        assert sum(p.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
        assert p.confidence == pytest.approx(max(p.probabilities.values()), abs=1e-6)
        assert 0 < p.confidence <= 1


def test_imagem_rgba_ou_cinza_e_convertida_para_rgb(clf, tmp_path):
    cinza = tmp_path / "cinza.png"
    Image.new("L", (100, 100), 128).save(cinza)

    assert len(clf.predict_paths([cinza])) == 1
