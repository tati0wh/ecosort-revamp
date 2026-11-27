"""Smoke test do treino: roda o script inteiro na CPU, num dataset sintético minúsculo.

Não mede qualidade (os pesos são aleatórios e as imagens são sintéticas); garante
que o notebook do Kaggle não vai quebrar: leitura do manifesto, treino nas duas
fases, avaliação, exportação ONNX conferida e todos os artefatos gravados.
Roda no CI (job "Treino: smoke test") com PyTorch para CPU.
"""

from __future__ import annotations

import csv
import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

from ml.training.train import main  # noqa: E402

from ecosort.config import Settings  # noqa: E402
from ecosort.dataset import create_sample_dataset  # noqa: E402
from ecosort.ml.manifest import build_manifest, scan_dataset, write_manifest  # noqa: E402

pytestmark = pytest.mark.treino


@pytest.fixture(scope="module")
def modelo(tmp_path_factory):
    base = tmp_path_factory.mktemp("treino")
    dataset_root = base / "input" / "garbage-v2"
    create_sample_dataset(Settings(kaggle_dataset_dir=dataset_root), images_per_class=15)
    manifest = base / "split_manifest.csv"
    write_manifest(build_manifest(scan_dataset(dataset_root)), manifest)
    out = base / "modelo"
    result = main(
        [
            "--data-root", str(base / "input"),
            "--manifest", str(manifest),
            "--out", str(out),
            "--no-pretrained",
            "--epochs-head", "1",
            "--epochs-finetune", "1",
            "--batch-size", "16",
            "--workers", "0",
        ]
    )
    return out, result


def test_gera_todos_os_artefatos(modelo):
    out, _ = modelo
    for name in ["ecosort_classifier.onnx", "labels.json", "metrics.json", "model_card.md", "test_predictions.csv", "confusion_matrix.csv"]:
        assert (out / name).is_file(), name


def test_labels_seguem_a_seed_e_descrevem_a_entrada(modelo):
    out, _ = modelo
    labels = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    assert labels["classes"][0] == "battery" and len(labels["classes"]) == 10
    assert labels["image_size"] == 224


def test_onnx_confere_com_pytorch(modelo):
    out, _ = modelo
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["onnx_max_abs_diff"] < 1e-3
    assert metrics["config"]["pretrained"] is False
    assert len(metrics["data"]["manifest_sha256"]) == 64


def test_onnx_aceita_lotes_de_tamanhos_diferentes(modelo):
    import numpy as np
    import onnxruntime as ort

    out, _ = modelo
    session = ort.InferenceSession(str(out / "ecosort_classifier.onnx"), providers=["CPUExecutionProvider"])
    for n in (1, 3):
        logits = session.run(["logits"], {"image": np.zeros((n, 3, 224, 224), dtype=np.float32)})[0]
        assert logits.shape == (n, 10)


def test_previsoes_do_teste_batem_com_as_metricas(modelo):
    out, result = modelo
    with (out / "test_predictions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == result["test"]["n"]
    acertos = sum(r["correct"] == "True" for r in rows)
    assert acertos / len(rows) == pytest.approx(result["test"]["accuracy"])
