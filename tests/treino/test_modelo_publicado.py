"""O modelo de verdade: paridade com o treino e o arquivo publicado no GitHub Release.

Roda no job "Treino" do CI, que tem PyTorch e acesso à internet.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

from ml.training.train import build_transforms  # noqa: E402
from PIL import Image  # noqa: E402

from ecosort.ml.classifier import Classifier, ensure_model, read_release  # noqa: E402

pytestmark = pytest.mark.treino

RELEASE = Path(__file__).resolve().parents[2] / "ml" / "modelo" / "release.json"


def test_preprocessamento_do_pipeline_e_identico_ao_do_treino(tmp_path):
    # "Training-serving skew": se o pipeline preparar a imagem diferente do
    # treino, a acurácia cai sem nenhum erro aparecer. Aqui comparamos os dois.
    release = read_release(RELEASE)
    rng = np.random.default_rng(0)

    class SemModelo(Classifier):
        def __init__(self):  # só o pré-processamento, sem carregar o ONNX
            import json

            labels = json.loads(release.labels_path.read_text(encoding="utf-8"))
            self.image_size = labels["image_size"]
            self.mean = np.array(labels["mean"], dtype=np.float32).reshape(3, 1, 1)
            self.std = np.array(labels["std"], dtype=np.float32).reshape(3, 1, 1)

    clf = SemModelo()
    for size in [(384, 384), (500, 300), (100, 100)]:
        img = Image.fromarray(rng.integers(0, 255, (*size[::-1], 3), dtype=np.uint8))
        ours = clf.preprocess(img)
        theirs = build_transforms(train=False)(img).numpy()
        assert np.abs(ours - theirs).max() < 1e-5, size


def test_modelo_publicado_baixa_confere_e_classifica(tmp_path):
    release = read_release(RELEASE)
    model_path = ensure_model(release, tmp_path / "cache")  # baixa do GitHub e confere o SHA-256

    clf = Classifier(model_path, release.labels_path, release.model_version)
    image = tmp_path / "x.png"
    Image.new("RGB", (384, 384), (120, 120, 120)).save(image)
    prediction = clf.predict_paths([image])[0]

    assert prediction.predicted_class in clf.classes
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
