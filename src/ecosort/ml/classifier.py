"""Classificador de resíduos em produção: modelo ONNX rodando na CPU.

O modelo treinado na etapa 5 fica num GitHub Release. O arquivo
`ml/modelo/release.json` é o "ponteiro" para a versão em uso: URL, SHA-256 e
`model_version`. Trocar de modelo é editar esse arquivo num commit, e a
mudança fica registrada no histórico como qualquer outra.

Duas proteções contra erros silenciosos:
- Integridade: o arquivo baixado só é usado se o SHA-256 bater com o do
  modelo avaliado. Um download corrompido ou um arquivo trocado é recusado.
- Pré-processamento igual ao do treino: redimensionar para 224x224 e
  normalizar com a média e o desvio do ImageNet, exatamente como a
  avaliação do treino (`ml/training/train.py`). Diferenças aqui
  ("training-serving skew") derrubam a acurácia sem gerar nenhum erro.
  Um teste compara este código com o do treino.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ecosort.config import Settings


@dataclass(frozen=True)
class ModelRelease:
    model_version: str
    url: str
    sha256: str
    labels_path: Path


@dataclass(frozen=True)
class Prediction:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]  # probabilidade de cada classe (soma 1)


def read_release(path: Path) -> ModelRelease:
    data = json.loads(path.read_text(encoding="utf-8"))
    return ModelRelease(
        model_version=data["model_version"],
        url=data["url"],
        sha256=data["sha256"].lower(),
        labels_path=path.parent / data["labels"],
    )


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(release: ModelRelease, cache_dir: Path) -> Path:
    """Devolve o caminho do modelo local, baixando se preciso. Sempre confere o SHA-256.

    O download vai para um arquivo temporário e só é movido para o cache
    depois de conferido: um download interrompido nunca vira "o modelo".
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{release.model_version}.onnx"

    if target.exists():
        if file_sha256(target) == release.sha256:
            return target
        print(f"[modelo] {target.name} no cache não confere com o SHA-256 esperado; baixando de novo.")
        target.unlink()

    print(f"[modelo] Baixando {release.model_version} de {release.url}")
    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(release.url, timeout=120) as response:  # URL vem do release.json versionado
            shutil.copyfileobj(response, tmp)
    actual = file_sha256(tmp_path)
    if actual != release.sha256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 do modelo baixado ({actual[:12]}…) diferente do esperado ({release.sha256[:12]}…). "
            "O arquivo foi recusado."
        )
    tmp_path.replace(target)
    print(f"[modelo] {target.name} conferido (SHA-256 {actual[:12]}…)")
    return target


class Classifier:
    def __init__(self, model_path: Path, labels_path: Path, model_version: str):
        import onnxruntime as ort  # import tardio: só quem classifica precisa do onnxruntime

        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        self.classes: list[str] = labels["classes"]
        self.image_size: int = labels["image_size"]
        self.mean = np.array(labels["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(labels["std"], dtype=np.float32).reshape(3, 1, 1)
        self.model_version = model_version
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    @classmethod
    def from_settings(cls, settings: Settings) -> Classifier:
        release = read_release(settings.model_release_path)
        model_path = ensure_model(release, settings.model_cache_dir)
        return cls(model_path, release.labels_path, release.model_version)

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Imagem PIL -> array (3, 224, 224) normalizado, igual à avaliação do treino."""
        resized = image.convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0  # (H, W, 3) entre 0 e 1
        return (array.transpose(2, 0, 1) - self.mean) / self.std

    def predict_arrays(self, batch: np.ndarray) -> list[Prediction]:
        logits = self.session.run(["logits"], {"image": batch.astype(np.float32)})[0]
        logits = logits - logits.max(axis=1, keepdims=True)  # estabilidade numérica do softmax
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        predictions = []
        for row in probs:
            best = int(row.argmax())
            predictions.append(
                Prediction(
                    predicted_class=self.classes[best],
                    confidence=float(row[best]),
                    probabilities={c: round(float(p), 6) for c, p in zip(self.classes, row, strict=True)},
                )
            )
        return predictions

    def predict_paths(self, paths: list[Path], batch_size: int = 32) -> list[Prediction]:
        """Classifica arquivos de imagem em lotes (mais rápido que um por vez)."""
        predictions: list[Prediction] = []
        for start in range(0, len(paths), batch_size):
            arrays = []
            for path in paths[start : start + batch_size]:
                with Image.open(path) as img:
                    arrays.append(self.preprocess(img))
            predictions += self.predict_arrays(np.stack(arrays))
        return predictions
