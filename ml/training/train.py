"""Treina o classificador de resíduos por transfer learning e exporta para ONNX.

Roda no Kaggle Notebooks, com GPU (ver notebooks/treino_kaggle.ipynb):

    python -m ml.training.train --data-root /kaggle/input --out /kaggle/working/modelo

Decisões principais (detalhes no README, etapa 5):
- Transfer learning: partimos de uma rede treinada no ImageNet (1,2 milhão
  de fotos) e reaproveitamos o que ela já sabe sobre bordas, texturas e
  formas. Fase 1: treina só a camada final (a "cabeça"). Fase 2: libera a
  rede inteira com taxa de aprendizado menor (fine-tuning).
- Seleção pela validação: guardamos a época com o melhor F1 macro na
  validação. O teste só é usado UMA vez, no fim, para o número final.
- ONNX: formato aberto que roda na CPU com o onnxruntime, sem PyTorch.
  É o que o pipeline vai usar na etapa 6.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import inspect
import json
import platform
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torchvision
from ml.training import data as D
from ml.training import metrics as M
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
REPO_ROOT = Path(__file__).resolve().parents[2]


class ImageDataset(Dataset):
    def __init__(self, samples: list[D.Sample], root: Path, transform):
        self.samples = samples
        self.root = root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        with Image.open(self.root / sample.image_path) as img:
            image = self.transform(img.convert("RGB"))
        return image, sample.label, idx


def build_transforms(train: bool):
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        # Aumento de dados: variações que não mudam a classe (recorte, espelho,
        # luz). O modelo vê versões diferentes da mesma foto e decora menos.
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                normalize,
            ]
        )
    # Avaliação: o mesmo pré-processamento que o pipeline fará com o ONNX
    # (redimensionar para 224x224 e normalizar), sem nada aleatório.
    return transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), normalize])


def build_model(arch: str, n_classes: int, pretrained: bool) -> nn.Module:
    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    elif arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, n_classes)
    else:
        raise ValueError(f"arquitetura desconhecida: {arch}")
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for param in model.features.parameters():
        param.requires_grad = trainable


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_epoch(model, loader, criterion, optimizer, scaler, device) -> float:
    model.train()
    total_loss, total = 0.0, 0
    for images, labels, _ in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # Precisão mista: na GPU, contas em float16 onde é seguro (mais rápido, menos memória).
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            loss = criterion(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)
    return total_loss / max(total, 1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    y_true, y_pred, confidences, indices = [], [], [], []
    for images, labels, idx in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images.to(device, non_blocking=True))
        probs = torch.softmax(logits.float(), dim=1)
        conf, pred = probs.max(dim=1)
        y_true += labels.tolist()
        y_pred += pred.cpu().tolist()
        confidences += conf.cpu().tolist()
        indices += idx.tolist()
    return y_true, y_pred, confidences, indices


def fit(model, loaders, class_weights, args, device, log) -> tuple[nn.Module, list[dict]]:
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, device=device), label_smoothing=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    history: list[dict] = []
    best = {"macro_f1": -1.0, "state": None, "epoch": None}

    phases = [("cabeca", args.epochs_head, args.lr_head, False), ("rede_toda", args.epochs_finetune, args.lr_finetune, True)]
    epochs_without_gain = 0
    for phase, epochs, lr, train_backbone in phases:
        if epochs == 0:
            continue
        set_backbone_trainable(model, train_backbone)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        epochs_without_gain = 0
        for epoch in range(1, epochs + 1):
            start = time.time()
            train_loss = run_epoch(model, loaders["train"], criterion, optimizer, scaler, device)
            scheduler.step()
            y_true, y_pred, conf, _ = predict(model, loaders["val"], device)
            val = M.summarize(y_true, y_pred, conf, args.classes)
            row = {
                "fase": phase,
                "epoca": epoch,
                "train_loss": round(train_loss, 4),
                "val_accuracy": round(val["accuracy"], 4),
                "val_macro_f1": round(val["macro_f1"], 4),
                "segundos": round(time.time() - start, 1),
            }
            history.append(row)
            log(f"[treino] {row}")
            if val["macro_f1"] > best["macro_f1"]:
                best = {"macro_f1": val["macro_f1"], "state": copy.deepcopy(model.state_dict()), "epoch": f"{phase}/{epoch}"}
                epochs_without_gain = 0
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= args.patience:
                    log(f"[treino] parada antecipada: {args.patience} épocas sem melhora na validação")
                    break

    model.load_state_dict(best["state"])
    log(f"[treino] melhor época: {best['epoch']} (F1 macro na validação = {best['macro_f1']:.4f})")
    return model, history


def export_onnx(model: nn.Module, path: Path) -> None:
    """Exporta com o tamanho do lote livre (1 imagem ou várias por chamada).

    O PyTorch tem dois exportadores: o antigo (TorchScript) e o novo
    (`dynamo`, padrão nas versões recentes). Cada um declara a dimensão livre
    de um jeito, então o código escolhe conforme a versão instalada, já que
    não controlamos qual versão o Kaggle oferece.
    """
    model = model.eval().cpu()
    dummy = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)  # lote 2: lote 1 seria "fixado" pelo exportador novo
    params = inspect.signature(torch.onnx.export).parameters
    kwargs = {"input_names": ["image"], "output_names": ["logits"], "opset_version": 18}
    uses_dynamo = "dynamo" in params and params["dynamo"].default is True
    if uses_dynamo:
        kwargs["dynamic_shapes"] = ({0: torch.export.Dim("batch", min=1, max=1024)},)
    else:
        kwargs["dynamic_axes"] = {"image": {0: "batch"}, "logits": {0: "batch"}}
    # Versões novas gravam os pesos num arquivo separado por padrão;
    # queremos um .onnx único, fácil de versionar e baixar.
    if "external_data" in params:
        kwargs["external_data"] = False
    torch.onnx.export(model, (dummy,), str(path), **kwargs)


def verify_onnx(model: nn.Module, onnx_path: Path, batch: torch.Tensor) -> float:
    """Confere que o ONNX dá o mesmo resultado que o PyTorch. Devolve a maior diferença."""
    import onnxruntime as ort

    model = model.eval().cpu()
    with torch.no_grad():
        expected = model(batch).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = session.run(["logits"], {"image": batch.numpy()})[0]
    if not (expected.argmax(1) == got.argmax(1)).all():
        raise RuntimeError("ONNX e PyTorch discordam na classe prevista")
    return float(np.abs(expected - got).max())


def write_outputs(out: Path, *, model, classes, history, val, test, test_rows, config, data_info, onnx_diff, log) -> None:
    labels = {
        "classes": classes,
        "image_size": IMAGE_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "input": "image (N, 3, 224, 224), RGB, valores 0-1 normalizados com mean/std",
        "output": "logits (N, n_classes); aplicar softmax para obter a confiança",
    }
    (out / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (out / "test_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "true_class", "predicted_class", "confidence", "correct"])
        writer.writeheader()
        writer.writerows(test_rows)

    with (out / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["real\\previsto", *classes])
        for name, row in zip(classes, test["confusion_matrix"], strict=True):
            writer.writerow([name, *row])

    metrics = {
        "model_version": config["model_version"],
        "trained_at": config["trained_at"],
        "config": {k: v for k, v in config.items() if k not in {"model_version", "trained_at"}},
        "data": data_info,
        "history": history,
        "validation": {k: v for k, v in val.items() if k != "confusion_matrix"},
        "test": test,
        "onnx_max_abs_diff": onnx_diff,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "model_card.md").write_text(model_card(metrics, classes), encoding="utf-8")
    log(f"[saida] artefatos gravados em {out}")


def model_card(m: dict, classes: list[str]) -> str:
    t = m["test"]
    rows = "\n".join(
        f"| {c} | {t['per_class'][c]['support']} | {t['per_class'][c]['precision']:.3f} | "
        f"{t['per_class'][c]['recall']:.3f} | {t['per_class'][c]['f1']:.3f} |"
        for c in classes
    )
    confusions = "\n".join(f"- {c['real']} → {c['previsto']}: {c['quantidade']}" for c in t["top_confusions"]) or "- nenhuma"
    cfg, data = m["config"], m["data"]
    return f"""# Model card — {m['model_version']}

Classificador de resíduos do EcoSort (10 classes), arquitetura `{cfg['arch']}`.
Pesos iniciais: {'ImageNet (transfer learning)' if cfg['pretrained'] else 'ALEATÓRIOS — execução de teste, não usar'}.

## Uso previsto
Classificar fotos de resíduos no pipeline EcoSort e decidir, com base na confiança,
entre aceite automático e revisão humana. Não é um sistema de segurança: previsões
de baixa confiança devem ir para revisão.

## Dados
- Dataset: `sumn2u/garbage-classification-v2` (Kaggle, licença MIT), imagens padronizadas em 384×384.
- Split por hash do conteúdo (`ml/split_manifest.csv`, sha256 `{data['manifest_sha256'][:12]}…`):
  {data['n_train']} treino, {data['n_val']} validação, {data['n_test']} teste.
- Pesos por classe na perda (1/√frequência) para compensar o desbalanceamento.

## Resultado no teste (usado uma única vez)
- Acurácia: **{t['accuracy']:.3f}**
- F1 macro: **{t['macro_f1']:.3f}**
- ECE (calibração; 0 = perfeita): **{t['ece']:.3f}**

| Classe | Imagens | Precisão | Recall | F1 |
|---|---|---|---|---|
{rows}

Confusões mais frequentes (real → previsto):
{confusions}

## Limitações
- As fotos do dataset não são de uma esteira de verdade: fundo, luz e enquadramento
  são diferentes do que uma câmera industrial veria. O desempenho real tende a ser menor.
- Só duplicatas exatas foram removidas; quase-duplicatas podem inflar um pouco as métricas.
- Um objeto por foto. Misturas e objetos parcialmente visíveis não estão representados.

## Reprodução
- Código: `ml/training/train.py`; notebook: `notebooks/treino_kaggle.ipynb`.
- Época escolhida pelo melhor F1 macro na validação; semente {cfg['seed']}.
- Ambiente: PyTorch {cfg['torch']}, torchvision {cfg['torchvision']}, dispositivo {cfg['device']}.
- ONNX conferido contra o PyTorch (maior diferença nos logits: {m['onnx_max_abs_diff']:.2e}).
"""


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="pasta onde procurar o dataset (ex.: /kaggle/input)")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "ml" / "split_manifest.csv")
    parser.add_argument("--seed-csv", type=Path, default=REPO_ROOT / "dbt" / "seeds" / "classes_residuos.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "mobilenet_v3_large"])
    parser.add_argument("--epochs-head", type=int, default=3)
    parser.add_argument("--epochs-finetune", type=int, default=12)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="pesos aleatórios (só para testes rápidos)")
    parser.add_argument("--limit-per-split", type=int, default=0, help="usa só N imagens por split (só para testes)")
    args = parser.parse_args(argv)

    def log(msg: str) -> None:
        print(msg, flush=True)

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"[ambiente] dispositivo: {device} | torch {torch.__version__} | torchvision {torchvision.__version__}")

    args.classes = D.read_classes(args.seed_csv)
    samples = D.read_samples(args.manifest, args.classes)
    splits = D.by_split(samples)
    if args.limit_per_split:
        splits = {k: v[: args.limit_per_split] for k, v in splits.items()}
    root = D.find_dataset_root(args.data_root, splits["train"][0].image_path)
    log(f"[dados] raiz do dataset: {root} | " + " | ".join(f"{k}: {len(v)}" for k, v in splits.items()))

    counts = D.class_counts(splits["train"], len(args.classes))
    weights = D.class_weights(counts)
    log(f"[dados] imagens de treino por classe: {dict(zip(args.classes, counts, strict=True))}")

    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": device.type == "cuda"}
    datasets = {k: ImageDataset(v, root, build_transforms(train=(k == "train"))) for k, v in splits.items()}
    loaders = {k: DataLoader(ds, shuffle=(k == "train"), **loader_kwargs) for k, ds in datasets.items()}

    model = build_model(args.arch, len(args.classes), pretrained=not args.no_pretrained).to(device)
    started = time.time()
    model, history = fit(model, loaders, weights, args, device, log)
    training_minutes = round((time.time() - started) / 60, 1)

    y_true, y_pred, conf, _ = predict(model, loaders["val"], device)
    val = M.summarize(y_true, y_pred, conf, args.classes)
    y_true, y_pred, conf, idx = predict(model, loaders["test"], device)
    test = M.summarize(y_true, y_pred, conf, args.classes)
    log(f"[teste] acurácia {test['accuracy']:.4f} | F1 macro {test['macro_f1']:.4f} | ECE {test['ece']:.4f}")

    test_rows = [
        {
            "image_path": splits["test"][i].image_path,
            "true_class": args.classes[t],
            "predicted_class": args.classes[p],
            "confidence": round(c, 6),
            "correct": t == p,
        }
        for i, t, p, c in zip(idx, y_true, y_pred, conf, strict=True)
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(UTC)
    model_version = f"ecosort-{args.arch}-{trained_at:%Y%m%d}"
    onnx_path = args.out / "ecosort_classifier.onnx"
    export_onnx(model, onnx_path)
    sample_batch = torch.stack([datasets["val"][i][0] for i in range(min(8, len(datasets["val"])))])
    onnx_diff = verify_onnx(model, onnx_path, sample_batch)
    log(f"[onnx] exportado e conferido ({onnx_path.stat().st_size / 1e6:.1f} MB, maior diferença {onnx_diff:.2e})")

    config = {
        "model_version": model_version,
        "trained_at": trained_at.isoformat(),
        "arch": args.arch,
        "pretrained": not args.no_pretrained,
        "epochs_head": args.epochs_head,
        "epochs_finetune": args.epochs_finetune,
        "lr_head": args.lr_head,
        "lr_finetune": args.lr_finetune,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "python": platform.python_version(),
        "training_minutes": training_minutes,
    }
    data_info = {
        "manifest_sha256": file_sha256(args.manifest),
        "n_train": len(splits["train"]),
        "n_val": len(splits["val"]),
        "n_test": len(splits["test"]),
        "train_class_counts": dict(zip(args.classes, counts, strict=True)),
        "class_weights": dict(zip(args.classes, [round(w, 4) for w in weights], strict=True)),
    }
    write_outputs(
        args.out, model=model, classes=args.classes, history=history, val=val, test=test,
        test_rows=test_rows, config=config, data_info=data_info, onnx_diff=onnx_diff, log=log,
    )
    return {"test": test, "model_version": model_version}


if __name__ == "__main__":
    main()
