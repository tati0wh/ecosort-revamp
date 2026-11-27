"""Manifesto do dataset: qualidade das imagens e divisão treino/validação/teste.

Por que isto é engenharia de dados, e não só "ML":
- Um modelo avaliado com imagens que ele viu no treino parece melhor do que
  é (vazamento de dados). Imagens duplicadas no dataset são o caminho mais
  comum para isso: a mesma foto cai no treino e no teste.
- Uma mesma imagem com rótulos diferentes (em duas pastas) ensina o modelo
  errado e deixa a métrica sem sentido.
- Arquivos corrompidos quebram o treino no meio.

O manifesto resolve os três antes do treino e registra a decisão de cada
imagem, para a divisão ser auditável e reproduzível (o CSV é versionado no Git).

Divisão por hash do conteúdo: o split de uma imagem depende só dos bytes
dela (`sha256`). Consequências:
- é determinística: rodar de novo gera exatamente a mesma divisão;
- é estável: incluir imagens novas no dataset não muda o split das antigas;
- cópias idênticas têm o mesmo hash, então nunca ficam em splits diferentes.
O preço é que as proporções por classe são aproximadas (não exatamente
70/15/15), o que é conferido no relatório.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ecosort.contract import image_id_from_path
from ecosort.dataset import IMAGE_SUFFIXES, find_class_directories

# Percentuais acumulados: 0-69 treino, 70-84 validação, 85-99 teste.
SPLITS = (("train", 70), ("val", 85), ("test", 100))

STATUS_OK = "ok"
STATUS_DUPLICADA = "duplicada"  # cópia de outra imagem da mesma classe (descartada)
STATUS_CONFLITO = "rotulo_conflitante"  # mesmo conteúdo em classes diferentes (todas descartadas)
STATUS_ILEGIVEL = "ilegivel"  # arquivo que o Pillow não consegue abrir

MANIFEST_COLUMNS = [
    "image_path", "image_id", "true_class", "content_sha256", "width", "height", "status", "split", "duplicate_of",
]


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_size(path: Path) -> tuple[int, int] | None:
    """Largura e altura, ou None se o arquivo não for uma imagem válida."""
    try:
        with Image.open(path) as img:
            img.verify()  # confere a integridade sem decodificar tudo
        with Image.open(path) as img:  # verify() invalida o objeto; reabre para ler o tamanho
            return img.size
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return None


def assign_split(sha256: str) -> str:
    bucket = int(sha256[:8], 16) % 100
    for name, upper in SPLITS:
        if bucket < upper:
            return name
    raise AssertionError("inalcançável")


def scan_dataset(dataset_root: Path) -> list[dict]:
    """Uma linha por arquivo de imagem: classe, hash do conteúdo e tamanho."""
    rows = []
    for true_class, class_dir in sorted(find_class_directories(dataset_root).items()):
        for path in sorted(p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES):
            rel_path = path.relative_to(dataset_root).as_posix()
            size = image_size(path)
            rows.append(
                {
                    "image_path": rel_path,
                    "image_id": image_id_from_path(rel_path),
                    "true_class": true_class,
                    "content_sha256": file_sha256(path),
                    "width": size[0] if size else None,
                    "height": size[1] if size else None,
                    "readable": size is not None,
                }
            )
    return rows


def build_manifest(scanned: list[dict]) -> list[dict]:
    """Decide o status e o split de cada imagem."""
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for row in scanned:
        if row["readable"]:
            by_hash[row["content_sha256"]].append(row)

    manifest = []
    for row in scanned:
        entry = {k: row[k] for k in MANIFEST_COLUMNS if k in row}
        entry.update(status=STATUS_OK, split=None, duplicate_of=None)

        if not row["readable"]:
            entry["status"] = STATUS_ILEGIVEL
        else:
            group = by_hash[row["content_sha256"]]
            if len({r["true_class"] for r in group}) > 1:
                entry["status"] = STATUS_CONFLITO
            else:
                keeper = min(r["image_path"] for r in group)  # regra fixa: fica o menor caminho
                if row["image_path"] != keeper:
                    entry["status"] = STATUS_DUPLICADA
                    entry["duplicate_of"] = keeper
                else:
                    entry["split"] = assign_split(row["content_sha256"])
        manifest.append(entry)
    return sorted(manifest, key=lambda e: e["image_path"])


def summarize(manifest: list[dict]) -> dict:
    status = Counter(e["status"] for e in manifest)
    splits = Counter(e["split"] for e in manifest if e["split"])
    per_class: dict[str, dict] = {}
    for true_class in sorted({e["true_class"] for e in manifest}):
        usable = [e for e in manifest if e["true_class"] == true_class and e["split"]]
        counts = Counter(e["split"] for e in usable)
        per_class[true_class] = {
            "total": len(usable),
            **{name: counts.get(name, 0) for name, _ in SPLITS},
            **{f"{name}_pct": round(100 * counts.get(name, 0) / len(usable), 1) if usable else 0.0 for name, _ in SPLITS},
        }
    conflicts = sorted({e["content_sha256"] for e in manifest if e["status"] == STATUS_CONFLITO})
    return {
        "total_arquivos": len(manifest),
        "por_status": dict(sorted(status.items())),
        "por_split": {name: splits.get(name, 0) for name, _ in SPLITS},
        "por_classe": per_class,
        "grupos_com_rotulo_conflitante": len(conflicts),
    }


def write_manifest(manifest: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for entry in manifest:
            writer.writerow({k: ("" if entry.get(k) is None else entry[k]) for k in MANIFEST_COLUMNS})


def read_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return [{k: (v or None) for k, v in row.items()} for row in csv.DictReader(f)]


def paths_in_split(path: Path, split: str) -> set[str]:
    """Caminhos (relativos ao dataset) das imagens de um split."""
    return {e["image_path"] for e in read_manifest(path) if e["split"] == split}
