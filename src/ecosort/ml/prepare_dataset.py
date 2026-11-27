"""Gera o manifesto do dataset (ml/split_manifest.csv) e o relatório.

Uso, no Windows, com o venv ativado e o dataset já baixado pelo pipeline:

    $env:PYTHONPATH = "src"
    python -m ecosort.ml.prepare_dataset --dataset-root data\\raw\\garbage-classification-v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecosort.config import DEFAULT_SPLIT_MANIFEST
from ecosort.ml.manifest import build_manifest, scan_dataset, summarize, write_manifest


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, required=True, help="pasta onde o dataset foi descompactado")
    parser.add_argument("--out", type=Path, default=DEFAULT_SPLIT_MANIFEST, help="CSV do manifesto")
    parser.add_argument("--report", type=Path, default=None, help="JSON do relatório (padrão: ao lado do CSV)")
    args = parser.parse_args(argv)

    if not args.dataset_root.is_dir():
        raise SystemExit(f"Pasta do dataset não encontrada: {args.dataset_root}")

    print(f"[manifesto] Lendo imagens de {args.dataset_root} (calcula o hash de cada arquivo)...")
    manifest = build_manifest(scan_dataset(args.dataset_root))
    report = summarize(manifest)

    write_manifest(manifest, args.out)
    report_path = args.report or args.out.with_name("split_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[manifesto] {report['total_arquivos']} arquivos | status: {report['por_status']}")
    print(f"[manifesto] splits: {report['por_split']}")
    print(f"[manifesto] grupos com rótulo conflitante: {report['grupos_com_rotulo_conflitante']}")
    print(f"[manifesto] gravado em {args.out} e {report_path}")
    return report


if __name__ == "__main__":
    main()
