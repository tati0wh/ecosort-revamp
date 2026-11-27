"""Manifesto do dataset (src/ecosort/ml/manifest.py e prepare_dataset.py)."""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter

import pytest
from PIL import Image

from ecosort.ml import manifest as mf
from ecosort.ml.prepare_dataset import main as prepare_main


def _imagem_unica(path, seed):
    """Imagem com pixels aleatórios: conteúdo (e hash) diferente para cada seed."""
    rng = random.Random(seed)
    img = Image.new("RGB", (6, 6))
    img.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(36)])
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


@pytest.fixture
def dataset_com_problemas(tmp_path):
    root = tmp_path / "ds"
    base = root / "garbage-dataset"
    _imagem_unica(base / "plastic" / "p1.png", 1)
    _imagem_unica(base / "plastic" / "p2.png", 2)
    shutil.copy(base / "plastic" / "p1.png", base / "plastic" / "p1_copia.png")  # duplicata na mesma classe
    _imagem_unica(base / "glass" / "g1.png", 3)
    _imagem_unica(base / "metal" / "m1.png", 4)
    shutil.copy(base / "glass" / "g1.png", base / "metal" / "m_igual_a_g1.png")  # mesma foto, outra classe
    (base / "paper").mkdir(parents=True)
    _imagem_unica(base / "paper" / "ok.png", 5)
    (base / "paper" / "corrompida.jpg").write_bytes(b"isto nao e uma imagem")
    return root


def _por_caminho(manifest):
    return {e["image_path"].split("/", 1)[1]: e for e in manifest}


def test_status_de_cada_imagem(dataset_com_problemas):
    m = _por_caminho(mf.build_manifest(mf.scan_dataset(dataset_com_problemas)))

    assert m["plastic/p1.png"]["status"] == mf.STATUS_OK
    assert m["plastic/p1_copia.png"]["status"] == mf.STATUS_DUPLICADA
    assert m["plastic/p1_copia.png"]["duplicate_of"] == "garbage-dataset/plastic/p1.png"
    assert m["glass/g1.png"]["status"] == mf.STATUS_CONFLITO
    assert m["metal/m_igual_a_g1.png"]["status"] == mf.STATUS_CONFLITO
    assert m["paper/corrompida.jpg"]["status"] == mf.STATUS_ILEGIVEL
    assert m["paper/corrompida.jpg"]["width"] is None
    assert m["metal/m1.png"]["width"] == 6


def test_so_imagens_ok_recebem_split(dataset_com_problemas):
    for entry in mf.build_manifest(mf.scan_dataset(dataset_com_problemas)):
        if entry["status"] == mf.STATUS_OK:
            assert entry["split"] in {"train", "val", "test"}
        else:
            assert entry["split"] is None


def test_split_depende_so_do_conteudo():
    sha = "ab" * 32
    assert mf.assign_split(sha) == mf.assign_split(sha)
    assert mf.assign_split("00000000" + "0" * 56) == "train"  # bucket 0
    assert mf.assign_split(f"{84:08x}" + "0" * 56) == "val"  # bucket 84
    assert mf.assign_split(f"{85:08x}" + "0" * 56) == "test"  # bucket 85


def test_imagem_nova_nao_muda_o_split_das_antigas(tmp_path):
    root = tmp_path / "ds"
    for i in range(30):
        _imagem_unica(root / "plastic" / f"{i}.png", i)
    antes = {e["image_path"]: e["split"] for e in mf.build_manifest(mf.scan_dataset(root))}

    for i in range(30, 40):
        _imagem_unica(root / "plastic" / f"{i}.png", i)
    depois = {e["image_path"]: e["split"] for e in mf.build_manifest(mf.scan_dataset(root))}

    assert all(depois[path] == split for path, split in antes.items())


def test_proporcoes_proximas_de_70_15_15(tmp_path):
    root = tmp_path / "ds"
    for i in range(1000):
        _imagem_unica(root / "plastic" / f"{i}.png", i)

    report = mf.summarize(mf.build_manifest(mf.scan_dataset(root)))
    plastic = report["por_classe"]["plastic"]

    assert plastic["total"] == 1000
    assert abs(plastic["train_pct"] - 70) < 5
    assert abs(plastic["val_pct"] - 15) < 4
    assert abs(plastic["test_pct"] - 15) < 4


def test_csv_ida_e_volta_e_filtro_por_split(dataset_com_problemas, tmp_path):
    manifest = mf.build_manifest(mf.scan_dataset(dataset_com_problemas))
    csv_path = tmp_path / "manifest.csv"

    mf.write_manifest(manifest, csv_path)
    lido = mf.read_manifest(csv_path)

    assert [e["image_path"] for e in lido] == [e["image_path"] for e in manifest]
    assert list(lido[0]) == mf.MANIFEST_COLUMNS
    for split in ["train", "val", "test"]:
        esperado = {e["image_path"] for e in manifest if e["split"] == split}
        assert mf.paths_in_split(csv_path, split) == esperado


def test_cli_grava_manifesto_e_relatorio(dataset_com_problemas, tmp_path, capsys):
    out = tmp_path / "ml" / "split_manifest.csv"

    report = prepare_main(["--dataset-root", str(dataset_com_problemas), "--out", str(out)])

    assert out.exists()
    salvo = json.loads((tmp_path / "ml" / "split_report.json").read_text(encoding="utf-8"))
    assert salvo == report
    assert report["total_arquivos"] == 8
    assert report["por_status"] == {"duplicada": 1, "ilegivel": 1, "ok": 4, "rotulo_conflitante": 2}
    assert report["grupos_com_rotulo_conflitante"] == 1
    assert sum(report["por_split"].values()) == 4
    assert "gravado em" in capsys.readouterr().out


def test_cli_recusa_pasta_inexistente(tmp_path):
    with pytest.raises(SystemExit):
        prepare_main(["--dataset-root", str(tmp_path / "nao-existe"), "--out", str(tmp_path / "m.csv")])


def test_distribuicao_por_classe_no_relatorio(dataset_com_problemas):
    report = mf.summarize(mf.build_manifest(mf.scan_dataset(dataset_com_problemas)))

    assert set(report["por_classe"]) == {"plastic", "glass", "metal", "paper"}
    assert report["por_classe"]["glass"]["total"] == 0  # a única imagem tinha rótulo conflitante
    assert Counter(report["por_status"]).total() == report["total_arquivos"]
