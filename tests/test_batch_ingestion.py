"""Ingestão batch (src/ecosort/ingestion/batch_ingestion.py): planejamento e cópia idempotente."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

from ecosort.contract import image_id_from_path
from ecosort.ingestion import batch_ingestion as bi

T1 = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)
T2 = datetime(2026, 11, 27, 10, 0, tzinfo=UTC)


def _dataset(root, make_image):
    make_image(root / "garbage-dataset" / "plastic" / "p1.jpg")
    make_image(root / "garbage-dataset" / "plastic" / "p2.jpg")
    make_image(root / "garbage-dataset" / "batteries" / "b1.png")
    return root


def test_plano_tem_uma_linha_por_imagem_no_contrato(settings, tmp_path, make_image):
    root = _dataset(tmp_path / "ds", make_image)

    planned = bi.plan_batch(root, settings, "batch_1", T1)
    records = [p.record for p in planned]

    assert len(records) == 3
    battery = next(r for r in records if r["true_class"] == "battery")
    assert battery["image_path"] == "garbage-dataset/batteries/b1.png"
    assert battery["record_id"] == battery["image_id"] == image_id_from_path("garbage-dataset/batteries/b1.png")
    assert battery["source_type"] == "batch"
    assert battery["batch_id"] == "batch_1"
    assert battery["ingestion_timestamp"] == T1.isoformat()


def test_batch_nao_inventa_previsao(settings, tmp_path, make_image):
    # O original gravava confiança 1.0 sem nenhum modelo. Agora fica vazio.
    root = _dataset(tmp_path / "ds", make_image)

    for p in bi.plan_batch(root, settings, "batch_1", T1):
        assert p.record["predicted_class"] is None
        assert p.record["confidence"] is None
        assert p.record["model_version"] is None


def test_ids_e_caminhos_nao_dependem_da_execucao(settings, tmp_path, make_image):
    root = _dataset(tmp_path / "ds", make_image)

    a = bi.plan_batch(root, settings, "batch_1", T1)
    b = bi.plan_batch(root, settings, "batch_2", T2)

    assert [p.record["record_id"] for p in a] == [p.record["record_id"] for p in b]
    assert [p.bronze_copy for p in a] == [p.bronze_copy for p in b]
    assert "batch_" not in a[0].bronze_copy.as_posix()  # a pasta da imagem não leva o batch_id


def test_copia_de_imagens_e_idempotente(settings, tmp_path, make_image):
    root = _dataset(tmp_path / "ds", make_image)

    primeira = bi.copy_new_images(bi.plan_batch(root, settings, "batch_1", T1))
    segunda = bi.copy_new_images(bi.plan_batch(root, settings, "batch_2", T2))

    assert len(primeira) == 3
    assert segunda == []  # nada novo para copiar nem reenviar
    assert all(p.exists() for p in primeira)
    assert sum(1 for f in (settings.bronze_dir / "images").rglob("*") if f.is_file()) == 3


def test_imagem_nova_no_dataset_e_a_unica_copiada(settings, tmp_path, make_image):
    root = _dataset(tmp_path / "ds", make_image)
    bi.copy_new_images(bi.plan_batch(root, settings, "batch_1", T1))

    make_image(root / "garbage-dataset" / "plastic" / "p3.jpg")
    novas = bi.copy_new_images(bi.plan_batch(root, settings, "batch_2", T2))

    assert [p.parent.name for p in novas] == ["plastic"]


def test_limite_por_classe(settings, tmp_path, make_image):
    root = _dataset(tmp_path / "ds", make_image)
    limitado = replace(settings, max_images_per_class=1)

    planned = bi.plan_batch(root, limitado, "batch_1", T1)

    assert sorted(p.record["true_class"] for p in planned) == ["battery", "plastic"]


def test_split_vem_do_manifesto(settings, tmp_path, make_image):
    root = _dataset(tmp_path / "ds", make_image)
    splits = {"garbage-dataset/plastic/p1.jpg": "train", "garbage-dataset/batteries/b1.png": "test"}

    records = {p.record["image_path"]: p.record for p in bi.plan_batch(root, settings, "batch_1", T1, splits)}

    assert records["garbage-dataset/plastic/p1.jpg"]["split"] == "train"
    assert records["garbage-dataset/batteries/b1.png"]["split"] == "test"
    assert records["garbage-dataset/plastic/p2.jpg"]["split"] is None  # fora do manifesto


def test_load_splits_le_o_manifesto(settings, tmp_path):
    from dataclasses import replace

    manifesto = tmp_path / "m.csv"
    manifesto.write_text(
        "image_path,image_id,true_class,content_sha256,width,height,status,split,duplicate_of\n"
        "a/1.jpg,i1,plastic,h1,8,8,ok,val,\n"
        "a/2.jpg,i2,plastic,h1,8,8,duplicada,,a/1.jpg\n",
        encoding="utf-8",
    )

    assert bi.load_splits(replace(settings, split_manifest_path=manifesto)) == {"a/1.jpg": "val"}
    assert bi.load_splits(replace(settings, split_manifest_path=tmp_path / "nao-existe.csv")) == {}
