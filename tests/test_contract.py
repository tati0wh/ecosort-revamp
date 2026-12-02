"""Contrato de dados (src/ecosort/contract.py) e a seed de classes."""

from __future__ import annotations

import csv

from ecosort import class_map
from ecosort.contract import SILVER_COLUMNS, SOURCE_TYPES, image_id_from_path

DESTINOS = {"coleta_seletiva", "logistica_reversa", "compostagem", "reuso_doacao", "aterro"}


def test_image_id_e_o_mesmo_algoritmo_do_projeto_original():
    # Valor calculado com a função `_stable_image_id` do original: os ids das
    # imagens não mudaram com a refatoração.
    assert image_id_from_path("garbage-dataset/plastic/plastic_1.jpg") == "94f12351-004e-fc32-d215-d6d59507bfce"


def test_image_id_muda_com_o_caminho():
    assert image_id_from_path("a/plastic/1.jpg") != image_id_from_path("a/plastic/2.jpg")


def test_contrato_separa_verdade_de_previsao():
    for coluna in [
        "record_id", "image_id", "true_class", "split", "predicted_class", "confidence",
        "class_probabilities", "model_version", "is_correct",
    ]:
        assert coluna in SILVER_COLUMNS
    assert "class_label" not in SILVER_COLUMNS  # a coluna ambígua do original saiu
    assert SOURCE_TYPES == ("batch", "streaming")


def test_seed_tem_as_colunas_e_valores_esperados():
    with class_map.SEED_PATH.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert [r["classe"] for r in rows] == sorted(r["classe"] for r in rows)  # ordenada, fácil de revisar
    assert len(rows) == len({r["classe"] for r in rows}) == 10
    for row in rows:
        assert row["reciclavel"] in {"true", "false"}
        assert row["destino"] in DESTINOS


def test_reciclaveis_vao_para_coleta_seletiva():
    for classe in class_map.RECYCLABLE_CLASSES:
        assert class_map.destination(classe) == "coleta_seletiva"
    assert class_map.destination("batteries") == "logistica_reversa"
    assert class_map.destination("isopor") is None


def test_todo_alias_aponta_para_uma_classe_da_seed():
    assert set(class_map.ALIASES.values()) <= class_map.EXPECTED_CLASSES
