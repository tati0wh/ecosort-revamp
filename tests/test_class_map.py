"""Regras de negócio das classes de resíduo (src/ecosort/class_map.py)."""

from __future__ import annotations

import pytest

from ecosort.class_map import (
    EXPECTED_CLASSES,
    NON_RECYCLABLE_CLASSES,
    RECYCLABLE_CLASSES,
    display_class,
    expected_display_classes,
    is_recyclable,
    normalize_class,
)

# As 10 pastas do dataset sumn2u/garbage-classification-v2.
DATASET_FOLDERS = {
    "battery", "biological", "cardboard", "clothes", "glass",
    "metal", "paper", "plastic", "shoes", "trash",
}


def test_classes_esperadas_batem_com_as_pastas_do_dataset():
    assert EXPECTED_CLASSES == DATASET_FOLDERS


def test_reciclaveis_e_nao_reciclaveis_nao_se_sobrepoem():
    assert RECYCLABLE_CLASSES.isdisjoint(NON_RECYCLABLE_CLASSES)
    assert RECYCLABLE_CLASSES | NON_RECYCLABLE_CLASSES == EXPECTED_CLASSES


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ("Plastic", "plastic"),
        ("  GLASS  ", "glass"),
        ("organic", "biological"),
        ("batteries", "battery"),
        ("garbage", "trash"),
        ("shoe", "shoes"),
        ("clothing", "clothes"),
        ("white-glass", "white_glass"),  # fora do mapa: só padroniza o texto
        (None, "unknown"),
    ],
)
def test_normalize_class(entrada, esperado):
    assert normalize_class(entrada) == esperado


@pytest.mark.parametrize("classe", sorted(RECYCLABLE_CLASSES))
def test_classes_reciclaveis(classe):
    assert is_recyclable(classe) is True
    assert is_recyclable(classe.upper()) is True


@pytest.mark.parametrize("classe", sorted(NON_RECYCLABLE_CLASSES))
def test_classes_nao_reciclaveis(classe):
    assert is_recyclable(classe) is False


def test_classe_desconhecida_nao_e_reciclavel():
    assert is_recyclable("isopor") is False
    assert is_recyclable(None) is False


def test_display_class():
    assert display_class("batteries") == "Battery"
    assert display_class("organic") == "Biological"
    assert display_class("isopor") == "Isopor"
    assert display_class(None) == "Unknown"


def test_expected_display_classes_tem_as_10_classes_ordenadas():
    labels = expected_display_classes()
    assert len(labels) == 10
    assert labels[0] == "Battery"
    assert labels[-1] == "Trash"
