"""Partes puras do treino (ml/training/data.py e metrics.py): sem torch."""

from __future__ import annotations

import pytest
from ml.training import data as D
from ml.training import metrics as M

from ecosort import class_map

CLASSES = ["a", "b", "c"]
MANIFEST_HEADER = "image_path,image_id,true_class,content_sha256,width,height,status,split,duplicate_of\n"


def test_ordem_das_classes_vem_da_seed():
    classes = D.read_classes(class_map.SEED_PATH)
    assert classes == sorted(class_map.EXPECTED_CLASSES)


def test_read_samples_usa_so_imagens_ok_com_split(tmp_path):
    manifest = tmp_path / "m.csv"
    manifest.write_text(
        MANIFEST_HEADER
        + "x/a/1.jpg,i1,a,h1,8,8,ok,train,\n"
        + "x/b/2.jpg,i2,b,h2,8,8,ok,test,\n"
        + "x/a/3.jpg,i3,a,h1,8,8,duplicada,,x/a/1.jpg\n"
        + "x/c/4.jpg,i4,c,,,,ilegivel,,\n",
        encoding="utf-8",
    )

    samples = D.read_samples(manifest, CLASSES)

    assert [(s.image_path, s.label, s.split) for s in samples] == [("x/a/1.jpg", 0, "train"), ("x/b/2.jpg", 1, "test")]


def test_read_samples_recusa_classe_fora_da_seed(tmp_path):
    manifest = tmp_path / "m.csv"
    manifest.write_text(MANIFEST_HEADER + "x/z/1.jpg,i1,isopor,h1,8,8,ok,train,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="isopor"):
        D.read_samples(manifest, CLASSES)


def test_find_dataset_root_acha_pasta_aninhada(tmp_path):
    # Como no Kaggle: /kaggle/input/<algo>/<dataset>/standardized_384/...
    image = tmp_path / "datasets" / "sumn2u" / "garbage" / "standardized_384" / "glass" / "g.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"x")

    root = D.find_dataset_root(tmp_path, "standardized_384/glass/g.jpg")

    assert root == tmp_path / "datasets" / "sumn2u" / "garbage"


def test_find_dataset_root_falha_com_mensagem_clara(tmp_path):
    with pytest.raises(FileNotFoundError, match="standardized_384"):
        D.find_dataset_root(tmp_path, "standardized_384/glass/g.jpg")


def test_pesos_compensam_classes_pequenas():
    weights = D.class_weights([400, 100, 1600])

    assert sum(weights) / len(weights) == pytest.approx(1.0)
    assert weights[1] > weights[0] > weights[2]  # a menor classe pesa mais
    assert weights[1] / weights[2] == pytest.approx(4.0)  # raiz de 16: compensa sem exagerar


def test_pesos_recusam_classe_sem_imagens():
    with pytest.raises(ValueError):
        D.class_weights([10, 0, 5])


def test_matriz_e_metricas_por_classe():
    y_true = [0, 0, 0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 0, 1, 1, 1, 2, 0]

    matrix = M.confusion_matrix(y_true, y_pred, 3)
    per_class = M.per_class_metrics(matrix, CLASSES)

    assert matrix == [[3, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert per_class["a"]["precision"] == pytest.approx(3 / 4)  # previu "a" 4 vezes, acertou 3
    assert per_class["a"]["recall"] == pytest.approx(3 / 4)  # havia 4 "a", achou 3
    assert per_class["b"]["precision"] == pytest.approx(2 / 3)
    assert per_class["b"]["recall"] == pytest.approx(1.0)
    assert per_class["c"]["recall"] == pytest.approx(1 / 2)
    assert per_class["c"]["support"] == 2
    assert M.accuracy(matrix) == pytest.approx(6 / 8)


def test_f1_macro_da_o_mesmo_peso_a_cada_classe():
    # 98 acertos na classe grande e 0 na pequena: acurácia alta, F1 macro baixo.
    y_true = [0] * 98 + [1] * 2
    y_pred = [0] * 100

    summary = M.summarize(y_true, y_pred, [0.9] * 100, ["grande", "pequena"])

    assert summary["accuracy"] == pytest.approx(0.98)
    assert summary["macro_f1"] < 0.5


def test_ece_zero_quando_confianca_bate_com_acerto():
    confidences = [0.75] * 4
    correct = [True, True, True, False]  # 75% de acerto com 75% de confiança
    assert M.expected_calibration_error(confidences, correct) == pytest.approx(0.0)


def test_ece_mede_excesso_de_confianca():
    confidences = [0.95] * 10
    correct = [True] * 5 + [False] * 5  # diz 95%, acerta 50%
    assert M.expected_calibration_error(confidences, correct) == pytest.approx(0.45)


def test_top_confusions_ordena_os_erros_mais_comuns():
    matrix = [[5, 2, 0], [7, 1, 1], [0, 0, 3]]

    top = M.top_confusions(matrix, CLASSES, k=2)

    assert top == [{"real": "b", "previsto": "a", "quantidade": 7}, {"real": "a", "previsto": "b", "quantidade": 2}]
