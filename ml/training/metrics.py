"""Métricas de avaliação do classificador. Python puro (testável sem numpy/torch).

Por que não só acurácia: com classes desbalanceadas, um modelo pode acertar
muito as classes grandes e errar as pequenas, e a média esconde isso. Por
isso olhamos precisão e recall de cada classe, o F1 macro (média simples do
F1 das classes, cada uma com o mesmo peso) e a matriz de confusão.

E por que calibração: no pipeline, a confiança decide se a previsão é aceita
automaticamente ou vai para revisão humana (etapa 7). Isso só funciona se
"confiança 0,9" significar acertar ~90% das vezes. O ECE mede essa distância.
"""

from __future__ import annotations


def confusion_matrix(y_true: list[int], y_pred: list[int], n_classes: int) -> list[list[int]]:
    """matriz[i][j] = quantas imagens da classe real i foram previstas como j."""
    matrix = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred, strict=True):
        matrix[t][p] += 1
    return matrix


def per_class_metrics(matrix: list[list[int]], classes: list[str]) -> dict[str, dict]:
    n = len(classes)
    result = {}
    for i, name in enumerate(classes):
        tp = matrix[i][i]
        predicted = sum(matrix[r][i] for r in range(n))  # tudo que o modelo chamou de i
        support = sum(matrix[i])  # tudo que realmente é i
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[name] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    return result


def accuracy(matrix: list[list[int]]) -> float:
    total = sum(sum(row) for row in matrix)
    return sum(matrix[i][i] for i in range(len(matrix))) / total if total else 0.0


def macro_f1(per_class: dict[str, dict]) -> float:
    return sum(m["f1"] for m in per_class.values()) / len(per_class)


def expected_calibration_error(confidences: list[float], correct: list[bool], n_bins: int = 10) -> float:
    """ECE: diferença média entre a confiança e a taxa real de acerto, por faixa.

    Divide as previsões em faixas de confiança (0-0,1, ..., 0,9-1). Em cada
    faixa compara a confiança média com a acurácia; a média ponderada dessas
    diferenças é o ECE. Zero = perfeitamente calibrado.
    """
    total = len(confidences)
    if total == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confidences) if (lo < c <= hi) or (b == 0 and c == 0)]
        if not idx:
            continue
        avg_conf = sum(confidences[i] for i in idx) / len(idx)
        acc = sum(correct[i] for i in idx) / len(idx)
        ece += len(idx) / total * abs(avg_conf - acc)
    return ece


def top_confusions(matrix: list[list[int]], classes: list[str], k: int = 5) -> list[dict]:
    """Os pares (real -> previsto) mais frequentes fora da diagonal."""
    pairs = [
        {"real": classes[i], "previsto": classes[j], "quantidade": matrix[i][j]}
        for i in range(len(classes))
        for j in range(len(classes))
        if i != j and matrix[i][j] > 0
    ]
    return sorted(pairs, key=lambda p: -p["quantidade"])[:k]


def summarize(y_true: list[int], y_pred: list[int], confidences: list[float], classes: list[str]) -> dict:
    matrix = confusion_matrix(y_true, y_pred, len(classes))
    per_class = per_class_metrics(matrix, classes)
    correct = [t == p for t, p in zip(y_true, y_pred, strict=True)]
    return {
        "n": len(y_true),
        "accuracy": accuracy(matrix),
        "macro_f1": macro_f1(per_class),
        "ece": expected_calibration_error(confidences, correct),
        "per_class": per_class,
        "top_confusions": top_confusions(matrix, classes),
        "confusion_matrix": matrix,
    }
