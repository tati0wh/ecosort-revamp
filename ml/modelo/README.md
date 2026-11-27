# ml/modelo/ — modelo v1

Artefatos do treino da etapa 5 (`ecosort-efficientnet_b0-20261127`), gerados pelo
`notebooks/treino_kaggle.ipynb` numa GPU Tesla T4 do Kaggle.

| Arquivo | O que é |
|---|---|
| `model_card.md` | Resumo: dados, resultado no teste, limitações e como reproduzir |
| `metrics.json` | Tudo em formato de máquina: configuração, histórico por época, validação, teste |
| `labels.json` | Ordem das classes na saída do modelo e o pré-processamento esperado |
| `test_predictions.csv` | Uma linha por imagem de teste: classe real, prevista, confiança, acerto |
| `confusion_matrix.csv` / `.png` | Matriz de confusão no teste |

## O arquivo do modelo (ONNX) não fica no Git

`ecosort_classifier.onnx` (16,6 MB) é publicado como anexo do GitHub Release
[`modelo-v1`](https://github.com/tati0wh/ecosort-revamp/releases/tag/modelo-v1).
Binários grandes no Git incham o histórico para sempre: cada novo treino somaria
mais 16 MB a todo clone do repositório. O Release guarda o binário fora do histórico,
com um link fixo para download.

- Download: `https://github.com/tati0wh/ecosort-revamp/releases/download/modelo-v1/ecosort_classifier.onnx`
- SHA-256: `3d82fe83ef119e9a6724848c23bb012bae066fca1d5c64148cf5264df6855e01`

O hash permite conferir que o arquivo baixado é exatamente o que foi avaliado
(o pipeline vai checar isso na etapa 6).
