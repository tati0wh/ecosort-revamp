# ml/

Arquivos versionados da preparação de dados para o modelo de visão computacional.

| Arquivo | O que é |
|---|---|
| `split_manifest.csv` | Uma linha por imagem do dataset: classe, hash SHA-256 do conteúdo, tamanho, status (`ok`, `duplicada`, `rotulo_conflitante`, `ilegivel`) e split (`train`, `val`, `test`). |
| `split_report.json` | Resumo: contagens por status, por split e por classe. |

Os dois são gerados por:

```powershell
$env:PYTHONPATH = "src"
python -m ecosort.ml.prepare_dataset --dataset-root data\raw\garbage-classification-v2
```

O split é versionado para o treino (etapa 5) e o pipeline (câmeras só com imagens
de teste) usarem exatamente a mesma divisão, e para qualquer mudança nela aparecer
num diff do Git.

## Treino do modelo (etapa 5)

O código está em `ml/training/` e roda no **Kaggle Notebooks com GPU** pelo notebook
`notebooks/treino_kaggle.ipynb`, que só clona o repositório e chama:

```bash
python -m ml.training.train --data-root /kaggle/input --out /kaggle/working/modelo
```

| Arquivo | Papel |
|---|---|
| `training/data.py` | Lê o manifesto e a seed de classes; calcula os pesos por classe (Python puro) |
| `training/metrics.py` | Matriz de confusão, precisão/recall/F1 por classe, F1 macro, calibração (ECE) (Python puro) |
| `training/train.py` | Transfer learning com PyTorch, avaliação no teste e exportação para ONNX |

Saídas (pasta `modelo/`): `ecosort_classifier.onnx` (vai para um GitHub Release, não para o Git),
`labels.json` (ordem das classes e pré-processamento), `metrics.json`, `model_card.md`,
`test_predictions.csv` (uma linha por imagem de teste) e a matriz de confusão (CSV e PNG).
