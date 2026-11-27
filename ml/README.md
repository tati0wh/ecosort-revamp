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
