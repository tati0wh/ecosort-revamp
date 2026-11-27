# Model card — ecosort-efficientnet_b0-20261127

Classificador de resíduos do EcoSort (10 classes), arquitetura `efficientnet_b0`.
Pesos iniciais: ImageNet (transfer learning).

## Uso previsto
Classificar fotos de resíduos no pipeline EcoSort e decidir, com base na confiança,
entre aceite automático e revisão humana. Não é um sistema de segurança: previsões
de baixa confiança devem ir para revisão.

## Dados
- Dataset: `sumn2u/garbage-classification-v2` (Kaggle, licença MIT), imagens padronizadas em 384×384.
- Split por hash do conteúdo (`ml/split_manifest.csv`, sha256 `b7220249e1f7…`):
  8524 treino, 1871 validação, 1864 teste.
- Pesos por classe na perda (1/√frequência) para compensar o desbalanceamento.

## Resultado no teste (usado uma única vez)
- Acurácia: **0.959**
- F1 macro: **0.949**
- ECE (calibração; 0 = perfeita): **0.055**

| Classe | Imagens | Precisão | Recall | F1 |
|---|---|---|---|---|
| battery | 133 | 0.985 | 0.977 | 0.981 |
| biological | 97 | 0.960 | 0.990 | 0.975 |
| cardboard | 201 | 0.946 | 0.955 | 0.950 |
| clothes | 292 | 1.000 | 0.979 | 0.990 |
| glass | 263 | 0.966 | 0.966 | 0.966 |
| metal | 132 | 0.899 | 0.947 | 0.923 |
| paper | 206 | 0.955 | 0.917 | 0.936 |
| plastic | 249 | 0.967 | 0.944 | 0.955 |
| shoes | 228 | 0.987 | 0.991 | 0.989 |
| trash | 63 | 0.775 | 0.873 | 0.821 |

Confusões mais frequentes (real → previsto):
- paper → trash: 9
- plastic → glass: 9
- cardboard → paper: 5
- glass → metal: 4
- paper → cardboard: 4

## Limitações
- As fotos do dataset não são de uma esteira de verdade: fundo, luz e enquadramento
  são diferentes do que uma câmera industrial veria. O desempenho real tende a ser menor.
- Só duplicatas exatas foram removidas; quase-duplicatas podem inflar um pouco as métricas.
- Um objeto por foto. Misturas e objetos parcialmente visíveis não estão representados.

## Reprodução
- Código: `ml/training/train.py`; notebook: `notebooks/treino_kaggle.ipynb`.
- Época escolhida pelo melhor F1 macro na validação; semente 42.
- Ambiente: PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, dispositivo Tesla T4.
- ONNX conferido contra o PyTorch (maior diferença nos logits: 8.82e-06).
