"""Gera tests/fixtures/classificador_minusculo.onnx (rodar só se precisar recriar).

Um "classificador" de brinquedo com a mesma interface do modelo real
(entrada `image` [N, 3, 224, 224], saída `logits` [N, 10]), para os testes
não dependerem do download do modelo de verdade. Ele tira a média de cada
canal (R, G, B) e combina com uma matriz fixa: imagens avermelhadas viram
"battery" (classe 0), esverdeadas "biological" (1) e azuladas "cardboard" (2).

Requer o pacote `onnx` (não faz parte das dependências do projeto):
    pip install onnx && python tests/fixtures/gerar_modelo_minusculo.py
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

weights = np.zeros((3, 10), dtype=np.float32)
weights[0, 0] = weights[1, 1] = weights[2, 2] = 10.0  # R->0, G->1, B->2

graph = helper.make_graph(
    nodes=[
        helper.make_node("ReduceMean", ["image"], ["media"], axes=[2, 3], keepdims=0),
        helper.make_node("MatMul", ["media", "pesos"], ["logits"]),
    ],
    name="classificador_minusculo",
    inputs=[helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 3, 224, 224])],
    outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 10])],
    initializer=[numpy_helper.from_array(weights, name="pesos")],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="ecosort-testes")
model.ir_version = 8
onnx.checker.check_model(model)
out = Path(__file__).with_name("classificador_minusculo.onnx")
onnx.save(model, out)
print(f"gravado {out} ({out.stat().st_size} bytes)")
