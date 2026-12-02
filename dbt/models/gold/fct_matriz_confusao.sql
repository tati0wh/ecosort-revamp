-- Matriz de confusão no conjunto de teste: quantas vezes cada classe real
-- foi prevista como cada classe. A diagonal são os acertos.

select
    model_version,
    source_type,
    true_class,
    predicted_class,
    count(*) as total,
    count(*) filter (where precisa_revisao) as enviados_para_revisao
from {{ ref('int_residuos_classificados') }}
where split = 'test' and predicted_class is not null
group by model_version, source_type, true_class, predicted_class
