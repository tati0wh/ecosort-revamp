select
    class_label,
    recyclable,
    destino,
    count(*) as total_itens,
    count(predicted_class) as total_classificados,
    avg(confidence) as confianca_media,
    min(processed_at) as primeiro_processamento,
    max(processed_at) as ultimo_processamento
from {{ ref('int_residuos_classificados') }}
group by class_label, recyclable, destino
order by total_itens desc
