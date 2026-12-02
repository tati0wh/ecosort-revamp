-- Monitoramento diário do modelo. Uma queda da confiança média ou uma subida
-- da taxa de revisão, sem mudança de modelo, sugere que os dados mudaram
-- (drift): fotos com outra luz, outra câmera, outro tipo de resíduo.

select
    cast(date_trunc('day', event_timestamp) as date) as dia,
    source_type,
    model_version,
    count(*) as previsoes,
    round(avg(confidence), 4) as confianca_media,
    round(avg(precisa_revisao::int), 4) as taxa_revisao,
    count(*) filter (where revisao_motivo = 'possivel_bateria') as possiveis_baterias,
    round(avg(is_correct::int) filter (where split = 'test'), 4) as acuracia_teste
from {{ ref('int_residuos_classificados') }}
where predicted_class is not null
group by all
