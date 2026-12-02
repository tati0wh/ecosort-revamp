-- Qualidade do modelo medida como qualidade de dados, só no conjunto de teste
-- (fotos que o modelo nunca viu no treino). Uma linha por versão do modelo e
-- por origem: batch e streaming são medidos separadamente.

with teste as (
    select *
    from {{ ref('int_residuos_classificados') }}
    where split = 'test' and predicted_class is not null
)

select
    model_version,
    source_type,
    count(*) as previsoes,
    round(avg(is_correct::int), 4) as acuracia,
    round(avg(confidence), 4) as confianca_media,
    round(avg(precisa_revisao::int), 4) as taxa_revisao,
    count(*) filter (where not precisa_revisao) as aceitas_automaticamente,
    round(avg(is_correct::int) filter (where not precisa_revisao), 4) as acuracia_automatica,
    count(*) filter (where not precisa_revisao and not is_correct) as erros_sem_revisao,
    count(*) filter (where true_class = 'battery' and predicted_class <> 'battery') as baterias_erradas,
    count(*) filter (
        where true_class = 'battery' and predicted_class <> 'battery' and not precisa_revisao
    ) as baterias_sem_revisao,
    -- Os dois erros têm custos diferentes para o negócio.
    count(*) filter (where recyclable and not predicted_recyclable) as reciclavel_previsto_nao_reciclavel,
    count(*) filter (where not recyclable and predicted_recyclable) as nao_reciclavel_previsto_reciclavel
from teste
group by model_version, source_type
