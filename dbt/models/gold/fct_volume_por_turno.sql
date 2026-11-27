select
    coalesce(turno_simulado, 'NAO_INFORMADO') as turno_simulado,
    recyclable,
    count(*) as total_itens
from {{ ref('int_residuos_classificados') }}
group by turno_simulado, recyclable
order by turno_simulado, recyclable
