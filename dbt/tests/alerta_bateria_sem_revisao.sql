-- Alerta (warn): uma bateria de verdade foi prevista como outra classe e
-- NÃO foi para revisão. Uma só já é grave, então não há amostra mínima.
{{ config(severity='warn') }}

select model_version, source_type, baterias_sem_revisao
from {{ ref('fct_qualidade_modelo') }}
where baterias_sem_revisao > 0
