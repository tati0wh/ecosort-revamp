-- Alerta (warn): entre as previsões aceitas sem revisão humana, a acurácia
-- caiu abaixo do patamar. É o número que importa para a operação: o que
-- passa direto precisa estar quase sempre certo.
{{ config(severity='warn') }}

select model_version, source_type, aceitas_automaticamente, acuracia_automatica
from {{ ref('fct_qualidade_modelo') }}
where aceitas_automaticamente >= {{ var('amostra_minima') }}
  and acuracia_automatica < {{ var('acuracia_automatica_minima') }}
