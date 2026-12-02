-- Alerta (warn): acurácia no conjunto de teste abaixo do patamar.
-- Só vale com amostra suficiente; com poucas previsões, a variação é ruído.
{{ config(severity='warn') }}

select model_version, source_type, previsoes, acuracia
from {{ ref('fct_qualidade_modelo') }}
where previsoes >= {{ var('amostra_minima') }}
  and acuracia < {{ var('acuracia_minima') }}
