-- Aplica as regras de negócio (seed classes_residuos) à Silver.
-- A Silver guarda só fatos (classe real e classe prevista); o que é
-- reciclável e para onde vai cada classe é regra de negócio, e fica aqui.
-- Os modelos gold leem este modelo, nunca a Silver direto.

with silver as (
    select * from {{ ref('_silver_source') }}
),

classes as (
    select * from {{ ref('classes_residuos') }}
)

select
    silver.record_id,
    silver.image_id,
    silver.source_type,
    silver.true_class,
    silver.split,
    real.nome_exibicao as class_label,
    real.reciclavel as recyclable,
    real.destino,
    silver.predicted_class,
    prevista.nome_exibicao as predicted_label,
    prevista.reciclavel as predicted_recyclable,
    silver.confidence,
    silver.class_probabilities,
    silver.model_version,
    silver.is_correct,
    silver.camera_id,
    silver.route_id,
    silver.turno_simulado,
    silver.event_timestamp,
    silver.processed_at
from silver
left join classes as real on silver.true_class = real.classe
left join classes as prevista on silver.predicted_class = prevista.classe
