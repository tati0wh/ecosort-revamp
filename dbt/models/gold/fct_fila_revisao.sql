-- Fila de revisão humana: previsões que não devem seguir sem alguém olhar.
-- Prioridade 1: possível bateria (risco de incêndio e contaminação na coleta).
-- Prioridade 2: confiança baixa, da menos confiante para a mais confiante.
-- A classe real não aparece aqui de propósito: quem revisa não a conhece.

select
    record_id,
    image_id,
    image_path,
    source_type,
    camera_id,
    event_timestamp,
    model_version,
    predicted_class,
    predicted_label,
    round(confidence, 4) as confianca,
    round(p_bateria, 4) as p_bateria,
    revisao_motivo,
    case revisao_motivo when 'possivel_bateria' then 1 else 2 end as prioridade
from {{ ref('int_residuos_classificados') }}
where precisa_revisao
order by prioridade, confidence
