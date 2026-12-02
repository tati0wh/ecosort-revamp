-- Aplica as regras de negócio (seeds) à Silver.
-- A Silver guarda só fatos (classe real e classe prevista); o que é
-- reciclável, para onde vai cada classe e o que precisa de revisão humana
-- é regra de negócio, e fica aqui. Os modelos gold leem este modelo, nunca a Silver direto.

with silver as (
    select * from {{ ref('_silver_source') }}
),

classes as (
    select * from {{ ref('classes_residuos') }}
),

parametros as (
    select
        max(case when parametro = 'limiar_confianca' then valor end) as limiar_confianca,
        max(case when parametro = 'limiar_p_bateria' then valor end) as limiar_p_bateria
    from {{ ref('parametros_revisao') }}
),

com_probabilidade as (
    select
        silver.*,
        -- Probabilidade de bateria, mesmo quando a classe vencedora é outra.
        -- Vem do JSON com a probabilidade de cada classe (etapa 6a).
        coalesce(json_extract(silver.class_probabilities, '$.battery')::double, 0) as p_bateria
    from silver
)

select
    s.record_id,
    s.image_id,
    s.image_path,
    s.source_type,
    s.true_class,
    s.split,
    real.nome_exibicao as class_label,
    real.reciclavel as recyclable,
    real.destino,
    s.predicted_class,
    prevista.nome_exibicao as predicted_label,
    prevista.reciclavel as predicted_recyclable,
    s.confidence,
    s.class_probabilities,
    case when s.predicted_class is not null then s.p_bateria end as p_bateria,
    s.model_version,
    s.is_correct,
    -- Revisão humana (etapa 7). A regra da bateria vem primeiro: é o erro mais
    -- grave, e uma previsão confiante de "lixo comum" pode esconder uma bateria.
    case
        when s.predicted_class is null then null
        when s.predicted_class <> 'battery' and s.p_bateria >= p.limiar_p_bateria then 'possivel_bateria'
        when s.confidence < p.limiar_confianca then 'confianca_baixa'
    end as revisao_motivo,
    case
        when s.predicted_class is null then null
        else (s.predicted_class <> 'battery' and s.p_bateria >= p.limiar_p_bateria)
             or s.confidence < p.limiar_confianca
    end as precisa_revisao,
    s.camera_id,
    s.route_id,
    s.turno_simulado,
    s.event_timestamp,
    s.processed_at
from com_probabilidade as s
cross join parametros as p
left join classes as real on s.true_class = real.classe
left join classes as prevista on s.predicted_class = prevista.classe
