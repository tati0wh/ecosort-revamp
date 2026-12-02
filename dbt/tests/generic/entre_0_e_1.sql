{% test entre_0_e_1(model, column_name) %}
-- Limiares e probabilidades precisam estar entre 0 e 1.
select *
from {{ model }}
where {{ column_name }} < 0 or {{ column_name }} > 1
{% endtest %}
