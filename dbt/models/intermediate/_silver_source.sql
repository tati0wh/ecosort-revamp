-- Lê a exportação Parquet da Silver produzida pelo PySpark.
-- O caminho vem da variável `silver_path` (ver dbt_project.yml).

select *
from read_parquet('{{ var("silver_path") }}/**/*.parquet', hive_partitioning = true)
