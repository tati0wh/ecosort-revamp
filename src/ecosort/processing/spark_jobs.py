"""Bronze -> Silver com PySpark.

A transformação (`to_silver`, `deduplicate`, `build_silver_frame`) recebe e
devolve DataFrames, sem ler nem gravar arquivos: assim ela é testada com um
Spark local, sem Delta Lake nem object storage. As funções `build_silver_candidate`
e `promote_candidate_to_silver` cuidam da leitura e da gravação.
"""

from __future__ import annotations

import shutil
from itertools import chain
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from ecosort.class_map import ALIASES
from ecosort.config import Settings, get_settings
from ecosort.contract import SILVER_COLUMNS, SIMULATED_MODEL_VERSION
from ecosort.ml.classifier import read_release

# Tipo de cada coluna do contrato da Silver (ecosort.contract.SILVER_COLUMNS).
SILVER_TYPES: dict[str, str] = {
    "record_id": "string",
    "image_id": "string",
    "event_id": "string",
    "source_type": "string",
    "true_class": "string",
    "split": "string",
    "predicted_class": "string",
    "confidence": "double",
    "class_probabilities": "string",
    "model_version": "string",
    "is_correct": "boolean",
    "camera_id": "string",
    "route_id": "string",
    "turno_simulado": "string",
    "image_path": "string",
    "bronze_image_path": "string",
    "file_size_kb": "double",
    "event_timestamp": "timestamp",
    "ingestion_timestamp": "timestamp",
    "batch_id": "string",
    "processed_at": "timestamp",
}
assert list(SILVER_TYPES) == list(SILVER_COLUMNS), "tipos e contrato fora de sincronia"

# Colunas que podem vir da Bronze (batch e/ou streaming). As que faltarem
# numa das origens entram como nulas, com o tipo certo.
_BRONZE_COLUMNS = [c for c in SILVER_COLUMNS if c not in {"is_correct", "processed_at"}] + ["timestamp"]


def create_spark(settings: Settings | None = None, app_name: str = "EcoSort") -> SparkSession:
    settings = settings or get_settings()
    from delta import configure_spark_with_delta_pip  # só a gravação na Silver usa Delta

    builder = (
        SparkSession.builder.appName(app_name)
        .master(settings.spark_master)
        .config("spark.driver.memory", settings.spark_driver_memory)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def _read_if_exists(spark: SparkSession, path: Path) -> DataFrame | None:
    """Lê todos os Parquet de uma pasta da Bronze.

    - recursiveFileLookup: lê as subpastas sem tratá-las como partições. Antes,
      a pasta `batch_id=...` virava uma coluna `batch_id` repetida (aviso
      COLUMN_ALREADY_EXISTS), porque o Parquet já tem essa coluna.
    - mergeSchema: junta arquivos com colunas diferentes (cargas antigas não
      têm as colunas novas do contrato, como `split`).
    """
    if path.exists() and any(path.rglob("*.parquet")):
        return spark.read.option("recursiveFileLookup", "true").option("mergeSchema", "true").parquet(str(path))
    return None


def normalized_class(col_name: str) -> Column:
    """Mesma regra de `class_map.normalize_class`, com funções nativas do Spark.

    Uma UDF em Python mandaria cada linha da JVM para um processo Python e de
    volta (lento, e os workers precisariam enxergar o pacote `ecosort`).
    Funções nativas rodam dentro da JVM. Nulo continua nulo.
    """
    text = F.regexp_replace(F.regexp_replace(F.lower(F.trim(F.col(col_name))), " ", "_"), "-", "_")
    aliases = F.create_map([F.lit(x) for x in chain.from_iterable(ALIASES.items())])
    return F.coalesce(aliases[text], text)


def to_silver(df: DataFrame, source_type: str) -> DataFrame:
    """Leva um DataFrame da Bronze para o contrato da Silver."""
    for col_name in _BRONZE_COLUMNS:
        if col_name not in df.columns:
            df = df.withColumn(col_name, F.lit(None).cast("string"))

    # Até a etapa 6a, o streaming publicava uma previsão sorteada (simulacao-v0).
    # Eventos antigos com ela ainda estão na Bronze: o evento é real, a previsão
    # não. A Silver mantém o evento e descarta a previsão.
    simulated = F.coalesce(F.col("model_version") == F.lit(SIMULATED_MODEL_VERSION), F.lit(False))
    for col_name in ("predicted_class", "confidence", "class_probabilities", "model_version"):
        df = df.withColumn(col_name, F.when(simulated, F.lit(None)).otherwise(F.col(col_name)))

    df = (
        df.withColumn("source_type", F.coalesce(F.col("source_type"), F.lit(source_type)))
        .withColumn("true_class", normalized_class("true_class"))
        .withColumn("predicted_class", normalized_class("predicted_class"))
        .withColumn("confidence", F.col("confidence").cast("double"))
        .withColumn("record_id", F.coalesce(F.col("record_id"), F.col("event_id"), F.col("image_id")))
        .withColumn(
            "event_timestamp",
            F.coalesce(F.col("event_timestamp"), F.col("timestamp"), F.col("ingestion_timestamp")).cast("timestamp"),
        )
        .withColumn("ingestion_timestamp", F.col("ingestion_timestamp").cast("timestamp"))
        .withColumn(
            "is_correct",
            F.when(F.col("predicted_class").isNotNull(), F.col("predicted_class") == F.col("true_class")),
        )
        .withColumn("processed_at", F.current_timestamp())
    )
    return df.select([F.col(c).cast(t).alias(c) for c, t in SILVER_TYPES.items()])


def deduplicate(df: DataFrame) -> DataFrame:
    """Mantém uma linha por record_id: a da ingestão mais recente.

    No batch, record_id é o image_id, então reprocessar o mesmo dataset não
    multiplica as linhas. No streaming, é o event_id, então um evento relido
    (garantia "pelo menos uma vez" do consumidor) aparece uma vez só.
    """
    newest_first = Window.partitionBy("record_id").orderBy(F.col("ingestion_timestamp").desc(), F.col("batch_id").desc())
    return df.withColumn("_rn", F.row_number().over(newest_first)).filter(F.col("_rn") == 1).drop("_rn")


PREDICTION_FIELDS = ["predicted_class", "confidence", "class_probabilities", "model_version"]


def attach_predictions(batch_df: DataFrame, predictions_df: DataFrame | None, model_version: str | None) -> DataFrame:
    """Junta ao batch as previsões da versão atual do modelo (uma por imagem, a mais recente).

    Imagens sem previsão continuam na Silver com a previsão nula: o modelo
    pode ainda não ter rodado sobre elas, e isso não deve apagar o registro.
    """
    if predictions_df is None or model_version is None:
        return batch_df
    newest_first = Window.partitionBy("image_id").orderBy(F.col("predicted_at").desc())
    current = (
        predictions_df.filter(F.col("model_version") == model_version)
        .withColumn("_rn", F.row_number().over(newest_first))
        .filter(F.col("_rn") == 1)
        .select("image_id", *PREDICTION_FIELDS)
    )
    without_prediction = batch_df.drop(*[c for c in PREDICTION_FIELDS if c in batch_df.columns])
    return without_prediction.join(current, on="image_id", how="left")


def build_silver_frame(
    batch_df: DataFrame | None,
    stream_df: DataFrame | None,
    predictions_df: DataFrame | None = None,
    model_version: str | None = None,
) -> DataFrame:
    frames = []
    if batch_df is not None:
        frames.append(to_silver(attach_predictions(batch_df, predictions_df, model_version), "batch"))
    if stream_df is not None:
        frames.append(to_silver(stream_df, "streaming"))
    if not frames:
        raise RuntimeError("Nenhum Parquet Bronze encontrado para processamento.")
    result = frames[0]
    for frame in frames[1:]:
        result = result.unionByName(frame)
    return deduplicate(result)


def build_silver_candidate(settings: Settings | None = None) -> dict:
    settings = settings or get_settings()
    spark = create_spark(settings, "EcoSort Bronze to Candidate")
    try:
        batch_df = _read_if_exists(spark, settings.bronze_dir / "batch_metadata")
        stream_df = _read_if_exists(spark, settings.bronze_dir / "stream_events")
        model_version = read_release(settings.model_release_path).model_version
        predictions_df = _read_if_exists(spark, settings.bronze_dir / "predictions" / model_version)
        result = build_silver_frame(batch_df, stream_df, predictions_df, model_version)

        candidate_dir = settings.silver_dir / "_candidate" / "residuos"
        if candidate_dir.exists():
            shutil.rmtree(candidate_dir)
        result.write.mode("overwrite").partitionBy("true_class").parquet(str(candidate_dir))

        count = spark.read.parquet(str(candidate_dir)).count()
        print(f"[spark] Silver candidate gerada com {count} registros em {candidate_dir}")
        return {"candidate_dir": str(candidate_dir), "records": count}
    finally:
        spark.stop()


def promote_candidate_to_silver(settings: Settings | None = None) -> dict:
    from ecosort.storage import ensure_buckets, upload_directory

    settings = settings or get_settings()
    ensure_buckets(settings)
    spark = create_spark(settings, "EcoSort Promote Silver")
    try:
        candidate_dir = settings.silver_dir / "_candidate" / "residuos"
        if not candidate_dir.exists():
            raise RuntimeError("Silver candidate não encontrada. Execute build_silver_candidate antes.")

        df = spark.read.parquet(str(candidate_dir))
        delta_dir = settings.silver_dir / "delta" / "residuos"
        parquet_dir = settings.silver_dir / "parquet" / "residuos"

        for path in [delta_dir, parquet_dir]:
            if path.exists():
                shutil.rmtree(path)

        df.write.format("delta").mode("overwrite").partitionBy("true_class").save(str(delta_dir))
        df.write.mode("overwrite").partitionBy("true_class").parquet(str(parquet_dir))

        upload_directory(settings.storage_bucket_silver, "delta/residuos", delta_dir, settings)
        upload_directory(settings.storage_bucket_silver, "parquet/residuos", parquet_dir, settings)

        count = df.count()
        print(f"[spark] Silver Delta/Parquet promovida com {count} registros.")
        return {"delta_dir": str(delta_dir), "parquet_dir": str(parquet_dir), "records": count}
    finally:
        spark.stop()


if __name__ == "__main__":
    settings = get_settings()
    print(build_silver_candidate(settings))
    print(promote_candidate_to_silver(settings))
