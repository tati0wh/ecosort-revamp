"""Leitura de configuração (src/ecosort/config.py)."""

from __future__ import annotations

import pytest

from ecosort.config import Settings, _bool, _int, get_settings, validate_storage


@pytest.mark.parametrize("valor", ["1", "true", "TRUE", " yes ", "y", "sim"])
def test_bool_verdadeiro(monkeypatch, valor):
    monkeypatch.setenv("ECOSORT_TESTE", valor)
    assert _bool("ECOSORT_TESTE") is True


@pytest.mark.parametrize("valor", ["0", "false", "nao", ""])
def test_bool_falso(monkeypatch, valor):
    monkeypatch.setenv("ECOSORT_TESTE", valor)
    assert _bool("ECOSORT_TESTE", default=True) is False


def test_bool_ausente_usa_padrao(monkeypatch):
    monkeypatch.delenv("ECOSORT_TESTE", raising=False)
    assert _bool("ECOSORT_TESTE", default=True) is True


def test_int(monkeypatch):
    monkeypatch.setenv("ECOSORT_TESTE", "30")
    assert _int("ECOSORT_TESTE", 0) == 30


@pytest.mark.parametrize("valor", [None, "", "   "])
def test_int_vazio_ou_ausente_usa_padrao(monkeypatch, valor):
    if valor is None:
        monkeypatch.delenv("ECOSORT_TESTE", raising=False)
    else:
        monkeypatch.setenv("ECOSORT_TESTE", valor)
    assert _int("ECOSORT_TESTE", 7) == 7


def test_int_invalido_falha(monkeypatch):
    monkeypatch.setenv("ECOSORT_TESTE", "trinta")
    with pytest.raises(ValueError):
        _int("ECOSORT_TESTE", 0)


def test_caminhos_derivados_do_lakehouse(settings):
    assert settings.bronze_dir == settings.lakehouse_dir / "bronze"
    assert settings.silver_dir == settings.lakehouse_dir / "silver"
    assert settings.gold_dir == settings.lakehouse_dir / "gold"
    assert settings.ge_docs_dir == settings.lakehouse_dir / "great_expectations" / "data_docs"


def test_get_settings_cria_as_pastas(settings, monkeypatch):
    # get_settings() constrói Settings() com os valores padrão (que apontam
    # para /data). Trocamos a classe por uma função que devolve as settings
    # da pasta temporária, para o teste nunca criar pastas no disco real.
    from ecosort import config

    monkeypatch.setattr(config, "Settings", lambda: settings)

    s = get_settings()
    for pasta in [s.kaggle_dataset_dir, s.bronze_dir, s.silver_dir, s.gold_dir, s.ge_docs_dir, s.duckdb_path.parent]:
        assert pasta.is_dir(), pasta


def test_settings_le_o_ambiente_na_criacao_e_nao_no_import(monkeypatch, tmp_path):
    # Até a etapa 3, os valores eram congelados no import do módulo e esta
    # mudança de ambiente era ignorada.
    monkeypatch.setenv("ECOSORT_LAKEHOUSE_DIR", str(tmp_path / "lh"))
    monkeypatch.setenv("ECOSORT_STREAM_EVENTS_ON_PIPELINE", "7")
    monkeypatch.setenv("ECOSORT_ALLOW_SAMPLE_DATA", "false")

    s = Settings()

    assert s.lakehouse_dir == tmp_path / "lh"
    assert s.stream_events_on_pipeline == 7
    assert s.allow_sample_data is False


# --- Object storage (etapa 9) -------------------------------------------------

_STORAGE_VARS = [
    "ECOSORT_STORAGE_BACKEND", "STORAGE_BUCKET_GOLD", "MINIO_BUCKET_GOLD",
    "ECOSORT_UPLOAD_IMAGES", "ECOSORT_UPLOAD_IMAGES_TO_MINIO",
]


@pytest.fixture
def sem_storage_env(monkeypatch):
    for nome in _STORAGE_VARS:
        monkeypatch.delenv(nome, raising=False)
    return monkeypatch


def test_storage_padrao_e_o_seaweedfs_local(sem_storage_env):
    s = Settings()
    assert s.storage_backend == "seaweedfs"
    assert s.storage_bucket_gold == "gold"
    assert s.upload_images_to_storage is True


def test_nome_antigo_minio_ainda_vale(sem_storage_env):
    # Um .env de antes da etapa 9 continua funcionando.
    sem_storage_env.setenv("MINIO_BUCKET_GOLD", "ouro-antigo")
    sem_storage_env.setenv("ECOSORT_UPLOAD_IMAGES_TO_MINIO", "false")

    s = Settings()

    assert s.storage_bucket_gold == "ouro-antigo"
    assert s.upload_images_to_storage is False


def test_nome_novo_tem_prioridade_sobre_o_antigo(sem_storage_env):
    sem_storage_env.setenv("MINIO_BUCKET_GOLD", "ouro-antigo")
    sem_storage_env.setenv("STORAGE_BUCKET_GOLD", "ecosort-gold-123")

    assert Settings().storage_bucket_gold == "ecosort-gold-123"


def test_backend_de_storage_invalido_falha_cedo(sem_storage_env, tmp_path):
    sem_storage_env.setenv("ECOSORT_DATA_DIR", str(tmp_path))
    sem_storage_env.setenv("ECOSORT_LAKEHOUSE_DIR", str(tmp_path / "lh"))
    sem_storage_env.setenv("ECOSORT_DUCKDB_PATH", str(tmp_path / "db" / "e.duckdb"))
    sem_storage_env.setenv("ECOSORT_STORAGE_BACKEND", "minio")

    with pytest.raises(ValueError, match="ECOSORT_STORAGE_BACKEND"):
        get_settings()


def test_bucket_s3_com_placeholder_falha_com_mensagem_clara(sem_storage_env, tmp_path):
    # O que aconteceu na primeira execução real: o .env.aws copiado sem trocar <conta>.
    sem_storage_env.setenv("ECOSORT_DATA_DIR", str(tmp_path))
    sem_storage_env.setenv("ECOSORT_LAKEHOUSE_DIR", str(tmp_path / "lh"))
    sem_storage_env.setenv("ECOSORT_DUCKDB_PATH", str(tmp_path / "db" / "e.duckdb"))
    sem_storage_env.setenv("ECOSORT_STORAGE_BACKEND", "s3")
    sem_storage_env.setenv("STORAGE_BUCKET_BRONZE", "ecosort-bronze-<conta>")

    with pytest.raises(ValueError, match=r"\.env\.aws.*<conta>"):
        get_settings()


def test_buckets_s3_validos_passam(sem_storage_env):
    # Chama só a validação: get_settings() também cria as pastas de dados, e um
    # teste não deve criar nada fora da pasta temporária (no CI, criar /data dá
    # PermissionError; numa máquina de desenvolvimento, cria pastas de verdade).
    sem_storage_env.setenv("ECOSORT_STORAGE_BACKEND", "s3")
    for camada in ("BRONZE", "SILVER", "GOLD"):
        sem_storage_env.setenv(f"STORAGE_BUCKET_{camada}", f"ecosort-{camada.lower()}-123456789012")
    s = Settings()

    validate_storage(s)  # não levanta erro

    assert s.storage_bucket_gold == "ecosort-gold-123456789012"
