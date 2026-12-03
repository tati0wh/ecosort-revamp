"""Object storage do lakehouse (src/ecosort/storage.py): SeaweedFS local ou S3.

Sem rede e sem conta AWS: o Stubber do botocore responde no lugar do S3 e
falha se o código fizer uma chamada que o teste não previu (por exemplo,
tentar criar um bucket na AWS).
"""

from __future__ import annotations

from dataclasses import replace

import pytest

boto3 = pytest.importorskip("boto3")
from botocore.stub import Stubber  # noqa: E402

from ecosort import storage  # noqa: E402


@pytest.fixture
def s3_settings(settings):
    return replace(
        settings,
        storage_backend="s3",
        aws_region="us-east-2",
        storage_bucket_bronze="ecosort-bronze-123",
        storage_bucket_silver="ecosort-silver-123",
        storage_bucket_gold="ecosort-gold-123",
    )


def _cliente_falso(region="us-east-2"):
    return boto3.client(
        "s3", region_name=region, aws_access_key_id="teste", aws_secret_access_key="teste", aws_session_token="t"
    )


def test_no_s3_usa_o_endereco_da_regiao_e_nao_o_seaweedfs(s3_settings, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "teste")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "teste")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "token")

    client = storage.s3_client(s3_settings)

    assert client.meta.region_name == "us-east-2"
    assert client.meta.endpoint_url.startswith("https://s3.us-east-2.amazonaws.com")


def test_no_seaweedfs_usa_o_endereco_local(settings):
    client = storage.s3_client(replace(settings, storage_backend="seaweedfs", storage_endpoint="seaweedfs:8333"))

    assert client.meta.endpoint_url == "http://seaweedfs:8333"


def test_no_s3_so_confere_os_buckets_e_nao_cria_nenhum(s3_settings):
    client = _cliente_falso()
    with Stubber(client) as stub:
        for bucket in ["ecosort-bronze-123", "ecosort-silver-123", "ecosort-gold-123"]:
            stub.add_response("head_bucket", {}, {"Bucket": bucket})

        storage.ensure_buckets(s3_settings, client=client)

        stub.assert_no_pending_responses()


def test_no_s3_bucket_faltando_e_erro_claro_e_nao_criacao(s3_settings):
    client = _cliente_falso()
    with Stubber(client) as stub:
        stub.add_client_error("head_bucket", service_error_code="404", http_status_code=404)
        # Nenhuma resposta para create_bucket: se o código tentar criar, o Stubber falha.

        with pytest.raises(RuntimeError, match="ecosort-bronze-123.*terraform apply"):
            storage.ensure_buckets(s3_settings, client=client)


def test_no_seaweedfs_bucket_faltando_e_criado(settings):
    local = replace(settings, storage_backend="seaweedfs")
    client = _cliente_falso(region="us-east-1")
    with Stubber(client) as stub:
        stub.add_client_error("head_bucket", service_error_code="404", http_status_code=404)
        stub.add_response("create_bucket", {}, {"Bucket": local.storage_bucket_bronze})
        stub.add_response("head_bucket", {}, {"Bucket": local.storage_bucket_silver})
        stub.add_response("head_bucket", {}, {"Bucket": local.storage_bucket_gold})

        storage.ensure_buckets(local, client=client)

        stub.assert_no_pending_responses()


@pytest.mark.parametrize(
    ("ambiente", "alerta"),
    [
        ({"AWS_ACCESS_KEY_ID": "AKIA...", "AWS_SECRET_ACCESS_KEY": "x"}, True),  # chave permanente
        ({"AWS_ACCESS_KEY_ID": "ASIA...", "AWS_SECRET_ACCESS_KEY": "x", "AWS_SESSION_TOKEN": "t"}, False),
        ({}, False),
    ],
    ids=["permanente", "temporaria", "nenhuma"],
)
def test_avisa_quando_a_chave_parece_permanente(ambiente, alerta):
    assert storage.warn_if_long_term_credentials(ambiente) is alerta
