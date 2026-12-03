"""Object storage do lakehouse: SeaweedFS local ou Amazon S3 (etapa 9).

O mesmo código (boto3) serve os dois; muda só como o cliente é criado:

- "seaweedfs": endereço local e usuário/senha fixos de desenvolvimento.
- "s3": sem endereço (o S3 da região) e sem chave no código ou no .env. O
  boto3 lê as credenciais padrão da AWS do ambiente; elas são temporárias
  (no máximo 1 hora) e da role `ecosort-pipeline`, que só lê e grava nos três
  buckets do lakehouse. Ver a seção da etapa 9 no README.
"""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from typing import Iterable

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from ecosort.config import Settings, get_settings


def lakehouse_buckets(settings: Settings) -> list[str]:
    return [settings.storage_bucket_bronze, settings.storage_bucket_silver, settings.storage_bucket_gold]


def s3_client(settings: Settings | None = None):
    settings = settings or get_settings()
    if settings.storage_backend == "s3":
        warn_if_long_term_credentials()
        return boto3.client("s3", region_name=settings.aws_region, config=Config(signature_version="s3v4"))
    return boto3.client(
        "s3",
        endpoint_url=f"http://{settings.storage_endpoint}",
        aws_access_key_id=settings.storage_access_key,
        aws_secret_access_key=settings.storage_secret_key,
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )


def warn_if_long_term_credentials(environ: dict | None = None) -> bool:
    """Avisa se a chave da AWS no ambiente parece permanente (sem token de sessão).

    Credenciais temporárias sempre vêm com AWS_SESSION_TOKEN. Uma chave sem
    token é de usuário IAM, não expira, e não deveria estar num .env.
    """
    environ = os.environ if environ is None else environ
    if environ.get("AWS_ACCESS_KEY_ID") and not environ.get("AWS_SESSION_TOKEN"):
        print(
            "[storage] ATENÇÃO: AWS_ACCESS_KEY_ID sem AWS_SESSION_TOKEN parece uma chave permanente. "
            "Use credenciais temporárias da role do pipeline (veja a etapa 9 no README)."
        )
        return True
    return False


def ensure_buckets(settings: Settings | None = None, client=None) -> None:
    """Garante que os buckets do lakehouse existem.

    No SeaweedFS local, cria o que faltar. Na AWS, não cria nada: os buckets são
    do Terraform (infra/terraform) e a role do pipeline nem tem essa permissão.
    Só confere, e falha com uma mensagem clara se faltar algum.
    """
    settings = settings or get_settings()
    client = client or s3_client(settings)
    for bucket in lakehouse_buckets(settings):
        try:
            client.head_bucket(Bucket=bucket)
        except ClientError as exc:
            if settings.storage_backend == "s3":
                code = exc.response.get("Error", {}).get("Code", "?")
                raise RuntimeError(
                    f"[storage] Bucket {bucket!r} inacessível no S3 (erro {code}). Ele existe "
                    "(terraform apply em infra/terraform) e as credenciais são da role ecosort-pipeline?"
                ) from exc
            client.create_bucket(Bucket=bucket)


def upload_file(bucket: str, key: str, file_path: Path, settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    client = s3_client(settings)
    content_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    client.upload_file(str(file_path), bucket, key, ExtraArgs={"ContentType": content_type})


def upload_directory(bucket: str, prefix: str, local_dir: Path, settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    count = 0
    for file_path in local_dir.rglob("*"):
        if file_path.is_file():
            key = f"{prefix.rstrip('/')}/{file_path.relative_to(local_dir).as_posix()}"
            upload_file(bucket, key, file_path, settings)
            count += 1
    return count


def list_local_files(paths: Iterable[Path], suffixes: set[str] | None = None) -> list[Path]:
    files: list[Path] = []
    suffixes = {s.lower() for s in suffixes} if suffixes else None
    for path in paths:
        if not path.exists():
            continue
        for file_path in path.rglob("*"):
            if file_path.is_file() and (suffixes is None or file_path.suffix.lower() in suffixes):
                files.append(file_path)
    return sorted(files)
