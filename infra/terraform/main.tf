# Lakehouse na AWS: um bucket por camada, como no SeaweedFS local
# (bronze, silver, gold). Assim, na etapa 9, trocar o storage é mudar o
# endereço e os nomes dos buckets na configuração, sem mexer no código.

data "aws_caller_identity" "current" {}

locals {
  camadas    = toset(["bronze", "silver", "gold"])
  account_id = data.aws_caller_identity.current.account_id
}

resource "aws_s3_bucket" "lakehouse" {
  for_each = local.camadas

  # Nomes de bucket são únicos no mundo inteiro: o número da conta no fim
  # evita colisão com buckets de outras pessoas.
  bucket        = "${var.project}-${each.key}-${local.account_id}"
  force_destroy = var.force_destroy_buckets
}

# Ninguém de fora acessa: bloqueia qualquer forma de acesso público,
# mesmo que alguém crie uma política ou ACL pública por engano.
resource "aws_s3_bucket_public_access_block" "lakehouse" {
  for_each = aws_s3_bucket.lakehouse

  bucket                  = each.value.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# Sem ACLs: quem controla o acesso são só as políticas do IAM e do bucket.
resource "aws_s3_bucket_ownership_controls" "lakehouse" {
  for_each = aws_s3_bucket.lakehouse

  bucket = each.value.id

  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

# Criptografia em repouso com chaves gerenciadas pelo S3 (SSE-S3): sem custo.
# Uma chave própria no KMS custaria por mês e não muda nada para este projeto.
resource "aws_s3_bucket_server_side_encryption_configuration" "lakehouse" {
  for_each = aws_s3_bucket.lakehouse

  bucket = each.value.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# Versionamento: um arquivo sobrescrito ou apagado por engano pode ser
# recuperado. As versões antigas expiram em 7 dias (regra abaixo), para o
# custo de armazenamento não crescer a cada execução do pipeline.
resource "aws_s3_bucket_versioning" "lakehouse" {
  for_each = aws_s3_bucket.lakehouse

  bucket = each.value.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "lakehouse" {
  for_each = aws_s3_bucket.lakehouse

  bucket = each.value.id

  rule {
    id     = "limpar-versoes-antigas"
    status = "Enabled"

    filter {}

    noncurrent_version_expiration {
      noncurrent_days = 7
    }

    # Uploads em partes interrompidos ocupam espaço (e custam) sem aparecer
    # na listagem de arquivos.
    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }

  depends_on = [aws_s3_bucket_versioning.lakehouse]
}

# Só HTTPS: qualquer acesso sem criptografia em trânsito é negado.
data "aws_iam_policy_document" "somente_https" {
  for_each = aws_s3_bucket.lakehouse

  statement {
    sid       = "NegarSemHTTPS"
    effect    = "Deny"
    actions   = ["s3:*"]
    resources = [each.value.arn, "${each.value.arn}/*"]

    principals {
      type        = "*"
      identifiers = ["*"]
    }

    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }
}

resource "aws_s3_bucket_policy" "lakehouse" {
  for_each = aws_s3_bucket.lakehouse

  bucket = each.value.id
  policy = data.aws_iam_policy_document.somente_https[each.key].json

  depends_on = [aws_s3_bucket_public_access_block.lakehouse]
}
