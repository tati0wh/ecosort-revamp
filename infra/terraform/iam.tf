# Permissão mínima para o pipeline (usada na etapa 9).
#
# O pipeline não usa as suas credenciais de administradora diretamente: ele
# assume esta role, que só consegue ler e gravar arquivos nos três buckets do
# lakehouse. Se a credencial do pipeline vazar, o estrago fica limitado a isso.
# Não há usuário IAM nem chave de acesso permanente: quem assume a role usa
# credenciais temporárias (aws login).

data "aws_iam_policy_document" "pipeline_confianca" {
  statement {
    sid     = "AssumirPelaPropriaConta"
    actions = ["sts:AssumeRole"]

    # Só identidades desta conta, e que tenham permissão de assumir roles,
    # podem usar a role. Ninguém de fora.
    principals {
      type        = "AWS"
      identifiers = ["arn:aws:iam::${local.account_id}:root"]
    }
  }
}

resource "aws_iam_role" "pipeline" {
  name                 = "${var.project}-pipeline"
  description          = "Pipeline EcoSort: ler e gravar no lakehouse (S3), e nada mais."
  assume_role_policy   = data.aws_iam_policy_document.pipeline_confianca.json
  max_session_duration = 3600
}

data "aws_iam_policy_document" "pipeline_s3" {
  statement {
    sid       = "ListarOsBucketsDoLakehouse"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = [for bucket in aws_s3_bucket.lakehouse : bucket.arn]
  }

  statement {
    sid = "LerEGravarArquivosDoLakehouse"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:DeleteObject",
      "s3:AbortMultipartUpload",
    ]
    resources = [for bucket in aws_s3_bucket.lakehouse : "${bucket.arn}/*"]
  }
}

resource "aws_iam_role_policy" "pipeline_s3" {
  name   = "${var.project}-pipeline-s3"
  role   = aws_iam_role.pipeline.id
  policy = data.aws_iam_policy_document.pipeline_s3.json
}
