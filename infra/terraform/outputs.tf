output "region" {
  description = "Região onde os recursos foram criados."
  value       = var.region
}

output "buckets" {
  description = "Nome do bucket de cada camada do lakehouse."
  value       = { for camada, bucket in aws_s3_bucket.lakehouse : camada => bucket.bucket }
}

output "pipeline_role_arn" {
  description = "Role que o pipeline assume para ler e gravar no lakehouse (etapa 9)."
  value       = aws_iam_role.pipeline.arn
}
