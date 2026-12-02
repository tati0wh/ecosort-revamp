variable "project" {
  description = "Prefixo dos nomes de todos os recursos."
  type        = string
  default     = "ecosort"
}

variable "region" {
  description = "Região do projeto AWS. Contas criadas no Brasil pela experiência nova da AWS ficam em us-east-2 (Ohio)."
  type        = string
  default     = "us-east-2"
}

variable "aws_profile" {
  description = "Perfil do AWS CLI usado pelo Terraform (criado com `aws login --profile ecosort`)."
  type        = string
  default     = "ecosort"
}

variable "alert_email" {
  description = "E-mail que recebe os alertas de orçamento. Fica no terraform.tfvars, fora do Git."
  type        = string

  validation {
    condition     = can(regex("^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$", var.alert_email))
    error_message = "alert_email precisa ser um endereço de e-mail."
  }
}

variable "monthly_budget_usd" {
  description = "Teto mensal de gasto, em dólares, antes de descontar os créditos. Acima de 50% dele, chega alerta."
  type        = number
  default     = 5
}

variable "force_destroy_buckets" {
  description = "Se true, `terraform destroy` apaga os buckets mesmo com arquivos dentro. Deixe false no dia a dia."
  type        = bool
  default     = false
}
