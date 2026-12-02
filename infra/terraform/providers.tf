provider "aws" {
  region = var.region

  # Perfil do AWS CLI criado com `aws login --profile ecosort`: credenciais
  # temporárias, renovadas pelo CLI. Não há chave de acesso no projeto.
  profile = var.aws_profile

  # Toda peça criada por este código leva estas etiquetas: dá para achar e
  # filtrar no console, e nos custos, o que veio do Terraform.
  default_tags {
    tags = {
      Project    = var.project
      ManagedBy  = "terraform"
      Repository = "tati0wh/ecosort-revamp"
    }
  }
}
