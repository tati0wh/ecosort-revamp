terraform {
  # Faixa de versões aceita: atualizações de correção entram sozinhas;
  # uma versão nova "major" (2.x) exige mudar esta linha de propósito.
  required_version = ">= 1.17.0, < 2.0.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.60"
    }
  }
}
