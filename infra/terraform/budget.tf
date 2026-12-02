# Alerta de orçamento: a rede de segurança para quando a conta sair do plano
# Free. Ele mede o custo ANTES dos créditos (include_credit = false): com os
# créditos descontados, a conta mostraria US$ 0 e o alerta nunca dispararia,
# mesmo com os créditos acabando.

resource "aws_budgets_budget" "mensal" {
  name         = "${var.project}-mensal"
  budget_type  = "COST"
  limit_amount = tostring(var.monthly_budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  cost_types {
    include_credit = false
    include_refund = false
  }

  # Gasto real passou da metade do teto.
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 50
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }

  # A previsão do mês passa do teto: avisa antes de acontecer.
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.alert_email]
  }
}
