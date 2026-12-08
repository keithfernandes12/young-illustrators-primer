# The credits budget: alerts at 50%, 75% and 100% of USD 100 of actual spend, credits excluded, for
# the term (October to December 2026). With no notifications rule set, Cloud Billing emails the
# billing account's admins and users. It alerts; it does not stop anything.
#
# The billing account is a variable, kept out of the repository (variables.tf).

resource "google_billing_budget" "credits" {
  billing_account = var.billing_account
  display_name    = "Primer credits budget"

  budget_filter {
    projects               = ["projects/${local.project_number}"]
    credit_types_treatment = "EXCLUDE_ALL_CREDITS"

    custom_period {
      start_date {
        year  = 2026
        month = 10
        day   = 1
      }
      end_date {
        year  = 2026
        month = 12
        day   = 31
      }
    }
  }

  amount {
    specified_amount {
      currency_code = "USD"
      units         = "100"
    }
  }

  threshold_rules {
    threshold_percent = 0.5
    spend_basis       = "CURRENT_SPEND"
  }
  threshold_rules {
    threshold_percent = 0.75
    spend_basis       = "CURRENT_SPEND"
  }
  threshold_rules {
    threshold_percent = 1.0
    spend_basis       = "CURRENT_SPEND"
  }
}
