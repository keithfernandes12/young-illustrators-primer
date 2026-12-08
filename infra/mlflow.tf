# The MLflow tracking server's VM and the firewall that keeps it behind IAP
# (docs/runbooks/mlflow-server.md). Its boot disk holds the tracking database, so the VM is never
# replaced from here: prevent_destroy refuses it, and the boot disk is not re-described.

resource "google_compute_instance" "mlflow" {
  name         = "mlflow"
  zone         = "${var.region}-a"
  machine_type = "e2-micro"
  tags         = ["mlflow"]

  boot_disk {
    device_name = "persistent-disk-0"
    auto_delete = true
    source      = "projects/${var.project_id}/zones/${var.region}-a/disks/mlflow"
  }

  network_interface {
    network = "default"
    access_config {
      network_tier = "PREMIUM"
    }
  }

  service_account {
    email  = google_service_account.sa["mlflow-server"].email
    scopes = ["cloud-platform"]
  }

  shielded_instance_config {
    enable_secure_boot          = false
    enable_vtpm                 = true
    enable_integrity_monitoring = true
  }

  scheduling {
    automatic_restart   = true
    on_host_maintenance = "MIGRATE"
    preemptible         = false
    provisioning_model  = "STANDARD"
  }

  lifecycle {
    prevent_destroy = true
    # The image and size the disk was made from; the disk itself is what matters, and it is kept.
    ignore_changes = [boot_disk[0].initialize_params]
  }
}

# MLflow has no login, so these rules are its boundary: IAP's range may reach SSH and the UI (800),
# and everything else is denied (900), ahead of the default network's own allow rules (65534).
resource "google_compute_firewall" "allow_iap_mlflow" {
  name      = "allow-iap-mlflow"
  network   = "default"
  direction = "INGRESS"
  priority  = 800

  source_ranges = ["35.235.240.0/20"]
  target_tags   = ["mlflow"]

  allow {
    protocol = "tcp"
    ports    = ["22"]
  }
  allow {
    protocol = "tcp"
    ports    = ["5000"]
  }
}

resource "google_compute_firewall" "deny_non_iap_mlflow" {
  name      = "deny-non-iap-mlflow"
  network   = "default"
  direction = "INGRESS"
  priority  = 900

  source_ranges = ["0.0.0.0/0"]
  target_tags   = ["mlflow"]

  deny {
    protocol = "tcp"
    ports    = ["22"]
  }
  deny {
    protocol = "tcp"
    ports    = ["5000"]
  }
}
