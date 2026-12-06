provider "google" {
  project = var.project_id
  region  = var.region
}

variable "project_id" {
  type        = string
  description = "The GCP project ID to deploy resources to."
}

variable "region" {
  type        = string
  default     = "us-central1"
  description = "Target deployment region."
}

variable "api_image" {
  type        = string
  description = "Container image URI for the FastAPI server."
}

variable "dashboard_image" {
  type        = string
  description = "Container image URI for the Streamlit dashboard."
}

# 1. GCS Bucket for MLflow artifacts store
resource "google_storage_bucket" "mlflow_artifacts" {
  name          = "${var.project_id}-mlflow-artifacts"
  location      = var.region
  force_destroy = true

  uniform_bucket_level_access = true
}

# 2. Artifact Registry for Container Storage
resource "google_artifact_registry_repository" "prrp_registry" {
  location      = var.region
  repository_id = "prrp-repository"
  description   = "Docker repository for Patient Readmission Risk Predictor services"
  format        = "DOCKER"
}

# 3. Cloud Run Service for FastAPI API
resource "google_cloud_run_v2_service" "api_service" {
  name     = "prrp-api"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    containers {
      image = var.api_image
      ports {
        container_port = 8000
      }
      env {
        # TODO: this must point at a reachable MLflow server, not localhost.
        # Options: a managed MLflow service, or the Cloud Run API service itself
        # if it also serves MLflow tracking. Currently this value is unreachable
        # in a deployed Cloud Run container.
        name  = "MLFLOW_TRACKING_URI"
        value = "http://mlflow:5000" # replace with real remote MLflow URL before deploying
      }
      env {
        name  = "ALLOWED_ORIGINS"
        value = "*" # TODO: restrict to the deployed dashboard URL in production
      }
      # TODO: this service currently has no Redis dependency declared in the
      # Terraform config, but the API's ModelState still references REDIS_HOST.
      # If Redis caching is required, provision Cloud Memorystore/redis and set
      # REDIS_HOST here. Otherwise disable Redis in the API config.
      resources {
        limits = {
          cpu    = "2"
          memory = "2Gi"
        }
      }
    }
  }
}

# 4. Cloud Run Service for Streamlit Dashboard
resource "google_cloud_run_v2_service" "dashboard_service" {
  name     = "prrp-dashboard"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    containers {
      image = var.dashboard_image
      ports {
        container_port = 8501
      }
      env {
        name  = "API_URL"
        value = google_cloud_run_v2_service.api_service.uri
      }
      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
      }
    }
  }
}

# 5. Allow Public Access to Dashboard Service
# TODO: public invoker is fine for a demo dashboard, but a clinical tool should
# authenticate users before showing predictions. Add Sign-in/Session checks
# before exposing this publicly.
resource "google_cloud_run_v2_service_iam_member" "public_dashboard" {
  name     = google_cloud_run_v2_service.dashboard_service.name
  location = google_cloud_run_v2_service.dashboard_service.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# 6. Allow Public Access to API Service
# TODO: this makes the prediction API publicly reachable with no auth. For any
# real use, authenticate requests (e.g. via the dashboard session) and restrict
# this to the dashboard service account / identity, not allUsers.
resource "google_cloud_run_v2_service_iam_member" "public_api" {
  name     = google_cloud_run_v2_service.api_service.name
  location = google_cloud_run_v2_service.api_service.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# TODO / known gaps in this configuration:
#  - No Redis provisioned (API references REDIS_HOST; caching will fall back
#    to in-memory if Redis is absent).
#  - No cross-service secrets management (MLFLOW_TRACKING_URI, model registry
#    credentials, audit DB path) — these should be set via Terraform
#    google_cloud_run_v2_service template env or Secret Manager, not committed
#    values.
#  - No domain / HTTPS custom domain mapping (services are reachable at the
#    default *.run.app URLs only).
#  - No GPU or specialized hardware requested (not needed for inference on this
#    model, but worth re-evaluating if a larger model is deployed).
#  - This Terraform is a partial GCP Cloud Run sketch; it is not a complete
#    production infrastructure definition. The local docker-compose.yml is the
#    primary local development orchestrator.

output "api_uri" {
  value       = google_cloud_run_v2_service.api_service.uri
  description = "The URI of the Cloud Run API service."
}

output "dashboard_uri" {
  value       = google_cloud_run_v2_service.dashboard_service.uri
  description = "The URL to access the Streamlit Dashboard."
}
