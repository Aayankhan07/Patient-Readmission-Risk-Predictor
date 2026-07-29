# Patient Readmission Risk Predictor: Cloud Deployment Guide

This document outlines the step-by-step instructions to deploy the containerized PRRP stack (FastAPI serving layer, Streamlit clinician UI, and MLflow tracking server) to public cloud infrastructures.

---

## 1. Deployment Architecture

The production deployment pattern decouples state management from compute nodes:

```
  ┌────────────────────────────────────────────────────────┐
  │                   PUBLIC CLOUD NETWORK                 │
  │                                                        │
  │   ┌─────────────────────┐        ┌─────────────────┐   │
  │   │ Streamlit Dashboard │ ─────▶ │   FastAPI API   │   │
  │   │   (Cloud Run/ECS)   │        │ (Cloud Run/ECS) │   │
  │   └─────────────────────┘        └────────┬────────┘   │
  │                                           │            │
  │                                           ▼            │
  │                                  ┌─────────────────┐   │
  │                                  │   Redis Cache   │   │
  │                                  │  (Memorystore/  │   │
  │                                  │   ElastiCache)  │   │
  │                                  └─────────────────┘   │
  │                                           │            │
  │                                           ▼            │
  │                                  ┌─────────────────┐   │
  │                                  │ Cloud Storage/  │   │
  │                                  │    S3 Bucket    │   │
  │                                  │ (MLflow store)  │   │
  │                                  └─────────────────┘   │
  └────────────────────────────────────────────────────────┘
```

---

## 2. Option A: Google Cloud Platform (GCP Cloud Run) - Recommended

### Prerequisites
* [Google Cloud SDK](https://cloud.google.com/sdk/docs/install) installed and authenticated.
* Terraform installed locally.

### Step 1: Authenticate and Configure GCP
```bash
# Log in to Google Cloud
gcloud auth login

# Set your active GCP Project
gcloud config set project <YOUR_PROJECT_ID>

# Enable required cloud resource APIs
gcloud services enable run.googleapis.com \
                       artifactregistry.googleapis.com \
                       storage.googleapis.com
```

### Step 2: Build and Push Docker Images
We will use GCP Artifact Registry to host our container builds.

```bash
# Create Artifact Registry Repository in your region (e.g. us-central1)
gcloud artifacts repositories create prrp-repository \
    --repository-format=docker \
    --location=us-central1 \
    --description="Docker repository for PRRP"

# Authenticate local Docker daemon to the GCP registry
gcloud auth configure-docker us-central1-docker.pkg.dev

# Build images
docker build -t us-central1-docker.pkg.dev/<YOUR_PROJECT_ID>/prrp-repository/api:latest -f docker/Dockerfile.api .
docker build -t us-central1-docker.pkg.dev/<YOUR_PROJECT_ID>/prrp-repository/dashboard:latest -f docker/Dockerfile.dashboard .

# Push images to Artifact Registry
docker push us-central1-docker.pkg.dev/<YOUR_PROJECT_ID>/prrp-repository/api:latest
docker push us-central1-docker.pkg.dev/<YOUR_PROJECT_ID>/prrp-repository/dashboard:latest
```

### Step 3: Provision Infrastructure via Terraform
Navigate to the `terraform/` directory:

```bash
# Initialize Terraform
terraform init

# Plan deployment and review resources to build
terraform plan -var="project_id=<YOUR_PROJECT_ID>" \
               -var="api_image=us-central1-docker.pkg.dev/<YOUR_PROJECT_ID>/prrp-repository/api:latest" \
               -var="dashboard_image=us-central1-docker.pkg.dev/<YOUR_PROJECT_ID>/prrp-repository/dashboard:latest"

# Apply configuration
terraform apply -var="project_id=<YOUR_PROJECT_ID>" \
                -var="api_image=us-central1-docker.pkg.dev/<YOUR_PROJECT_ID>/prrp-repository/api:latest" \
                -var="dashboard_image=us-central1-docker.pkg.dev/<YOUR_PROJECT_ID>/prrp-repository/dashboard:latest"
```

Once completed, Terraform outputs the public endpoints for the FastAPI and Streamlit dashboard.

---

## 3. Option B: Amazon Web Services (AWS ECS Fargate)

### Step 1: Create ECR Repositories and Push Containers
```bash
# Retrieve login credentials and authenticate Docker
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <YOUR_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com

# Create Repositories
aws ecr create-repository --repository-name prrp-api --region us-east-1
aws ecr create-repository --repository-name prrp-dashboard --region us-east-1

# Tag and Push
docker tag prrp-api:latest <YOUR_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/prrp-api:latest
docker push <YOUR_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/prrp-api:latest

docker tag prrp-dashboard:latest <YOUR_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/prrp-dashboard:latest
docker push <YOUR_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/prrp-dashboard:latest
```

### Step 2: Configure Task Definitions and Launch Fargate Tasks
1. Create an **S3 Bucket** to act as the persistent artifact store:
   `aws s3 mb s3://<YOUR_ACCOUNT_ID>-mlflow-artifacts`
2. Spin up an **ElastiCache (Redis)** node to handle async LIME/SHAP serialization.
3. Configure the Task Definition for `prrp-api` mapping environment variable `MLFLOW_TRACKING_URI` to your remote server and `ALLOWED_ORIGINS` to the public ECS service ALB.
4. Deploy public facing `prrp-dashboard` Task behind an Application Load Balancer (ALB).

---

## 4. Production Security & Secrets Checklist
* **CORS Restrict**: Ensure `ALLOWED_ORIGINS` env variable inside API container matches the dashboard's domain origin. Avoid wildcards (`*`) in production.
* **Sensitive Details**: Store database credentials and MLflow tracking headers using GCP Secret Manager or AWS Secrets Manager rather than embedding them directly in task environments.
