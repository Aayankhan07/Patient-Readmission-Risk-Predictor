# ☁️ Cloud Deployment & Infrastructure Guide

This guide details instructions for deploying the containerized **Patient Readmission Risk Predictor (PRRP)** stack to local environments and public cloud infrastructures (Google Cloud Platform Cloud Run & AWS ECS Fargate) using Docker and Terraform.

---

## 1. Local Deployment with Docker Compose

The simplest way to spin up the entire PRRP platform locally is using `docker-compose.yml`.

### Prerequisites
* [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
* Docker Compose v2.0+.

### Step-by-Step Launch

```bash
# 1. Clone the repository
git clone https://github.com/Aayankhan07/Patient-Readmission-Risk-Predictor.git
cd Patient-Readmission-Risk-Predictor

# 2. Build and start all 4 container services in detached mode
docker-compose up --build -d

# 3. Verify running container status
docker-compose ps
```

### Accessing Services

| Service | Local URL | Port |
| :--- | :--- | :--- |
| **Streamlit Clinician Dashboard** | `http://localhost:8501` | `8501` |
| **FastAPI Backend & OpenAPI Specs** | `http://localhost:8000/docs` | `8000` |
| **MLflow Tracking Server** | `http://localhost:5000` | `5000` |
| **Redis Cache** | `redis://localhost:6379` | `6379` |

---

## 2. Environment Variables Configuration

Create a `.env` file in the project root to configure service parameters:

```env
# API Configuration
PORT=8000
ALLOWED_ORIGINS=*
MLFLOW_TRACKING_URI=http://mlflow:5000

# Redis Cache Configuration
USE_REDIS=true
REDIS_HOST=redis
REDIS_PORT=6379

# Audit Database Path
AUDIT_DB_PATH=data/audit_logs.db
```

---

## 3. Cloud Infrastructure as Code (Terraform)

### Option A: Google Cloud Platform (GCP Cloud Run)

The repository includes Terraform configuration files under `terraform/` for automated infrastructure provisioning on GCP Cloud Run.

#### Prerequisites
* [Google Cloud SDK](https://cloud.google.com/sdk/docs/install) installed.
* [Terraform CLI](https://developer.hashicorp.com/terraform/downloads) installed.

#### Deployment Steps

```bash
# 1. Authenticate with Google Cloud
gcloud auth login
gcloud config set project <YOUR_GCP_PROJECT_ID>

# 2. Authenticate Docker with GCP Artifact Registry
gcloud auth configure-docker us-central1-docker.pkg.dev

# 3. Build and push container images to Artifact Registry
docker build -t us-central1-docker.pkg.dev/<YOUR_GCP_PROJECT_ID>/prrp-repo/prrp-api:latest -f Dockerfile .
docker push us-central1-docker.pkg.dev/<YOUR_GCP_PROJECT_ID>/prrp-repo/prrp-api:latest

docker build -t us-central1-docker.pkg.dev/<YOUR_GCP_PROJECT_ID>/prrp-repo/prrp-dashboard:latest -f docker/Dockerfile.dashboard .
docker push us-central1-docker.pkg.dev/<YOUR_GCP_PROJECT_ID>/prrp-repo/prrp-dashboard:latest

# 4. Provision Cloud Infrastructure via Terraform
cd terraform
terraform init
terraform plan
terraform apply -auto-approve
```

---

### Option B: Amazon Web Services (AWS ECS Fargate)

For AWS deployment, PRRP microservices can be deployed to an AWS ECS Fargate cluster backed by an Application Load Balancer (ALB) and Elasticache Redis.

```bash
# 1. Login to AWS Elastic Container Registry (ECR)
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com

# 2. Push images & deploy ECS Task Definitions via AWS CLI or Terraform
```

---

## 4. Operational Maintenance & Logs

```bash
# View live logs for all microservices
docker-compose logs -f

# View live logs for FastAPI container specifically
docker-compose logs -f api

# Restart a specific microservice container
docker-compose restart api

# Stop and clean up containers and networks
docker-compose down
```
