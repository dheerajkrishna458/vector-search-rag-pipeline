# ML Model Deployment Runbook

## Scope
This runbook covers the end-to-end process for deploying machine learning models
to production, including containerization, serving, monitoring, and rollback.

## Pre-Deployment Checklist
1. Model has passed all validation tests in staging
2. Feature store features are registered and versioned
3. Data quality checks pass on training and inference data
4. Model performance exceeds baseline thresholds
5. A/B test configuration is defined (if applicable)

## Deployment Steps

### Step 1: Containerize the Model
- Package model artifacts with FastAPI serving layer
- Build Docker container with all dependencies pinned
- Push to container registry (ACR / ECR)
- Run smoke tests on containerized endpoint

### Step 2: Deploy to Kubernetes
- Deploy to AKS (Azure Kubernetes Service) using Helm charts
- Configure auto-scaling policies (min 2, max 10 pods)
- Set resource limits (CPU: 2 cores, Memory: 4Gi per pod)
- Enable health check probes (liveness + readiness)

### Step 3: Traffic Management
- Deploy new version alongside existing (blue-green)
- Route 10% traffic to new version initially
- Monitor error rates and latency for 24 hours
- Gradually increase traffic to 100% if metrics are healthy

### Step 4: Monitoring Setup
- Configure Azure Monitor alerts for:
  - P95 latency > 200ms
  - Error rate > 1%
  - Pod restart count > 3
- Set up data drift detection (daily feature distribution checks)
- Enable circuit-breaker logic for upstream failures

## Rollback Procedure
1. Switch traffic back to previous version via Kubernetes service
2. Investigate root cause using application logs
3. File incident report with timeline and impact analysis
4. Schedule post-mortem within 48 hours
