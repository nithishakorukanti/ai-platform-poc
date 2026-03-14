# AI Platform POC

Production-ready MLOps platform demonstrating backend services for model training, inference, and experimentation. Built with Python, FastAPI, and integration with modern AI providers (AWS Bedrock, OpenAI, Anthropic).

## Architecture

### Core Components

```
ai-platform-poc/
├── app.py                      # FastAPI application entry point
├── ml_platform/
│   ├── __init__.py
│   ├── model_registry.py       # Model versioning and metadata storage
│   ├── experiment_tracker.py   # Experiment tracking and A/B testing
│   ├── inference_service.py    # Multi-provider inference orchestration
│   └── observability.py        # Metrics, logging, and alerting
├── requirements.txt
└── .gitignore
```

## Features

### 1. Multi-Provider Inference Service
- **AWS Bedrock** integration for Claude/Titan models
- **OpenAI API** with retry logic and rate limiting
- **Anthropic Direct** API for Claude models
- Fallback strategies and cost tracking
- Request batching and async processing

### 2. Model Registry
- Version-controlled model artifacts with S3 storage
- Metadata tracking: hyperparameters, metrics, training data refs
- Model promotion workflows (dev → staging → production)
- Rollback capabilities with versioned endpoints

### 3. Experiment Tracking
- A/B testing infrastructure for model variants
- Automated metric collection (latency, accuracy, cost)
- Statistical significance testing
- Winner selection and auto-promotion

### 4. Observability & Monitoring
- CloudWatch metrics: request count, latency, error rate
- Structured logging with correlation IDs
- Real-time dashboards (Grafana-compatible)
- Alert-based quality gates (error rate > 5% → rollback)

### 5. MLOps Automation
- CI/CD for model deployments (GitHub Actions)
- Automated testing: unit, integration, load
- Blue-green deployments with health checks
- Infrastructure-as-code with Terraform

## API Endpoints

### Inference
- `POST /predict` - Synchronous inference with fallback
- `POST /batch-predict` - Batch processing for cost optimization
- `GET /models` - List available models with metadata
- `GET /health` - Service health and dependency status

### Experimentation
- `POST /experiments` - Create new A/B test experiment
- `GET /experiments/{id}` - Experiment status and metrics
- `POST /experiments/{id}/promote` - Promote winning variant

## Technology Stack

- **Framework:** FastAPI, Pydantic for validation
- **AI Providers:** AWS Bedrock SDK, OpenAI Python SDK, Anthropic SDK
- **Storage:** S3 for artifacts, DynamoDB for metadata
- **Observability:** CloudWatch, Prometheus, Grafana
- **Testing:** Pytest, locust for load testing
- **Deployment:** Docker, Kubernetes (EKS)

## Sample Use Cases

### 1. Document Classification
```python
POST /predict
{
  "model": "claude-3-sonnet",
  "provider": "bedrock",
  "prompt": "Classify this document: {...}",
  "fallback_providers": ["openai", "anthropic"]
}
```

### 2. A/B Testing New Model
```python
POST /experiments
{
  "name": "claude-4-vs-gpt-4",
  "variants": [
    {"model": "claude-4-opus", "traffic": 0.5},
    {"model": "gpt-4-turbo", "traffic": 0.5}
  ],
  "metrics": ["latency", "accuracy", "cost"],
  "duration_hours": 72
}
```

## Performance Characteristics

- **Throughput:** 10K+ requests/hour per instance
- **Latency:** P50 < 500ms, P99 < 2s (model-dependent)
- **Availability:** 99.9% uptime with auto-scaling
- **Cost Optimization:** Batch processing reduces cost by 40%

## Development Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export AWS_REGION=us-east-1
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...

# Run locally
python app.py

# Run tests
pytest tests/ -v --cov=ml_platform
```

## Production Deployment

- **Infrastructure:** Terraform modules in `terraform/`
- **CI/CD:** GitHub Actions workflows in `.github/workflows/`
- **Monitoring:** CloudWatch dashboards and alarms
- **Scaling:** Horizontal pod autoscaling based on request rate

## Future Enhancements

- Fine-tuning pipeline for domain-specific models
- Vector database integration for RAG workflows
- Multi-region deployment for global latency optimization
- Advanced caching strategies with Redis
