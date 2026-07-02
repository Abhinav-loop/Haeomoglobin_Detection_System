# Hemoglobin Detection System

AI-based, non-invasive anemia detection from conjunctiva (eye) images, with a full DevOps pipeline.

## Project Structure
```
AnemiaDetection/
├── backend/                 # Flask API + ML models
│   ├── app.py
│   ├── ml_model.py
│   ├── image_processing.py
│   ├── train_model.py
│   ├── test_app.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/                 # Static HTML/CSS/JS dashboard
│   ├── index.html
│   ├── style.css
│   ├── script.js
│   ├── nginx.conf
│   └── Dockerfile
├── .github/workflows/ci-cd.yml
├── docker-compose.yml
├── render.yaml
└── .gitignore
```

## Run locally (no Docker)
```bash
cd backend
pip install -r requirements.txt
python train_model.py     # generates hb_model.pkl / condition_model.pkl
python app.py              # runs on http://localhost:5000

# in another terminal
cd frontend
python -m http.server 8080
```

## Run with Docker Compose (recommended)
```bash
docker compose up --build
# frontend: http://localhost:8080
# backend:  http://localhost:5000/health
```

## DevOps pipeline overview
1. **Version control** — Git & GitHub, feature branches merged into `main`.
2. **CI (GitHub Actions)** — on every push/PR: installs deps, lints with flake8, trains a model for test fixtures, runs `pytest`.
3. **Containerization (Docker)** — multi-stage Dockerfile for backend (slim runtime, non-root user, healthcheck) and an nginx-based image for the static frontend.
4. **CD (GitHub Actions)** — on push to `main`: builds and pushes both images to Docker Hub tagged `latest` and with the commit SHA, then triggers Render deploy hooks.
5. **Deployment** — `render.yaml` defines both services as Docker-based web services on Render, each with a health check path.
6. **Docker Compose** — for local/dev orchestration of both containers together with a shared network and a named volume for uploads.

## Required GitHub secrets (for the CI/CD workflow)
| Secret | Purpose |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub account |
| `DOCKERHUB_TOKEN` | Docker Hub access token |
| `RENDER_DEPLOY_HOOK_BACKEND` | Render deploy hook URL for backend service |
| `RENDER_DEPLOY_HOOK_FRONTEND` | Render deploy hook URL for frontend service |

## Notes
- If `hb_model.pkl` / `condition_model.pkl` aren't present, `ml_model.py` falls back to a heuristic so the API and CI tests still work without the trained artifacts.
- `train_model.py` will auto-generate synthetic training data if `patient_records.csv` isn't found, so CI can always produce fresh model files.
