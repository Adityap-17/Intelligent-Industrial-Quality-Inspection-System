# Intelligent Industrial Quality Inspection System

Classifies top-view casting (pump impeller) images as OK or defective, sends
unclear or unfamiliar images to manual review, and records human corrections.
React + TypeScript frontend, FastAPI backend, PyTorch model.

## Results
EfficientNet-B0 on 195 held-out images: 117/117 defective caught, 78/78 OK
accepted. With this sample size the true miss rate could be up to 3.2%.
Details: [reports/model_evaluation.md](reports/model_evaluation.md).
Design: [docs/architecture.md](docs/architecture.md).

## Requirements
Windows, Python 3.13 (tested), Node.js 22.12+, NVIDIA GPU optional (RTX 3050 4 GB used).

## Setup (PowerShell, project folder)
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install "torch==2.15.*" torchvision --index-url https://download.pytorch.org/whl/cu132
    pip install -r requirements.txt
    python -m scripts.check_env        # ends with: Training step: OK

## Data
Download "casting product image data for quality inspection" from Kaggle
(ravirajsinh45) and place `casting_512x512` in `datasets\raw\`.
Check the dataset licence before redistributing images or weights.

## Train and evaluate
    python -m scripts.analyze_dataset          # 910 / 195 / 195 split
    python -m ml.classification.train --model cnn
    python -m ml.classification.train --model resnet18
    python -m ml.classification.train --model efficientnet_b0
    python -m ml.evaluation.compare
    python -m ml.evaluation.calibrate --model-dir models/efficientnet_b0
    python -m ml.evaluation.final_test --model-dir models/efficientnet_b0   # once only
    mlflow ui --backend-store-uri sqlite:///mlflow.db

## Inference
    python -m ml.inference.decision --model-dir models/efficientnet_b0 <image>
    python -m video_processing.simulate
    python -m video_processing.pipeline datasets/processed/simulated_conveyor.mp4 --model-dir models/efficientnet_b0

## Run the app
    Copy-Item .env.example .env        # then set SECRET_KEY to 32+ random characters
    uvicorn backend.app.main:create_app --factory
Second terminal:

    cd frontend
    npm install
    npm run dev

Open http://localhost:5173 and create an account. To make it an admin:

    python -m backend.app.make_admin <your-email>

API documentation: http://127.0.0.1:8000/docs

## Tests
    python -m pytest -q          # 32 passed
    cd frontend; npm test        # 6 passed

## Limitations
- One part type and camera setup. Other parts or lighting are untested.
- No part IDs, so photos of one part may appear in different splits.
- Binary labels only: no defect types, boxes or segmentation masks.
- Video is frame-by-frame inference, tested on a simulated video only. No
  tracker: one part at a time with gaps between parts.
- Grad-CAM shows influence, not defect outlines.
- Video jobs run inside the API process. SQLite only.

## Future work
PostgreSQL with Alembic, ONNX Runtime, Docker, DVC, more shadcn/ui
components and frontend tests, real production footage, and data with defect annotations.
