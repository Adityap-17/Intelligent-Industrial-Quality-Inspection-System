# Progress

## Done
- [x] Planning; GPU driver verified (621.01, CUDA 13.5, RTX 3050 4 GB)
- [x] Dataset scan, duplicate grouping and split code (tested on synthetic images only)

## Pending (Phase 1)
- [x] Python 3.13.2 environment with PyTorch 2.15.0+cu132
- [ ] Install Node.js LTS (needed from Phase 6)
- [x] check_env passes on the GPU (peak 0.37 GB at batch 8)
- [x] Analysis run on the real dataset; duplicate pairs reviewed
- [x] Data loader and augmentation: tests and preview run on real data
- [ ] Analysis notebook

## Phase 2
- [x] CNN, ResNet18, training, MLflow and inference code (tested on synthetic images)
- [x] CNN and ResNet18 trained on real data; ResNet18 validation: 1 missed defect, 0 false alarms

## Phase 3
- [x] EfficientNet-B0, Grad-CAM, calibration, decision engine, test script (tested on synthetic images)
- [x] EfficientNet-B0 trained and chosen (validation: 0 missed, 0 false alarms)
- [x] Grad-CAM reviewed (6 examples); calibrated, temperature 1.0
- [x] One-time test evaluation: 195/195 correct (see reports/model_evaluation.md)

## Phase 4
- [x] Video pipeline and simulator (tested with synthetic images and a stand-in model)
- [x] Simulated video: 8 of 8 products matched

## Phase 5
- [x] Auth, roles, image inspection, history, review (tested with a stand-in model)
- [x] API image inspection works with the trained model
- [x] Video jobs, reports, dashboard figures, model info, Grad-CAM endpoint (tested with stand-ins)
- [ ] PostgreSQL and Alembic migrations

## Phase 6
- [x] Sign-in, dashboard, image inspection (type check and build pass)
- [x] Dashboard tried against the real backend
- [x] Registration, settings, collapsible sidebar (build passes; browser check pending)
- [x] Analytics, report downloads, model performance page
- [x] History with filters, paging, preview and review
- [x] Video page: upload, product and frame results, CSV download
- [ ], analytics and reports, model performance, settings
- [ ] shadcn/ui, registration screen, frontend tests

## Phase 7
- [x] Recent inspections, frontend tests, README, diagrams
- [ ] MLflow checked, screenshots, Git repository
- [ ] PostgreSQL, ONNX, Docker (optional, not started)

## UI upgrade
- [x] shadcn-style components, top bar, breadcrumbs, search, notifications, toasts, transitions (tests and build pass; browser check pending)
- [x] Colour redesign, status badges, outcome chart, Zod validation on sign-in and password forms
- [x] shadcn-style form and table components
- [x] Batch inspection with summary and CSV (tests and build pass; browser check pending)

## Decisions
- Portfolio (non-commercial) use
- Video: simulated from held-out images, clearly labelled

## Limitations so far
- Brightness differs by class (mean 138.6 defective, 149.0 OK)
- No part IDs, so related photos of one part may cross splits
