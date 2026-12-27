# Architecture

```mermaid
flowchart LR
  UI[React + TypeScript] -->|REST + JWT| API[FastAPI]
  API --> ENG[Decision engine]
  API --> VID[Video pipeline]
  VID --> ENG
  ENG --> CLF[EfficientNet-B0 + Grad-CAM]
  ENG --> SIM[Similarity check]
  API --> DB[(SQLite)]
  API --> FS[File storage]
  subgraph Offline
    DATA[Images] --> SPLIT[Split manifest] --> TRAIN[Training + MLflow] --> MODELS[models/]
  end
  MODELS --> ENG
```

# Database

```mermaid
erDiagram
  users ||--o{ inspections : makes
  media ||--|| inspections : has
  model_versions ||--o{ inspections : produced
  inspections ||--o{ reviews : "corrected by"
  users ||--o{ reviews : writes
  users ||--o{ video_jobs : uploads
  users ||--o{ inspection_reports : generates
  users { int id  string email  string password_hash  string role }
  inspections { int id  string status  float defect_probability  json details  datetime created_at }
  reviews { int id  string status  string comment }
  media { int id  string stored_name  string original_name  int size_bytes }
  model_versions { int id  string version }
  video_jobs { int id  string status  json result }
  inspection_reports { int id  string kind  int rows }
```
