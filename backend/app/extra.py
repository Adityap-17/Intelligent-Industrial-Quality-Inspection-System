"""Video jobs, reports, analytics, model information and Grad-CAM."""
import csv
import io
import json
import os
import uuid
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import BackgroundTasks, Depends, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.app.db import Inspection, Report, User, VideoJob

VIDEO_TYPES = {".mp4", ".avi", ".mov"}


def add_routes(app, c):
    max_video = int(os.getenv("MAX_VIDEO_MB", "100")) * 1024 * 1024
    with Session(c.engine) as s:  # jobs cut off by a restart (single process)
        s.execute(update(VideoJob).where(VideoJob.status == "processing")
                  .values(status="failed", result={"error": "server restarted"}))
        s.commit()

    def rows_for(s, user, date_from=None, date_to=None, model_version=None):
        query = select(Inspection).order_by(Inspection.id)
        if user.role == "inspector":
            query = query.where(Inspection.user_id == user.id)
        items = [c.show(i) for i in s.scalars(query)]
        return [r for r in items  # dates are UTC
                if (not date_from or r["created_at"][:10] >= str(date_from))
                and (not date_to or r["created_at"][:10] <= str(date_to))
                and (not model_version or r["model_version"] == model_version)]

    @app.get("/analytics/summary")
    def summary(date_from: date | None = None, date_to: date | None = None,
                model_version: str | None = None,
                s: Session = Depends(c.session), user: User = Depends(c.user)):
        items = rows_for(s, user, date_from, date_to, model_version)
        counts = Counter(r["final_status"] for r in items)
        daily = {}
        for r in items:
            daily.setdefault(r["created_at"][:10], Counter())[r["final_status"]] += 1
        return {"total": len(items), "accepted": counts["accepted"],
                "defective": counts["defective"],
                "manual_review": counts["manual_review"],
                "defect_rate": counts["defective"] / len(items) if items else None,
                "daily": [{"date": d, **v} for d, v in sorted(daily.items())]}

    def record(s, user, kind, count):
        s.add(Report(user_id=user.id, kind=kind, rows=count))
        s.commit()

    def attachment(data, kind, media):
        return Response(data, media_type=media, headers={
            "Content-Disposition": f"attachment; filename=inspections.{kind}"})

    columns = ["id", "created_at", "model_status", "final_status",
               "defect_probability", "model_version", "review_comment"]

    @app.get("/reports/inspections.csv")
    def csv_report(s: Session = Depends(c.session), user: User = Depends(c.user)):
        items, out = rows_for(s, user), io.StringIO()
        writer = csv.writer(out)
        writer.writerow(columns)
        for r in items:  # a leading quote stops spreadsheet formula injection
            writer.writerow([f"'{v}" if str(v).startswith(("=", "+", "-", "@", "\t", "\r"))
                             else v for v in (r[k] for k in columns)])
        record(s, user, "csv", len(items))
        return attachment(out.getvalue(), "csv", "text/csv")

    @app.get("/reports/inspections.pdf")
    def pdf_report(s: Session = Depends(c.session), user: User = Depends(c.user)):
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Table
        items, out = rows_for(s, user), io.BytesIO()
        styles = getSampleStyleSheet()
        counts = Counter(r["final_status"] for r in items)
        table = [["ID", "Date (UTC)", "Model", "Final", "P(defect)"]] + [
            [r["id"], r["created_at"][:19], r["model_status"], r["final_status"],
             f"{r['defect_probability']:.3f}"] for r in items]
        SimpleDocTemplate(out).build([
            Paragraph("Inspection report", styles["Title"]),
            Paragraph(f"Total {len(items)}; " + ", ".join(
                f"{k}: {v}" for k, v in counts.items()), styles["Normal"]),
            Table(table, repeatRows=1)])
        record(s, user, "pdf", len(items))
        return attachment(out.getvalue(), "pdf", "application/pdf")

    @app.get("/models/active")
    def active_model(_: User = Depends(c.user)):
        folder = Path(os.getenv("MODEL_DIR", "models/efficientnet_b0"))
        info = folder / "metadata.json"
        if not info.is_file():
            raise HTTPException(503, "Model not ready")
        test = Path("reports") / f"final_test_{folder.name}.json"
        return {"validation": json.loads(info.read_text(encoding="utf-8")),
                "test": json.loads(test.read_text(encoding="utf-8"))
                if test.is_file() else None}

    @app.get("/models")
    def all_models(_: User = Depends(c.user)):
        active = Path(os.getenv("MODEL_DIR", "models/efficientnet_b0"))
        compared = []
        for info in sorted(active.parent.glob("*/metadata.json")):
            data = json.loads(info.read_text(encoding="utf-8"))
            compared.append({"name": info.parent.name,
                             "active": info.parent.name == active.name,
                             "validation": data.get("validation_metrics")})
        splits = Path("datasets/metadata/splits.csv")
        counts = Counter()
        if splits.is_file():
            with splits.open(encoding="utf-8") as f:
                counts = Counter((r["split"], r["label"]) for r in csv.DictReader(f))
        return {"models": compared, "dataset": [
            {"split": a, "label": b, "images": n} for (a, b), n in sorted(counts.items())]}

    @app.get("/models/active/plots/{name}")
    def plot(name: Literal["confusion_matrix", "roc_curve", "curves"],
             _: User = Depends(c.user)):
        path = Path(os.getenv("MODEL_DIR", "models/efficientnet_b0")) / f"{name}.png"
        if not path.is_file():
            raise HTTPException(404, "Plot not found")
        return FileResponse(path)

    @app.get("/inspections/{inspection_id}/explanation")
    def explanation(inspection_id: int, s: Session = Depends(c.session),
                    user: User = Depends(c.user)):
        import matplotlib
        from ml.evaluation.gradcam import grad_cam
        item = c.visible(s, user, inspection_id)
        if c.model is None:
            raise HTTPException(503, "Model not ready")
        if item.details["model_version"] != "{model}@{trained_at}".format(
                **c.model.classifier.info):
            raise HTTPException(409, "Made by a different model version")
        path = c.image_path(s, item)
        with c.lock:
            heat, _, _ = grad_cam(c.model.classifier, path)
        with Image.open(path) as image:
            base = np.asarray(image.convert("L").resize(heat.shape[::-1]).convert("RGB"))
        colour = matplotlib.colormaps["jet"](heat)[..., :3] * 255
        out = io.BytesIO()
        Image.fromarray((0.6 * base + 0.4 * colour).astype(np.uint8)).save(out, "PNG")
        return Response(out.getvalue(), media_type="image/png")

    def run_job(job_id, video, folder, simulated, frame_interval):
        from video_processing.pipeline import inspect_video
        import yaml
        try:
            settings = yaml.safe_load(Path("configs/video.yaml").read_text("utf-8"))
            settings["frame_interval"] = frame_interval
            with c.lock:
                result = inspect_video(video, c.model, settings, folder)
            result["simulated"] = simulated
            for name in ("products", "frames"):
                file = folder / f"{name}.csv"
                with file.open(encoding="utf-8") as f:
                    result[f"{name[:-1]}_results"] = [
                        {k: v for k, v in r.items() if k != "path"}
                        for r in csv.DictReader(f) if None not in r]
            status = "done"
        except Exception as error:
            status, result = "failed", {"error": type(error).__name__}
        with Session(c.engine) as s:
            job = s.get(VideoJob, job_id)
            job.status, job.result = status, result
            s.commit()

    @app.post("/videos", status_code=202)
    def upload_video(file: UploadFile, tasks: BackgroundTasks,
                     simulated: bool = Form(False),
                     frame_interval: int = Form(5, ge=1, le=15),
                     s: Session = Depends(c.session), user: User = Depends(c.user)):
        if c.model is None:
            raise HTTPException(503, "Model not ready")
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in VIDEO_TYPES:
            raise HTTPException(415, "Upload an MP4, AVI or MOV video")
        data = file.file.read(max_video + 1)
        if len(data) > max_video:
            raise HTTPException(413, "File too large")
        folder = c.folder / "video" / uuid.uuid4().hex
        folder.mkdir(parents=True)
        video = folder / f"input{suffix}"
        video.write_bytes(data)
        job = VideoJob(user_id=user.id, folder=folder.name)
        s.add(job)
        s.commit()
        tasks.add_task(run_job, job.id, video, folder, simulated, frame_interval)
        return {"id": job.id, "status": job.status}

    def own_job(s, user, job_id):
        job = s.get(VideoJob, job_id)
        if job is None or (user.role == "inspector" and job.user_id != user.id):
            raise HTTPException(404, "Video not found")
        return job

    @app.get("/videos/{job_id}")
    def video_status(job_id: int, s: Session = Depends(c.session),
                     user: User = Depends(c.user)):
        job = own_job(s, user, job_id)
        return {"id": job.id, "status": job.status, "result": job.result}

    @app.get("/videos/{job_id}/frames/{frame}")
    def frame_image(job_id: int, frame: int, s: Session = Depends(c.session),
                    user: User = Depends(c.user)):
        job = own_job(s, user, job_id)
        path = c.folder / "video" / job.folder / "frames" / f"frame_{frame:06d}.png"
        if not path.is_file():
            raise HTTPException(404, "No such frame")
        return FileResponse(path)

    @app.get("/videos/{job_id}/gallery")
    def gallery(job_id: int, s: Session = Depends(c.session),
                user: User = Depends(c.user)):
        path = c.folder / "video" / own_job(s, user, job_id).folder / "gallery.png"
        if not path.is_file():
            raise HTTPException(404, "No gallery")
        return FileResponse(path)
