"""Run: uvicorn backend.app.main:create_app --factory"""
import io
import json
import os
import threading
import uuid
from datetime import date, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from backend.app.db import Base, Inspection, Media, ModelVersion, Review, User, now
from backend.app.extra import add_routes

hasher = PasswordHasher()
DUMMY_HASH = hasher.hash("timing-equaliser")


class Register(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    password: str = Field(min_length=10, max_length=128)


class RoleChange(BaseModel):
    role: Literal["inspector", "reviewer", "admin"]


class PasswordChange(BaseModel):
    current: str = Field(max_length=128)
    new: str = Field(min_length=10, max_length=128)


class Thresholds(BaseModel):
    accept_below: float = Field(ge=0, le=0.5)
    defective_above: float = Field(gt=0.5, le=1)


class ReviewIn(BaseModel):
    status: Literal["accepted", "defective"]
    comment: str = Field(default="", max_length=500)


def load_model():
    from ml.inference.decision import InspectionEngine, load_rules
    from ml.inference.predict import ModelNotReady
    try:
        return InspectionEngine(os.getenv("MODEL_DIR", "models/efficientnet_b0"),
                                load_rules())
    except ModelNotReady:
        return None


def create_app(model=None, database_url: str | None = None,
               storage: str | None = None, secret: str | None = None) -> FastAPI:
    load_dotenv()
    secret = secret or os.getenv("SECRET_KEY", "")
    if len(secret) < 32 or secret.startswith("replace-with"):
        raise RuntimeError("Set a random SECRET_KEY (32+ characters) in .env")
    database_url = database_url or os.getenv("DATABASE_URL", "sqlite:///inspection.db")
    folder = Path(storage or os.getenv("STORAGE_DIR", "storage"))
    folder.mkdir(parents=True, exist_ok=True)
    max_bytes = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
    engine = create_engine(database_url)
    Base.metadata.create_all(engine)
    model = model or load_model()
    saved_rules = folder / "rules.json"  # thresholds changed in Settings
    if saved_rules.is_file() and hasattr(model, "rules"):
        model.rules.update(json.loads(saved_rules.read_text(encoding="utf-8")))
    lock = threading.Lock()  # one GPU job at a time
    oauth = OAuth2PasswordBearer(tokenUrl="auth/login")

    app = FastAPI(title="Quality Inspection API")
    app.add_middleware(CORSMiddleware, allow_methods=["*"], allow_headers=["*"],
                       allow_origins=os.getenv("CORS_ORIGINS",
                                               "http://localhost:5173").split(","))

    def session():
        with Session(engine) as s:
            yield s

    def current_user(token: str = Depends(oauth), s: Session = Depends(session)) -> User:
        try:
            claims = jwt.decode(token, secret, algorithms=["HS256"],
                                options={"require": ["exp", "sub"]})
            user = s.get(User, int(claims["sub"]))
        except (jwt.InvalidTokenError, ValueError):
            user = None
        if user is None:
            raise HTTPException(401, "Invalid or expired token")
        return user

    def require(*roles):
        def check(user: User = Depends(current_user)) -> User:
            if user.role not in roles:
                raise HTTPException(403, "Not allowed for your role")
            return user
        return check

    def visible(s: Session, user: User, inspection_id: int) -> Inspection:
        item = s.get(Inspection, inspection_id)
        if item is None or (user.role == "inspector" and item.user_id != user.id):
            raise HTTPException(404, "Inspection not found")
        return item

    def show(item: Inspection) -> dict:
        review = item.reviews[-1] if item.reviews else None
        return {"id": item.id, "file_name": item.media.original_name, "model_status": item.status, "reason": item.reason,
                "defect_probability": item.defect_probability,
                "reviewed_status": review.status if review else None,
                "review_comment": review.comment if review else None,
                "final_status": review.status if review else item.status,
                "model_version": item.details["model_version"],
                "created_at": item.created_at.replace(tzinfo=timezone.utc).isoformat()}

    @app.get("/health")
    def health():
        return {"status": "ok", "model_ready": model is not None}

    @app.post("/auth/register", status_code=201)
    def register(body: Register, s: Session = Depends(session)):
        email = body.email.lower()
        if s.scalar(select(User).where(User.email == email)):
            raise HTTPException(409, "Email already registered")
        user = User(email=email, password_hash=hasher.hash(body.password))
        s.add(user)
        s.commit()
        return {"id": user.id, "email": user.email, "role": user.role}

    @app.post("/auth/login")
    def login(form: OAuth2PasswordRequestForm = Depends(),
              s: Session = Depends(session)):
        user = s.scalar(select(User).where(User.email == form.username.lower()))
        try:
            hasher.verify(user.password_hash if user else DUMMY_HASH, form.password)
        except VerifyMismatchError:
            user = None
        if user is None:
            raise HTTPException(401, "Wrong email or password")
        token = jwt.encode({"sub": str(user.id), "exp": now() + timedelta(hours=8)},
                           secret, algorithm="HS256")
        return {"access_token": token, "token_type": "bearer"}

    @app.get("/auth/me")
    def me(user: User = Depends(current_user)):
        return {"id": user.id, "email": user.email, "role": user.role}

    @app.post("/auth/password")
    def change_password(body: PasswordChange, s: Session = Depends(session),
                        user: User = Depends(current_user)):
        try:
            hasher.verify(user.password_hash, body.current)
        except VerifyMismatchError:
            raise HTTPException(400, "Current password is wrong")
        user.password_hash = hasher.hash(body.new)
        s.commit()
        return {"changed": True}

    def current_thresholds() -> dict:
        if not hasattr(model, "rules"):
            raise HTTPException(503, "Model not ready")
        return {k: model.rules[k] for k in ("accept_below", "defective_above")}

    @app.get("/settings/thresholds")
    def get_thresholds(_: User = Depends(current_user)):
        return current_thresholds()

    @app.put("/settings/thresholds")
    def set_thresholds(body: Thresholds, _: User = Depends(require("admin"))):
        current_thresholds()
        with lock:
            model.rules.update(body.model_dump())
            saved_rules.write_text(json.dumps(body.model_dump()), encoding="utf-8")
        return current_thresholds()

    @app.patch("/users/{user_id}/role")
    def set_role(user_id: int, body: RoleChange, s: Session = Depends(session),
                 _: User = Depends(require("admin"))):
        target = s.get(User, user_id)
        if target is None:
            raise HTTPException(404, "User not found")
        target.role = body.role
        s.commit()
        return {"id": target.id, "role": target.role}

    @app.post("/inspections", status_code=201)
    def inspect(file: UploadFile, s: Session = Depends(session),
                user: User = Depends(current_user)):
        if model is None:
            raise HTTPException(503, "Model not ready")
        data = file.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, "File too large")
        try:
            with Image.open(io.BytesIO(data)) as image:
                kind = image.format
                if kind not in {"JPEG", "PNG", "BMP"} or image.width * image.height > 25e6:
                    raise ValueError
                image.load()
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(415, "Upload a valid JPEG, PNG or BMP image")
        path = folder / f"{uuid.uuid4().hex}.{kind.lower()}"  # never the user's name
        path.write_bytes(data)
        try:
            with lock:
                result = model.inspect(path)
            version = result["model_version"]
            row = s.scalar(select(ModelVersion).where(ModelVersion.version == version))
            row = row or ModelVersion(version=version)
            media = Media(stored_name=path.name, size_bytes=len(data),
                          original_name=Path(file.filename or "upload").name[:200])
            s.add_all([row, media])
            s.flush()
            result.pop("path", None)
            item = Inspection(user_id=user.id, media_id=media.id,
                              model_version_id=row.id, status=result["status"],
                              reason=result["reason"], details=result,
                              defect_probability=result["defect_probability"])
            s.add(item)
            s.commit()
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return show(item)

    @app.get("/inspections")
    def history(status: Literal["accepted", "defective", "manual_review"] | None = None,
                search: str = Query("", max_length=100),
                date_from: date | None = None, date_to: date | None = None,
                sort: Literal["newest", "oldest", "risk"] = "newest",
                page: int = Query(1, ge=1), size: int = Query(20, ge=1, le=100),
                s: Session = Depends(session), user: User = Depends(current_user)):
        query = select(Inspection).join(Media, Inspection.media_id == Media.id)
        if user.role == "inspector":
            query = query.where(Inspection.user_id == user.id)
        if status:  # the final status: latest human review, else the model's
            latest = (select(Review.status).where(Review.inspection_id == Inspection.id)
                      .order_by(Review.id.desc()).limit(1)
                      .correlate(Inspection).scalar_subquery())
            query = query.where(func.coalesce(latest, Inspection.status) == status)
        if search:
            query = query.where(Media.original_name.icontains(search, autoescape=True))
        if date_from:  # dates are UTC
            query = query.where(func.date(Inspection.created_at) >= date_from.isoformat())
        if date_to:
            query = query.where(func.date(Inspection.created_at) <= date_to.isoformat())
        total = s.scalar(select(func.count()).select_from(query.subquery()))
        order = {"newest": Inspection.id.desc(), "oldest": Inspection.id.asc(),
                 "risk": Inspection.defect_probability.desc()}[sort]
        items = s.scalars(query.order_by(order, Inspection.id.desc())
                          .offset((page - 1) * size).limit(size))
        return {"total": total, "items": [show(i) for i in items]}

    @app.get("/inspections/{inspection_id}/image")
    def image_file(inspection_id: int, s: Session = Depends(session),
                   user: User = Depends(current_user)):
        item = visible(s, user, inspection_id)
        return FileResponse(folder / s.get(Media, item.media_id).stored_name)

    @app.post("/inspections/{inspection_id}/review")
    def review(inspection_id: int, body: ReviewIn, s: Session = Depends(session),
               user: User = Depends(require("reviewer", "admin"))):
        item = visible(s, user, inspection_id)
        item.reviews.append(Review(reviewer_id=user.id, status=body.status,
                                   comment=body.comment))
        s.commit()
        return show(item)

    add_routes(app, SimpleNamespace(
        engine=engine, session=session, user=current_user, visible=visible,
        show=show, model=model, lock=lock, folder=folder,
        image_path=lambda s, item: folder / s.get(Media, item.media_id).stored_name))
    return app
