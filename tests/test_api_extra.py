import json
from types import SimpleNamespace

import torch
from fastapi.testclient import TestClient

from backend.app.main import create_app
from ml.classification.models import build_model
from ml.inference.predict import Classifier
from tests.test_video import SIMULATION, StubEngine, make_video, part


def test_reports_analytics_explanation_and_video(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    torch.save(build_model("cnn").state_dict(), model_dir / "best.pt")
    (model_dir / "metadata.json").write_text(json.dumps(
        {"model": "cnn", "trained_at": "t", "image_size": 64, "threshold": 0.5}))
    stub = StubEngine()
    model = SimpleNamespace(classifier=Classifier(model_dir, "cpu"), inspect=lambda p: {
        **stub.inspect(p), "reason": "stub", "model_version": "cnn@t"})
    client = TestClient(create_app(model, f"sqlite:///{tmp_path / 'a.db'}",
                                   str(tmp_path / "files"), "x" * 40))
    body = {"email": "a@example.com", "password": "long-password-1"}
    client.post("/auth/register", json=body)
    token = client.post("/auth/login", data={"username": body["email"],
                                             "password": body["password"]}).json()
    client.headers["Authorization"] = f"Bearer {token['access_token']}"

    image = part(tmp_path / "p.png", True)
    with open(image, "rb") as f:
        made = client.post("/inspections", files={"file": ("p.png", f)}).json()
    assert made["created_at"].endswith("+00:00")
    assert client.get(f"/inspections/{made['id']}/explanation").content[:4] == b"\x89PNG"
    totals = client.get("/analytics/summary").json()
    assert (totals["total"], totals["defective"], totals["defect_rate"]) == (1, 1, 1.0)
    assert "defective" in client.get("/reports/inspections.csv").text
    assert client.get("/reports/inspections.pdf").content[:4] == b"%PDF"

    video = make_video([(image, "def_front")], tmp_path / "v.mp4", SIMULATION)
    with open(video, "rb") as f:
        job = client.post("/videos", files={"file": ("v.mp4", f)},
                          data={"simulated": "true", "frame_interval": "10"}).json()
    done = client.get(f"/videos/{job['id']}").json()
    assert done["status"] == "done", done
    assert done["result"]["products"] == 1 and done["result"]["simulated"]
    assert client.get(f"/videos/{job['id']}/gallery").status_code == 200
    frame = done["result"]["frame_results"][0]["frame"]
    assert client.get(f"/videos/{job['id']}/frames/{frame}").content[:4] == b"\x89PNG"
    assert client.get(f"/videos/{job['id']}/frames/999999").status_code == 404
