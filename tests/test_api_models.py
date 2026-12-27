import json

from fastapi.testclient import TestClient

from backend.app.main import create_app
from tests.test_api import StubModel


def test_model_list_and_plot_whitelist(tmp_path, monkeypatch):
    folder = tmp_path / "models" / "demo"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({"validation_metrics": {"f1": 1}}))
    (folder / "curves.png").write_bytes(b"png")
    monkeypatch.setenv("MODEL_DIR", str(folder))
    client = TestClient(create_app(StubModel(), f"sqlite:///{tmp_path / 'm.db'}",
                                   str(tmp_path / "files"), "x" * 40))
    assert client.get("/models").status_code == 401
    body = {"email": "a@example.com", "password": "long-password-1"}
    client.post("/auth/register", json=body)
    token = client.post("/auth/login", data={"username": body["email"],
                                             "password": body["password"]}).json()
    client.headers["Authorization"] = f"Bearer {token['access_token']}"
    assert client.get("/models").json()["models"][0]["active"] is True
    assert client.get("/models/active/plots/curves").status_code == 200
    assert client.get("/models/active/plots/roc_curve").status_code == 404
    assert client.get("/models/active/plots/best").status_code == 422
