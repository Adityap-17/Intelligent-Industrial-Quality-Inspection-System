from fastapi.testclient import TestClient
from sqlalchemy import create_engine, update

from backend.app.db import User
from backend.app.main import create_app
from tests.test_api import StubModel


def test_thresholds_and_password(tmp_path):
    model = StubModel()
    model.rules = {"accept_below": 0.05, "defective_above": 0.95}
    url = f"sqlite:///{tmp_path / 's.db'}"
    client = TestClient(create_app(model, url, str(tmp_path / "files"), "x" * 40))
    email, old, new = "a@example.com", "long-password-1", "long-password-2"

    def login(password):
        return client.post("/auth/login", data={"username": email, "password": password})

    client.post("/auth/register", json={"email": email, "password": old})
    client.headers["Authorization"] = f"Bearer {login(old).json()['access_token']}"
    change = {"accept_below": 0.02, "defective_above": 0.9}
    assert client.put("/settings/thresholds", json=change).status_code == 403
    with create_engine(url).begin() as db:
        db.execute(update(User).values(role="admin"))
    assert client.put("/settings/thresholds", json=change).json() == change
    assert model.rules == change
    bad = {"accept_below": 0.6, "defective_above": 0.9}
    assert client.put("/settings/thresholds", json=bad).status_code == 422

    wrong = {"current": "nope", "new": new}
    assert client.post("/auth/password", json=wrong).status_code == 400
    assert client.post("/auth/password", json={"current": old, "new": new}).status_code == 200
    assert login(old).status_code == 401 and login(new).status_code == 200
