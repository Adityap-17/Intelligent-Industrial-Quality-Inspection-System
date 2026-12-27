import io

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import create_app


class StubModel:
    def inspect(self, path):
        return {"path": str(path), "status": "manual_review", "reason": "stub",
                "defect_probability": 0.5, "model_version": "stub@1"}


def test_auth_upload_access_and_review(tmp_path):
    url = f"sqlite:///{tmp_path / 'test.db'}"
    client = TestClient(create_app(StubModel(), url, str(tmp_path / "files"), "x" * 40))

    def login(email):
        body = {"email": email, "password": "long-password-1"}
        assert client.post("/auth/register", json=body).status_code == 201
        reply = client.post("/auth/login", data={"username": email,
                                                 "password": body["password"]})
        return {"Authorization": f"Bearer {reply.json()['access_token']}"}

    first, second = login("a@example.com"), login("b@example.com")
    assert client.post("/auth/login", data={"username": "a@example.com",
                                            "password": "wrong"}).status_code == 401
    assert client.get("/inspections").status_code == 401

    png = io.BytesIO()
    Image.new("L", (32, 32)).save(png, "PNG")
    files = {"file": ("../../part.png", png.getvalue(), "image/png")}
    made = client.post("/inspections", files=files, headers=first)
    assert made.status_code == 201
    bad = {"file": ("x.png", b"not an image", "image/png")}
    assert client.post("/inspections", files=bad, headers=first).status_code == 415
    assert len(list((tmp_path / "files").iterdir())) == 1

    item = f"/inspections/{made.json()['id']}"
    assert client.get(item + "/image", headers=first).status_code == 200
    assert client.get(item + "/image", headers=second).status_code == 404
    assert client.get("/inspections", headers=second).json()["total"] == 0
    decision = {"status": "accepted"}
    assert client.post(item + "/review", json=decision, headers=first).status_code == 403

    from sqlalchemy import create_engine, update
    from backend.app.db import User
    with create_engine(url).begin() as db:
        db.execute(update(User).where(User.email == "b@example.com").values(role="reviewer"))
    reviewed = client.post(item + "/review", json=decision, headers=second).json()
    assert reviewed["model_status"] == "manual_review"
    assert reviewed["final_status"] == "accepted"

    def total(query):
        return client.get(f"/inspections?{query}", headers=second).json()["total"]

    assert total("status=accepted") == 1 and total("status=manual_review") == 0
    assert total("search=part") == 1 and total("search=%25zzz") == 0
    assert total("date_from=2000-01-01&sort=risk") == 1
    assert total("date_to=2000-01-01") == 0
