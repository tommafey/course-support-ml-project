import pytest
from fastapi.testclient import TestClient

from app import app, model
from pipeline import check

client = TestClient(app)


def test_health_and_version():
    assert client.get("/health").json() == {"status": "ok"}
    response = client.get("/version")
    assert response.status_code == 200
    assert response.json()["run_id"]
    assert response.json()["version"]


def test_predict(capsys):
    text = "Мне нужен возврат денег за курс"
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    assert response.json()["label"] == "refund"
    assert response.json()["version"] == client.get("/version").json()["version"]
    logs = capsys.readouterr().out
    assert response.headers["X-Request-ID"] in logs
    assert text not in logs


@pytest.mark.parametrize("body", [{}, {"text": "   "}, {"text": None}, {"text": "я" * 501}])
def test_invalid_input(body, monkeypatch):
    def unexpected_call(*args):
        pytest.fail("Модель вызвана с некорректными данными")

    monkeypatch.setattr(model, "predict", unexpected_call)
    assert client.post("/predict", json=body).status_code == 422


def test_quality_gate():
    assert check({"valid": 18, "accuracy": 15 / 18, "rejected": 2})
    assert not check({"valid": 18, "accuracy": 14 / 18, "rejected": 2})
    assert not check({"valid": 18, "accuracy": 1, "rejected": 1})
    assert not check({"valid": 17, "accuracy": 1, "rejected": 2})
