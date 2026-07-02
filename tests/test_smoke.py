"""Smoke tests for the FastAPI inference service."""
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

YES_HEAVY = {
    "Time_spent_Alone": 9.0,
    "Stage_fear": "Yes",
    "Social_event_attendance": 1.0,
    "Going_outside": 1.0,
    "Drained_after_socializing": "Yes",
    "Friends_circle_size": 2.0,
    "Post_frequency": 1.0,
}
NO_HEAVY = {
    "Time_spent_Alone": 1.0,
    "Stage_fear": "No",
    "Social_event_attendance": 8.0,
    "Going_outside": 6.0,
    "Drained_after_socializing": "No",
    "Friends_circle_size": 12.0,
    "Post_frequency": 8.0,
}
# One binary flag and one numeric field left null - must still predict.
NULL_FIELDS = {
    "Time_spent_Alone": 2.0,
    "Stage_fear": None,
    "Social_event_attendance": 7.0,
    "Going_outside": 5.0,
    "Drained_after_socializing": "No",
    "Friends_circle_size": 10.0,
    "Post_frequency": None,
}


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_shape_and_ranges():
    resp = client.post("/predict", json=YES_HEAVY)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"personality", "probability_introvert"}
    assert body["personality"] in {"Introvert", "Extrovert"}
    assert 0.0 <= body["probability_introvert"] <= 1.0


def test_predict_directions():
    yes = client.post("/predict", json=YES_HEAVY).json()
    no = client.post("/predict", json=NO_HEAVY).json()
    assert yes["personality"] == "Introvert"
    assert no["personality"] == "Extrovert"
    # Yes-heavy record should be more Introvert-leaning than No-heavy.
    assert yes["probability_introvert"] > no["probability_introvert"]


def test_predict_tolerates_nulls():
    resp = client.post("/predict", json=NULL_FIELDS)
    assert resp.status_code == 200
    body = resp.json()
    assert body["personality"] in {"Introvert", "Extrovert"}
    assert 0.0 <= body["probability_introvert"] <= 1.0


def test_predict_yes_no_casing_insensitive():
    # The Yes/No flags dominate the model; the encoder's handle_unknown="ignore"
    # would silently zero-encode a casing variant and flip the prediction. The
    # API normalizes them, so lowercase must match the canonical "Yes"/"No".
    lower = client.post(
        "/predict",
        json={**YES_HEAVY, "Stage_fear": "yes", "Drained_after_socializing": "yes"},
    ).json()
    canonical = client.post("/predict", json=YES_HEAVY).json()
    assert lower["personality"] == canonical["personality"]
    assert lower["probability_introvert"] == canonical["probability_introvert"]
