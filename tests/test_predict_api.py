"""/predict takes JSON, so it has to hold up when the body is not the form's shape."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import app

VALID = {
    "name": "Asha", "age": 24, "gender": "Female", "player_category": "Casual",
    "playtime": 6, "sleep": 7, "gaming_days": 4, "game_type": "FPS", "rage_level": 5,
}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "DB_PATH", str(tmp_path / "test.db"))
    with app_module.app.app_context():
        app_module.init_db()
    with app.test_client() as c:
        yield c


def post(client, **overrides):
    body = dict(VALID)
    body.update(overrides)
    return client.post("/predict", json=body)


def test_a_valid_prediction_returns_labels_and_a_drop(client):
    r = post(client)
    assert r.status_code == 200
    data = r.get_json()
    assert data["addiction_lr"] in {"High", "Low"}
    assert data["addiction_rf"] in {"High", "Low"}
    assert data["player_type"] in {"Casual", "Competitive", "Hardcore"}
    assert isinstance(data["productivity_drop"], int)


def test_a_missing_field_is_a_400_listing_what_is_missing(client):
    body = dict(VALID)
    del body["rage_level"]
    r = client.post("/predict", json=body)
    assert r.status_code == 400
    assert "rage_level" in r.get_json()["error"]


def test_an_empty_body_is_a_400(client):
    r = client.post("/predict", json={})
    assert r.status_code == 400
    assert r.get_json()["error"] == "No JSON body"


def test_numeric_fields_sent_as_strings_are_accepted(client):
    # "8" used to reach the range checks and raise TypeError, which surfaced as a 500.
    r = post(client, playtime="6", sleep="7", age="24", gaming_days="4", rage_level="5")
    assert r.status_code == 200
    assert r.get_json()["player_type"] in {"Casual", "Competitive", "Hardcore"}


def test_a_word_where_a_number_belongs_is_a_400(client):
    r = post(client, playtime="a lot")
    assert r.status_code == 400
    assert "must be numbers" in r.get_json()["error"]


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("playtime", 0.1, "Playtime must be 0.5"),
        ("playtime", 17, "Playtime must be 0.5"),
        ("sleep", 2, "Sleep must be 3"),
        ("rage_level", 11, "Rage must be 1"),
        ("gaming_days", 0, "Gaming days must be 1"),
    ],
)
def test_out_of_range_values_are_rejected_with_the_rule(client, field, value, expected):
    r = post(client, **{field: value})
    assert r.status_code == 400
    assert expected in r.get_json()["error"]


def test_playtime_plus_sleep_cannot_exceed_a_day(client):
    r = post(client, playtime=16, sleep=12)
    assert r.status_code == 400
    assert "cannot exceed 24h" in r.get_json()["error"]


def test_a_saved_prediction_shows_up_in_records(client):
    assert post(client).status_code == 200
    rows = client.get("/records").get_json()
    assert any(r["name"] == "Asha" for r in rows)


def test_age_outside_the_form_range_is_refused(client):
    # The form clamps age to 10-60; the JSON endpoint had no such check.
    assert post(client, age=5).status_code == 400
    assert post(client, age=999).status_code == 400
    assert post(client, age=24).status_code == 200


def test_unknown_labels_are_refused_rather_than_read_as_casual(client):
    # "xyz" used to score as if it were Casual, because the drop rule only
    # special-cases Professional.
    for field, bad in (("gender", "Robot"), ("player_category", "xyz"),
                       ("game_type", "Chess")):
        r = post(client, **{field: bad})
        assert r.status_code == 400, field
        assert field.replace("_", " ") in r.get_json()["error"].lower()


def test_an_empty_or_overlong_name_is_refused(client):
    assert post(client, name="   ").status_code == 400
    assert post(client, name="x" * 61).status_code == 400
    assert post(client, name="Asha").status_code == 200


def test_a_body_that_is_not_json_gets_a_json_error(client):
    r = client.post("/predict", data="name=Asha", content_type="text/plain")
    assert r.status_code == 400
    assert r.is_json and "JSON" in r.get_json()["error"]


def test_records_returns_the_newest_rows_only(client):
    import app as app_module
    for i in range(5):
        assert post(client, name=f"P{i}").status_code == 200
    rows = client.get("/records").get_json()
    assert len(rows) == 5
    assert rows[0]["name"] == "P4"  # newest first
    assert app_module.RECORDS_LIMIT == 200
