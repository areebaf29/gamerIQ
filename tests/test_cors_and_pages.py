"""The CORS preflight, the model-info route and the two HTML pages.

The preflight runs before every request, so a regression there breaks the
browser client silently rather than loudly. The pages are checked for the
pieces the JavaScript depends on, not for their full markup.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import app  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "DB_PATH", str(tmp_path / "test.db"))
    with app_module.app.app_context():
        app_module.init_db()
    with app.test_client() as c:
        yield c


def test_preflight_is_answered_without_touching_the_route(client):
    r = client.options("/predict")
    assert r.status_code == 200
    assert r.headers["Access-Control-Allow-Origin"] == "*"
    assert r.headers["Access-Control-Allow-Headers"] == "Content-Type"
    assert set(r.headers["Access-Control-Allow-Methods"].split(", ")) == {
        "GET", "POST", "OPTIONS"
    }


def test_preflight_works_on_a_route_that_only_reads(client):
    r = client.options("/records")
    assert r.status_code == 200
    assert r.headers["Access-Control-Allow-Origin"] == "*"


def test_model_info_reports_every_trained_model(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    data = r.get_json()
    assert set(data) == {"lr", "rf", "dt", "km"}
    for info in data.values():
        assert isinstance(info, dict)
        assert info


def test_the_predict_page_carries_the_form_the_script_reads(client):
    body = client.get("/").get_data(as_text=True)
    assert "GamerIQ" in body
    for field in ("name", "age", "gender", "player_category", "playtime",
                  "sleep", "gaming_days", "game_type", "rage_level"):
        assert field in body


def test_the_models_page_names_each_model(client):
    body = client.get("/models").get_data(as_text=True)
    assert "GamerIQ" in body
    lowered = body.lower()
    for model in ("logistic regression", "random forest", "decision tree"):
        assert model in lowered
    # The clustering section is titled by what it does, not by the algorithm name.
    assert "player type" in lowered
