"""A name posted to /predict is stored as typed and rendered into the history
table. It has to reach the page as text."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as app_module
from app import app

VALID = {
    "name": "Asha", "age": 24, "gender": "Female", "player_category": "Casual",
    "playtime": 6, "sleep": 7, "gaming_days": 4, "game_type": "FPS", "rage_level": 5,
}


def post(client, **overrides):
    body = dict(VALID)
    body.update(overrides)
    return client.post("/predict", json=body)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DB_PATH", str(tmp_path / "test.db"))
    with app_module.app.app_context():
        app_module.init_db()
    with app.test_client() as c:
        yield c


def test_the_history_page_escapes_a_stored_name(client):
    # The name is stored as typed and rendered into a table cell. It has to
    # reach the page as text, so the row template must escape it.
    assert post(client, name="<img src=x onerror=alert(1)>").status_code == 200
    rows = client.get("/records").get_json()
    assert rows[0]["name"].startswith("<img")  # stored as data, unchanged
    page = client.get("/history").get_data(as_text=True)
    assert "esc(r.name)" in page
    assert "${r.name}" not in page
    with open(app_module_path("history.html"), encoding="utf-8") as fh:
        static_page = fh.read()
    assert "esc(r.name)" in static_page
    assert "${r.name}" not in static_page


def app_module_path(name):
    return os.path.join(os.path.dirname(os.path.abspath(app_module.__file__)), name)
