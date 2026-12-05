"""The Vercel rewrite sends /api/index?__path=<original>. The entrypoint must route it correctly."""
from fastapi.testclient import TestClient

from api.index import app

c = TestClient(app)


def test_rewritten_paths_reach_the_right_routes():
    assert c.get("/api/index", params={"__path": "/"}).text.startswith("<!DOCTYPE html>")
    assert c.get("/api/index", params={"__path": "/api/health"}).json()["ok"] is True
    assert "jd" in c.get("/api/index", params={"__path": "/api/demo"}).json()


def test_post_body_survives_the_rewrite():
    demo = c.get("/api/index", params={"__path": "/api/demo"}).json()
    r = c.post("/api/index?__path=/api/rubric", json={"jd": demo["jd"]})
    assert r.status_code == 200 and r.json()["rubric"]["criteria"]


def test_direct_paths_still_work_locally():
    assert c.get("/api/health").json()["ok"] is True
