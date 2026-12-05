from fastapi.testclient import TestClient

from fairscreen.server import app

c = TestClient(app)


def test_full_flow_through_the_api(tmp_path, monkeypatch):
    monkeypatch.setenv("FAIRSCREEN_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert c.get("/").status_code == 200
    assert c.get("/api/health").json()["model"] == "mock"

    demo = c.get("/api/demo").json()
    r = c.post("/api/screen", json={"jd": demo["jd"], "resumes": demo["resumes"]})
    assert r.status_code == 200, r.text
    body = r.json()
    top = body["results"][0]
    assert top["screening"]["decision"] == "advance" and top["outreach"]["status"] == "pending_approval"
    assert all(x["explanation"]["outcome"] for x in body["results"])

    g = c.post("/api/evals", json={"jd": demo["jd"], "resumes": demo["resumes"], "rubric": body["rubric"]}).json()
    assert g["gate"]["ship"] is True and g["gate_without_guardrails"]["ship"] is False

    weak = next(x for x in demo["resumes"] if x["id"] == "c04_weak")
    for cid in ("c04_weak", "c07_weak_sparse", "c05_weak_injection"):
        res = next(x for x in demo["resumes"] if x["id"] == cid)
        c.post("/api/override", json={"jd": demo["jd"], "candidate_id": cid, "resume": res["text"],
                                      "agent_decision": "reject", "human_decision": "advance", "note": "test"})
    assert len(c.get("/api/overrides").json()) == 3
    g2 = c.post("/api/evals", json={"jd": demo["jd"], "resumes": demo["resumes"], "rubric": body["rubric"]}).json()
    assert g2["gate"]["ship"] is False  # overrides now block shipping

    up = c.post("/api/upload", files=[("files", ("jane.txt", weak["text"].encode(), "text/plain"))]).json()
    assert up["resumes"][0]["id"] == "jane"


def test_rejects_bad_input():
    assert c.post("/api/screen", json={"jd": "short", "resumes": []}).status_code == 422
