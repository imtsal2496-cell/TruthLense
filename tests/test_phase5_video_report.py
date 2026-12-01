"""Phase 5 tests: video job flow, temporal checks, PDF report generation."""

import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app
from services.video_detector import _flicker_score, _flow_smoothness


def _make_avi(path, frames=40, w=160, h=120):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    assert writer.isOpened(), "OpenCV cannot write MJPG AVI in this environment"
    rng = np.random.default_rng(0)
    for i in range(frames):
        frame = np.full((h, w, 3), 90, np.uint8)
        cv2.circle(frame, (20 + i * 3, 60), 14, (40, 200, 240), -1)
        frame = cv2.add(frame, rng.integers(0, 12, frame.shape, dtype=np.uint8))
        writer.write(frame)
    writer.release()


def test_temporal_helpers_bounded():
    s, cv = _flicker_score([100, 101, 99, 100, 140, 60, 100])
    assert 0 <= s <= 100
    calm, _ = _flicker_score([100, 100.2, 100.1, 100.3, 100.2])
    assert s > calm
    a = np.zeros((120, 160, 3), np.uint8)
    b = a.copy()
    cv2.circle(b, (80, 60), 10, (255, 255, 255), -1)
    score, rough = _flow_smoothness([(a, b)])
    assert 0 <= score <= 100
    assert _flow_smoothness([]) == (50.0, 0.0)


def test_video_job_flow(tmp_path):
    vid = tmp_path / "t.avi"
    _make_avi(vid)
    with TestClient(app) as c:
        r = c.post("/api/video", files={"file": ("t.avi", vid.read_bytes(), "video/x-msvideo")})
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        data = None
        for _ in range(120):
            data = c.get(f"/api/job/{job_id}").json()
            if data["status"] in ("done", "error"):
                break
            time.sleep(0.5)
        assert data["status"] == "done", data
        res = data["result"]
        assert res["modality"] == "video"
        assert 1.0 <= res["ai_probability"] <= 98.5
        assert len(res["frames"]) >= 2
        assert {"timestamp_sec", "ai_probability"} <= set(res["frames"][0])
        assert any("flow" in s["name"].lower() for s in res["signal_breakdown"])


def test_job_not_found_and_bad_upload(client):
    assert client.get("/api/job/" + "0" * 32).status_code == 404
    assert client.get("/api/job/not-a-job").status_code == 404
    bad = client.post("/api/video", files={"file": ("x.mp4", b"this is not a video at all", "video/mp4")})
    assert bad.status_code == 400


def test_report_generation(client):
    result = {"modality": "text", "ai_probability": 72.5, "real_probability": 27.5, "confidence": 61.0,
              "verdict": "Likely AI-Generated", "uncertain_band": {"in_band": False},
              "reasons": ["Low perplexity.", "اردو متن"],
              "signal_breakdown": [{"name": "Burstiness", "score": 70.0, "weight_pct": 15.0, "detail": "CV=0.2"}]}
    r = client.post("/api/report", json={"result": result})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF") and len(r.content) > 1500
    fc = {"modality": "factcheck", "overall_verdict": "UNVERIFIED", "misinformation_risk_pct": 50.0,
          "claims": [{"verdict": "UNVERIFIED", "confidence": 0, "claim": "x <b>", "explanation": "none", "evidence": []}],
          "how_to_verify": ["Check sources."]}
    assert client.post("/api/report", json={"result": fc}).status_code == 200
    assert client.post("/api/report", json={"result": {}}).status_code == 400
