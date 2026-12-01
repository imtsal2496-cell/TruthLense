"""Phase 1 tests: health check, language detection, ensemble honesty, and /api/text."""

from services.ensemble import SignalScore, fuse_signals
from utils.language import detect_language
from utils.preprocessing import split_sentences


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "models" in data
    assert "config" in data


def test_language_detection_multilingual():
    assert detect_language("This is an authentic English news report.")["code"] == "en"
    ur = detect_language("یہ ایک اردو تحریر ہے جو ٹیسٹ کے لیے لکھی گئی ہے۔")
    assert ur["code"] == "ur"
    assert ur["rtl"] is True
    hi = detect_language("यह एक हिंदी वाक्य है जो परीक्षण के लिए है।")
    assert hi["code"] == "hi"
    ar = detect_language("هذا نص عربي للاختبار والتحقق من اللغة.")
    assert ar["code"] == "ar"
    assert ar["rtl"] is True


def test_sentence_splitter_abbreviations():
    sents = split_sentences("Dr. Smith arrived at 9 a.m. He checked the data! Is it real?")
    assert len(sents) == 3
    assert sents[0].startswith("Dr. Smith")


def test_ensemble_honesty_never_100_percent():
    res_high = fuse_signals([SignalScore("TestA", 100.0, 1.0), SignalScore("TestB", 100.0, 1.0)])
    assert 1.0 <= res_high["ai_probability"] <= 98.5
    assert round(res_high["ai_probability"] + res_high["real_probability"], 1) == 100.0
    assert res_high["uncertain_band"]["low"] == 40.0
    assert res_high["uncertain_band"]["high"] == 60.0

    res_mid = fuse_signals([SignalScore("TestA", 50.0, 1.0)])
    assert res_mid["uncertain_band"]["in_band"] is True


def test_api_text_json_and_sentence_highlights(client):
    payload = {
        "text": (
            "Moreover, in today's digital landscape, artificial intelligence plays a pivotal role. "
            "Furthermore, it is important to note that verification frameworks are of paramount importance. "
            "Consequently, comprehensive evaluation remains essential across sectors."
        ),
        "language": "auto",
        "explain_language": "en",
    }
    resp = client.post("/api/text", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["modality"] == "text"
    assert 1.0 <= data["ai_probability"] <= 98.5
    assert 1.0 <= data["real_probability"] <= 98.5
    assert len(data["sentences"]) == 3
    for s in data["sentences"]:
        assert s["highlight"] in ("red", "yellow", "green")
    assert "disclaimer" in data and len(data["disclaimer"]) > 20


def test_api_text_file_upload_and_validation(client):
    resp = client.post(
        "/api/text",
        files={"file": ("sample.txt", b"I ran to the store yesterday! Honestly, their coffee tasted kinda burnt, though the barista smiled.", "text/plain")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["modality"] == "text"
    assert len(data["reasons"]) >= 1

    # Reject bad extension
    bad = client.post(
        "/api/text",
        files={"file": ("evil.exe", b"MZ\x90\x00not allowed", "application/octet-stream")},
    )
    assert bad.status_code == 400
