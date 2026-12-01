"""Phase 4 tests: trusted-source matching, honesty guards, SSRF protection, chat fallback."""

import asyncio

import pytest

from services import fact_checker as fc
from services.claim_extractor import _heuristic_claims, extract_claims
from services.search_client import trust_info


def run(coro):
    return asyncio.run(coro)


def test_trusted_source_matching():
    assert trust_info("https://www.reuters.com/world/x")["tier"] == 1
    assert trust_info("https://news.bbc.co.uk/a")["trusted"]
    assert trust_info("https://www.who.int/news")["category"] == "international_orgs"
    assert trust_info("https://some-random-blog.example.com/post")["trusted"] is False
    assert trust_info("https://evilreuters.com/x")["trusted"] is False  # no suffix spoofing
    assert trust_info("https://www.snopes.com/fact-check/a")["trusted"]


def test_claim_extraction_short_and_long():
    assert run(extract_claims("The moon is made of cheese."))["claims"] == ["The moon is made of cheese."]
    article = " ".join(f"Officials announced that {n} people were affected in the city of Lahore on Monday." for n in range(2, 12))
    claims = _heuristic_claims(article)
    assert 1 <= len(claims) <= 5


def test_unverified_when_no_provider_configured(monkeypatch):
    async def none(*a, **k):
        return {"evidence": [], "errors": [], "search_configured": False, "factcheck_configured": False}
    monkeypatch.setattr(fc, "gather_evidence", none)
    res = run(fc.check_claim("X happened", "en", "en"))
    assert res["verdict"] == "UNVERIFIED" and res["confidence"] == 0


def test_unverified_when_no_evidence(monkeypatch):
    async def empty(*a, **k):
        return {"evidence": [], "errors": [], "search_configured": True, "factcheck_configured": False}
    monkeypatch.setattr(fc, "gather_evidence", empty)
    assert run(fc.check_claim("X happened", "en", "en"))["verdict"] == "UNVERIFIED"


EVIDENCE = [{"title": "Report", "url": "https://www.reuters.com/a", "snippet": "It did not happen.",
             "domain": "reuters.com", "trusted": True, "tier": 1, "category": "news_agencies", "source": "web"}]


def _patch_gemini(monkeypatch, payload: str):
    async def ev(*a, **k):
        return {"evidence": EVIDENCE, "errors": [], "search_configured": True, "factcheck_configured": False}
    async def gen(*a, **k):
        return payload
    monkeypatch.setattr(fc, "gather_evidence", ev)
    monkeypatch.setattr(fc, "gemini_configured", lambda: True)
    monkeypatch.setattr(fc, "gemini_generate", gen)


def test_decisive_verdict_requires_citation(monkeypatch):
    _patch_gemini(monkeypatch, '{"verdict":"FALSE","confidence":90,"explanation":"x","evidence_used":[]}')
    assert run(fc.check_claim("c", "en", "en"))["verdict"] == "UNVERIFIED"


def test_verdict_with_citation_kept_and_capped(monkeypatch):
    _patch_gemini(monkeypatch, '{"verdict":"FALSE","confidence":100,"explanation":"Refuted.","evidence_used":[1]}')
    res = run(fc.check_claim("c", "en", "en"))
    assert res["verdict"] == "FALSE" and res["confidence"] <= 95
    assert res["evidence"][0]["url"].startswith("https://www.reuters.com")


def test_invalid_verdict_becomes_unverified(monkeypatch):
    _patch_gemini(monkeypatch, '{"verdict":"DEFINITELY","confidence":99,"explanation":"x","evidence_used":[1]}')
    assert run(fc.check_claim("c", "en", "en"))["verdict"] == "UNVERIFIED"


def test_overall_never_certifies_on_thin_evidence():
    claims = [{"verdict": "TRUE", "confidence": 80}, {"verdict": "UNVERIFIED", "confidence": 0},
              {"verdict": "UNVERIFIED", "confidence": 0}]
    out = fc.overall_assessment(claims, {"applies": False, "sensational_score": 0})
    assert out["overall_verdict"] == "UNVERIFIED"
    all_unv = fc.overall_assessment([{"verdict": "UNVERIFIED", "confidence": 0}], {"applies": False, "sensational_score": 0})
    assert all_unv["overall_verdict"] == "UNVERIFIED" and 30 <= all_unv["misinformation_risk_pct"] <= 70
    false = fc.overall_assessment([{"verdict": "FALSE", "confidence": 90}], {"applies": False, "sensational_score": 0})
    assert false["overall_verdict"] == "FALSE" and false["misinformation_risk_pct"] > 60


def test_ssrf_blocks_private_hosts():
    for bad in ("http://127.0.0.1/admin", "http://localhost:8000/", "http://169.254.169.254/latest/meta-data", "ftp://example.com/x"):
        with pytest.raises(ValueError):
            run(fc.fetch_url(bad))


def test_language_indicators():
    calm = fc.language_indicators("The council approved the budget on Tuesday after a short debate.")
    loud = fc.language_indicators("SHOCKING!!! You won't believe this outrage, they are destroyed and the traitor EXPOSED!")
    assert loud["sensational_score"] > calm["sensational_score"]


def test_api_factcheck_without_keys(client):
    r = client.post("/api/factcheck", json={"text": "The capital of France is Paris."})
    assert r.status_code == 200
    data = r.json()
    assert data["claims"][0]["verdict"] == "UNVERIFIED"
    assert data["sources_used"] == [] and len(data["how_to_verify"]) >= 5
    assert client.post("/api/factcheck", json={}).status_code == 400
    assert client.post("/api/factcheck", json={"url": "http://127.0.0.1/x"}).status_code == 400


def test_api_chat_local_fallback(client):
    r = client.post("/api/chat", json={"message": "explain", "context": {"modality": "text", "ai_probability": 70.3,
                                                                       "real_probability": 29.7, "confidence": 60, "verdict": "Likely AI-Generated"}})
    assert r.status_code == 200
    assert r.json()["engine"] == "local" and "70.3" in r.json()["reply"]
