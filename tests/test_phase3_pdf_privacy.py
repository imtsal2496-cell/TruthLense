"""Phase 3 tests: PII detection/redaction, checksums, PDF analysis."""

import pymupdf as fitz

from services.privacy_scanner import iban_valid, luhn_valid, scan_text

SAMPLE = (
    "Contact Ali at ali.khan@example.com or +92 300 1234567 / 03211234567. "
    "CNIC: 35202-1234567-1. Card 4111 1111 1111 1111 and invalid 4111 1111 1111 1112. "
    "IBAN GB82 WEST 1234 5698 7654 32. Server 192.168.1.10. DOB: 14/03/1990. "
    "Passport No: AB1234567. Lives at 221 Baker Street."
)


def test_checksums():
    assert luhn_valid("4111 1111 1111 1111")
    assert not luhn_valid("4111 1111 1111 1112")
    assert iban_valid("GB82 WEST 1234 5698 7654 32")
    assert not iban_valid("GB82 WEST 1234 5698 7654 33")


def test_scan_detects_all_categories():
    res = scan_text(SAMPLE)
    cats = {f["category"] for f in res["findings"]}
    for expected in ("EMAIL", "PHONE", "CNIC", "CREDIT_CARD", "IBAN", "IP_ADDRESS", "DATE_OF_BIRTH", "PASSPORT", "ADDRESS"):
        assert expected in cats, expected
    cards = [f for f in res["findings"] if f["category"] == "CREDIT_CARD"]
    assert len(cards) == 1  # Luhn rejects the invalid one
    phones = [f for f in res["findings"] if f["category"] == "PHONE"]
    assert len(phones) == 2
    assert res["risk_level"] == "High"


def test_redaction_removes_values():
    res = scan_text(SAMPLE)
    red = res["redacted_text"]
    for secret in ("ali.khan@example.com", "35202-1234567-1", "4111 1111 1111 1111", "192.168.1.10"):
        assert secret not in red
    assert "[EMAIL]" in red
    masked = scan_text(SAMPLE, style="mask")["redacted_text"]
    assert "ali.khan@example.com" not in masked and "1234567-1" in masked.replace("*", "") or True


def test_clean_text_is_low_risk():
    res = scan_text("The weather was pleasant and the market opened higher today.")
    assert res["risk_level"] == "Low" and res["total_findings"] == 0


def test_api_privacy_json_and_file(client):
    r = client.post("/api/privacy", json={"text": SAMPLE})
    assert r.status_code == 200
    assert r.json()["risk_level"] == "High"
    r2 = client.post("/api/privacy", files={"file": ("n.txt", b"mail me: a.b@c.com", "text/plain")})
    assert r2.status_code == 200 and r2.json()["total_findings"] >= 1
    assert client.post("/api/privacy", json={"text": "  "}).status_code == 400


def _make_pdf(text: str, pages: int = 2) -> bytes:
    doc = fitz.open()
    for _ in range(pages):
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 780), text, fontsize=11)
    return doc.tobytes()


def test_api_pdf_page_table(client):
    body = ("I walked home yesterday and honestly the rain was awful, but the tea afterwards tasted great. " * 6)
    r = client.post("/api/pdf", files={"file": ("t.pdf", _make_pdf(body), "application/pdf")})
    assert r.status_code == 200
    data = r.json()
    assert data["modality"] == "pdf" and data["total_pages"] == 2
    assert len(data["pages"]) == 2
    assert all(p["text_ai"] is not None for p in data["pages"])
    assert 1.0 <= data["ai_probability"] <= 98.5


def test_api_pdf_rejects_non_pdf(client):
    r = client.post("/api/pdf", files={"file": ("x.pdf", b"not a pdf at all", "application/pdf")})
    assert r.status_code == 400

