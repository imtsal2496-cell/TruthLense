"""Phase 2 tests: image forensics, heatmap output, metadata detection, validation."""

import io

import numpy as np
from PIL import Image

from services.image_detector import _ela, _fft_score, analyze_image_bytes


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def _noise_image(size=256, seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    return _png_bytes(rng.integers(0, 255, (size, size, 3), dtype=np.uint8))


def test_fft_and_ela_return_bounded_scores():
    gray = np.random.default_rng(1).integers(0, 255, (256, 256), dtype=np.uint8)
    score, ratio = _fft_score(gray)
    assert 0 <= score <= 100 and ratio > 0
    img = Image.fromarray(np.random.default_rng(2).integers(0, 255, (128, 128, 3), dtype=np.uint8))
    ela_score, ela_map = _ela(img)
    assert 0 <= ela_score <= 100
    assert ela_map.shape == (128, 128)


def test_analyze_image_outputs_and_honesty():
    res = analyze_image_bytes(_noise_image())
    assert res["modality"] == "image"
    assert 1.0 <= res["ai_probability"] <= 98.5
    assert round(res["ai_probability"] + res["real_probability"], 1) == 100.0
    assert res["category"] in ("fully_ai", "partially_ai_edited", "real", "uncertain")
    assert len(res["grid"]) == 4 and len(res["grid"][0]) == 4
    assert res["heatmap_png"].startswith("data:image/png;base64,")
    assert len(res["signal_breakdown"]) == 5


def test_ai_metadata_marker_detected():
    img = Image.fromarray(np.random.default_rng(3).integers(0, 255, (128, 128, 3), dtype=np.uint8))
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("Software", "Midjourney v6")
    buf = io.BytesIO()
    img.save(buf, "PNG", pnginfo=info)
    res = analyze_image_bytes(buf.getvalue(), with_heatmap=False)
    assert res["metadata"]["ai_marker"] == "midjourney"
    assert res["category"] == "fully_ai"


def test_api_image_upload_and_validation(client):
    ok = client.post("/api/image", files={"file": ("a.png", _noise_image(), "image/png")})
    assert ok.status_code == 200
    assert "heatmap_png" in ok.json()

    bad_ext = client.post("/api/image", files={"file": ("a.txt", b"hello", "text/plain")})
    assert bad_ext.status_code == 400

    fake = client.post("/api/image", files={"file": ("a.png", b"not really a png file", "image/png")})
    assert fake.status_code == 400

    corrupt = client.post("/api/image", files={"file": ("a.png", b"\x89PNG\r\n\x1a\n" + b"junk" * 10, "image/png")})
    assert corrupt.status_code == 400
