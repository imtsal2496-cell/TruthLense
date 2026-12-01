"""Tests for environment-only secret handling, defaults, startup checks, and deploy safety."""

import logging
import re
from pathlib import Path

from config import Settings, check_startup_secrets

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
DEPLOY_DIR = PROJECT_ROOT / "deploy"


def test_settings_defaults_without_env(monkeypatch):
    for var in (
        "ENVIRONMENT",
        "USE_GPU",
        "ALLOW_MODEL_DOWNLOAD",
        "ALLOWED_ORIGINS",
        "SEARCH_PROVIDER",
        "GEMINI_API_KEY",
        "SEARCH_API_KEY",
        "FACTCHECK_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    s = Settings()
    assert s.ENVIRONMENT == "production"
    assert s.USE_GPU is False
    assert s.ALLOW_MODEL_DOWNLOAD is False
    assert s.ALLOWED_ORIGINS == "*"
    assert s.SEARCH_PROVIDER == "tavily"
    assert s.GEMINI_API_KEY == ""
    assert s.SEARCH_API_KEY == ""
    assert s.FACTCHECK_API_KEY == ""


def test_empty_string_env_values_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "")
    monkeypatch.setenv("USE_GPU", "")
    monkeypatch.setenv("ALLOW_MODEL_DOWNLOAD", "  ")
    monkeypatch.setenv("ALLOWED_ORIGINS", "")
    monkeypatch.setenv("SEARCH_PROVIDER", "")

    s = Settings()
    assert s.ENVIRONMENT == "production"
    assert s.USE_GPU is False
    assert s.ALLOW_MODEL_DOWNLOAD is False
    assert s.ALLOWED_ORIGINS == "*"
    assert s.SEARCH_PROVIDER == "tavily"


def test_startup_check_reports_only_names_and_never_values(capsys, caplog):
    dummy_gemini = "DUMMY-SECRET-GEMINI-VALUE-998877"
    dummy_search = "DUMMY-SECRET-SEARCH-VALUE-112233"
    s = Settings(
        GEMINI_API_KEY=dummy_gemini,
        SEARCH_API_KEY=dummy_search,
        FACTCHECK_API_KEY="",
    )

    with caplog.at_level(logging.INFO, logger="truthlens.config"):
        report = check_startup_secrets(s)

    out = capsys.readouterr().out
    assert "GEMINI_API_KEY" in report["configured"]
    assert "SEARCH_API_KEY" in report["configured"]
    assert report["missing"] == ["FACTCHECK_API_KEY"]
    assert "FACTCHECK_API_KEY" in out
    assert dummy_gemini not in out
    assert dummy_search not in out
    assert dummy_gemini not in caplog.text
    assert dummy_search not in caplog.text


def test_env_example_has_required_empty_vars():
    env_ex = BACKEND_DIR / ".env.example"
    assert env_ex.is_file()
    entries = {}
    for line in env_ex.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k, v = stripped.split("=", 1)
            entries[k] = v

    expected = [
        "ENVIRONMENT",
        "USE_GPU",
        "ALLOW_MODEL_DOWNLOAD",
        "ALLOWED_ORIGINS",
        "GEMINI_API_KEY",
        "SEARCH_PROVIDER",
        "SEARCH_API_KEY",
        "FACTCHECK_API_KEY",
    ]
    for key in expected:
        assert key in entries
        assert entries[key] == ""


def test_gitignore_and_deploy_contain_no_secrets_or_real_env():
    for gi in (PROJECT_ROOT / ".gitignore", BACKEND_DIR / ".gitignore", DEPLOY_DIR / ".gitignore"):
        assert gi.is_file()
        assert ".env" in gi.read_text(encoding="utf-8").splitlines()

    secret_pat = re.compile(
        r"(AIza[0-9A-Za-z_-]{30,}|AQ\.[0-9A-Za-z._-]{20,}|tvly-[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z_-]{30,})"
    )

    for file_path in DEPLOY_DIR.rglob("*"):
        if not file_path.is_file():
            continue
        assert not (
            (file_path.name == ".env" or file_path.name.startswith(".env."))
            and file_path.name != ".env.example"
        ), f"Unexpected env file in deploy/: {file_path}"
        if file_path.suffix in {".py", ".js", ".json", ".md", ".txt", ".example", ".html"}:
            assert not secret_pat.search(file_path.read_text(encoding="utf-8", errors="ignore"))

    for py_file in BACKEND_DIR.rglob("*.py"):
        if ".venv" in py_file.parts:
            continue
        assert not secret_pat.search(py_file.read_text(encoding="utf-8", errors="ignore"))
