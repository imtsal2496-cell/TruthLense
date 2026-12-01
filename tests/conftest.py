"""Shared pytest configuration and test client fixture."""

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure backend directory is importable regardless of test runner cwd
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Isolate offline tests from any local backend/.env secrets
os.environ["ENVIRONMENT"] = "production"
os.environ["USE_GPU"] = "false"
os.environ["ALLOW_MODEL_DOWNLOAD"] = "false"
os.environ["ALLOWED_ORIGINS"] = "*"
os.environ["SEARCH_PROVIDER"] = "tavily"
os.environ["GEMINI_API_KEY"] = ""
os.environ["SEARCH_API_KEY"] = ""
os.environ["FACTCHECK_API_KEY"] = ""
os.environ["RATE_LIMIT_PER_MINUTE"] = "300"

from main import app  # noqa: E402


@pytest.fixture(scope="session")
def client() -> TestClient:
    """Provide a FastAPI TestClient for API endpoint verification."""
    return TestClient(app)
