"""
Application entrypoint.

Run:
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
"""

from backend.main import app

