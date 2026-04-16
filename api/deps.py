"""
api/deps.py — FastAPI dependency injection helpers.

Services are stored in app.state (set before uvicorn starts in main.py).
"""
from __future__ import annotations

from fastapi import HTTPException, Request

from services.data_service import DataService
from services.database import DatabaseService


def get_db(request: Request) -> DatabaseService:
    db = getattr(request.app.state, "db_svc", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Database service not available.")
    return db


def get_data_svc(request: Request) -> DataService:
    svc = getattr(request.app.state, "data_svc", None)
    if svc is None:
        raise HTTPException(status_code=503, detail="Data service not available.")
    return svc


def get_engine(request: Request):
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Scanner engine not initialized.")
    return engine
