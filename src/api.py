"""FastAPI real-time fraud scoring API and interactive dashboard host."""

from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import METRICS_ARTIFACT_PATH, MODEL_ARTIFACT_PATH, WEB_DIR
from src.predict import FraudPredictor

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB safety limit for batch CSV uploads


class TransactionInput(BaseModel):
    """Input schema matching standard credit card transaction features."""

    Time: float = Field(..., ge=0.0, allow_inf_nan=False, description="Seconds elapsed since first transaction")
    Amount: float = Field(..., ge=0.0, allow_inf_nan=False, description="Transaction amount")
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0


@lru_cache(maxsize=1)
def get_predictor(model_path: str = str(MODEL_ARTIFACT_PATH)) -> FraudPredictor:
    return FraudPredictor.from_file(Path(model_path))


def create_app() -> FastAPI:
    app = FastAPI(
        title="Credit Card Fraud Detection API",
        description="Real-time & batch credit card fraud scoring service powered by ML.",
        version="1.0.0",
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        try:
            predictor = get_predictor()
            return {
                "status": "ok",
                "model_loaded": True,
                "model_name": predictor.model_name,
                "default_threshold": predictor.default_threshold,
            }
        except FileNotFoundError as exc:
            return {
                "status": "degraded",
                "model_loaded": False,
                "detail": str(exc),
            }

    @app.get("/api/metrics")
    def metrics() -> dict[str, Any]:
        if not METRICS_ARTIFACT_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Metrics file not found. Run 'python -m src.train' first.",
            )
        return json.loads(METRICS_ARTIFACT_PATH.read_text(encoding="utf-8"))

    @app.post("/api/predict")
    def predict_transaction(
        payload: TransactionInput,
        threshold: float | None = Query(default=None, ge=0.01, le=0.99),
    ) -> dict[str, Any]:
        try:
            predictor = get_predictor()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return predictor.predict_one(payload.model_dump(), threshold=threshold)

    @app.post("/api/predict/batch")
    async def predict_batch(
        file: UploadFile = File(...),
        threshold: float | None = Query(default=None, ge=0.01, le=0.99),
    ) -> dict[str, Any]:
        try:
            predictor = get_predictor()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded CSV exceeds the 10 MB limit.",
            )

        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
            return predictor.predict_batch(df, threshold=threshold)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()
