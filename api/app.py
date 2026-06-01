"""
FastAPI service for Home Credit application fraud/risk screening.
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predict import FraudModelRegistry, explain, predict, predict_batch

logging.basicConfig(level=logging.INFO, format='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}')
logger = logging.getLogger("fraud_risk_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        FraudModelRegistry.load()
        logger.info("Fraud/risk model ready.")
    except FileNotFoundError as exc:
        logger.warning(str(exc))
    yield


app = FastAPI(
    title="Home Credit Application Fraud/Risk API",
    description="Two-stage anomaly and supervised screening for suspicious high-risk loan applications.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


@app.middleware("http")
async def latency_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Response-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
    return response


class Application(BaseModel):
    NAME_CONTRACT_TYPE: str = "Cash loans"
    CODE_GENDER: str = "F"
    FLAG_OWN_CAR: str = "N"
    FLAG_OWN_REALTY: str = "Y"
    CNT_CHILDREN: int = Field(0, ge=0)
    AMT_INCOME_TOTAL: float = Field(..., gt=0)
    AMT_CREDIT: float = Field(..., gt=0)
    AMT_ANNUITY: Optional[float] = Field(None, ge=0)
    AMT_GOODS_PRICE: Optional[float] = Field(None, ge=0)
    NAME_INCOME_TYPE: str = "Working"
    NAME_EDUCATION_TYPE: str = "Secondary / secondary special"
    NAME_FAMILY_STATUS: str = "Married"
    NAME_HOUSING_TYPE: str = "House / apartment"
    DAYS_BIRTH: int = Field(..., le=-1)
    DAYS_EMPLOYED: int = Field(...)
    DAYS_REGISTRATION: Optional[float] = None
    DAYS_ID_PUBLISH: Optional[float] = None
    EXT_SOURCE_1: Optional[float] = Field(None, ge=0, le=1)
    EXT_SOURCE_2: Optional[float] = Field(None, ge=0, le=1)
    EXT_SOURCE_3: Optional[float] = Field(None, ge=0, le=1)

    model_config = {
        "json_schema_extra": {
            "example": {
                "AMT_INCOME_TOTAL": 162000,
                "AMT_CREDIT": 406597.5,
                "AMT_ANNUITY": 24700.5,
                "AMT_GOODS_PRICE": 351000,
                "DAYS_BIRTH": -12005,
                "DAYS_EMPLOYED": -4542,
                "DAYS_REGISTRATION": -3648,
                "DAYS_ID_PUBLISH": -2120,
                "EXT_SOURCE_2": 0.262949,
                "EXT_SOURCE_3": 0.139376,
            }
        }
    }


class FraudRiskResponse(BaseModel):
    request_id: str
    fraud_risk_probability: float
    decision: str
    anomaly_score: float
    model_version: str
    latency_ms: Optional[float] = None


class BatchRequest(BaseModel):
    applications: list[Application] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    request_id: str
    count: int
    predictions: list[FraudRiskResponse]


@app.get("/", tags=["Meta"])
def root():
    return {"service": "Home Credit Application Fraud/Risk API", "version": "2.0.0", "docs": "/docs"}


@app.get("/healthz", tags=["Ops"])
def health():
    return {"status": "ok"}


@app.get("/readyz", tags=["Ops"])
def ready():
    try:
        _, meta = FraudModelRegistry.load()
        return {"status": "ready", "model_sha": meta["sha256"][:12] if meta else "unknown"}
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))


@app.get("/v1/model/info", tags=["Model"])
def model_info():
    try:
        _, meta = FraudModelRegistry.load()
        return meta
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/v1/predict", response_model=FraudRiskResponse, tags=["Scoring"])
def score_application(application: Application):
    start = time.perf_counter()
    try:
        result = predict(application.model_dump())
    except Exception as exc:
        logger.error("Prediction error: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed.")
    return FraudRiskResponse(
        request_id=str(uuid.uuid4()),
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
        **result,
    )


@app.post("/v1/predict/batch", response_model=BatchResponse, tags=["Scoring"])
def score_batch(batch: BatchRequest):
    records = [application.model_dump() for application in batch.applications]
    try:
        results = predict_batch(records)
    except Exception as exc:
        logger.error("Batch prediction error: %s", exc)
        raise HTTPException(status_code=500, detail="Batch prediction failed.")
    request_id = str(uuid.uuid4())
    return BatchResponse(
        request_id=request_id,
        count=len(results),
        predictions=[FraudRiskResponse(request_id=request_id, latency_ms=None, **result) for result in results],
    )


@app.post("/v1/explain", tags=["Explainability"])
def explain_application(application: Application):
    return explain(application.model_dump())


@app.post("/v1/model/reload", tags=["Ops"])
def reload_model():
    try:
        _, meta = FraudModelRegistry.reload()
        return {"status": "reloaded", "model_sha": meta["sha256"][:12] if meta else "unknown"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
