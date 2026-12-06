"""EquiLab AI REST API.

Endpoints
  GET  /api/health
  GET  /api/samples                      list built-in datasets
  POST /api/analyze                      multipart: file, target        -> class distribution + imbalance ratio
  POST /api/benchmark                    multipart: file, target        -> strategy x classifier results
  GET  /api/samples/{id}/analyze
  GET  /api/samples/{id}/benchmark
  POST /api/columns                      multipart: file                -> column names and a guess at the target
"""
import io
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import benchmark as bm
from .samples import SAMPLES, list_samples, load_sample

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

app = FastAPI(title="EquiLab AI", version="1.0.0")
_origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
_origins += [o.strip().rstrip("/") for o in os.getenv("FRONTEND_URL", "").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"])


async def _read_csv(file: UploadFile) -> pd.DataFrame:
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 25 MB.")
    if not raw:
        raise HTTPException(400, "Uploaded file is empty.")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:  # noqa: BLE001 - surface any parser failure as a 400
        raise HTTPException(400, f"Could not parse CSV: {e}") from e
    if df.shape[1] < 2:
        raise HTTPException(400, "CSV needs at least one feature column and a target column.")
    return df


def _guard(fn, *a, **k):
    try:
        return fn(*a, **k)
    except bm.DatasetError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/samples")
def samples():
    return list_samples()


@app.post("/api/columns")
async def columns(file: UploadFile = File(...)):
    df = await _read_csv(file)
    guess = next((c for c in df.columns if c.lower() in
                  {"target", "label", "class", "y", "is_fraud", "churn", "outcome", "diagnosis"}), df.columns[-1])
    return {"columns": [str(c) for c in df.columns], "rows": int(len(df)), "guess": str(guess)}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), target: str = Form(...)):
    df = await _read_csv(file)
    return _guard(bm.analyze, df, target)


@app.post("/api/benchmark")
async def benchmark(file: UploadFile = File(...), target: str = Form(...)):
    df = await _read_csv(file)
    return _guard(bm.run_benchmark, df, target)


def _sample_or_404(sample_id: str):
    if sample_id not in SAMPLES:
        raise HTTPException(404, f"Unknown sample '{sample_id}'.")
    return load_sample(sample_id)


@app.get("/api/samples/{sample_id}/analyze")
def sample_analyze(sample_id: str):
    df, target = _sample_or_404(sample_id)
    return _guard(bm.analyze, df, target)


@app.get("/api/samples/{sample_id}/benchmark")
def sample_benchmark(sample_id: str):
    df, target = _sample_or_404(sample_id)
    return _guard(bm.run_benchmark, df, target)


# In production (Docker / Hugging Face Spaces) the built frontend is served by this same app.
_static = Path(os.getenv("STATIC_DIR", Path(__file__).resolve().parents[2] / "static"))
if _static.is_dir():
    app.mount("/", StaticFiles(directory=_static, html=True), name="frontend")
