import io

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _csv(df):
    return {"file": ("d.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")}


def test_health_and_samples():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert len(client.get("/api/samples").json()) == 3


def test_analyze_sample():
    r = client.get("/api/samples/fraud/analyze").json()
    assert r["imbalance_ratio"] > 10 and r["severity"] in {"severe", "extreme"}


def test_benchmark_binary_shape():
    r = client.get("/api/samples/cancer/benchmark").json()
    assert len(r["results"]) == 5 * 3
    assert {x["strategy"] for x in r["results"]} == set(r["strategies"])
    assert all(0 <= x["f1"] <= 1 for x in r["results"])


def test_benchmark_multiclass():
    r = client.get("/api/samples/wine/benchmark").json()
    assert r["task"] == "multiclass" and len(r["results"]) == 15


def test_upload_with_categoricals_and_missing():
    import numpy as np
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.choice(["x", "y", "z"], n),
                       "c": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n))})
    df["label"] = (df.a + rng.normal(scale=0.5, size=n) > 1.4).astype(int)
    r = client.post("/api/benchmark", files=_csv(df), data={"target": "label"})
    assert r.status_code == 200, r.text


def test_bad_target_is_422():
    df = pd.DataFrame({"a": range(50), "b": range(50)})
    assert client.post("/api/analyze", files=_csv(df), data={"target": "nope"}).status_code == 422


def test_continuous_target_rejected():
    df = pd.DataFrame({"a": range(100), "y": [i * 0.37 for i in range(100)]})
    assert client.post("/api/benchmark", files=_csv(df), data={"target": "y"}).status_code == 422


def test_garbage_upload_is_400():
    r = client.post("/api/analyze", files={"file": ("x.csv", io.BytesIO(b""), "text/csv")}, data={"target": "y"})
    assert r.status_code == 400


def test_tiny_minority_falls_back():
    df = pd.DataFrame({"a": list(range(60)), "b": [i % 7 for i in range(60)], "y": [0] * 57 + [1] * 3})
    r = client.post("/api/benchmark", files=_csv(df), data={"target": "y"})
    assert r.status_code == 200, r.text
