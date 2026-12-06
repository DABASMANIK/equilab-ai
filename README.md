# EquiLab AI: class imbalance detection and benchmarking

Upload a CSV (or pick a built-in sample), pick the target column, and EquiLab reports the class distribution and imbalance ratio. It then benchmarks five setups (baseline plus four fixes) across three classifiers.

**Strategies:** Random Oversampling, SMOTE, ADASYN, Cost-sensitive learning (balanced class weights), plus an untouched Baseline for comparison.
**Classifiers:** Logistic Regression, Random Forest, SVM (RBF).
**Metrics:** macro F1, minority-class F1, ROC-AUC, PR-AUC (binary), precision, recall. All are mean ± std over stratified 5-fold CV.

Preprocessing (impute, scale, one-hot) and resampling are fit on each training fold only, so there is no leakage.

## Run it
```bash
# backend (Python 3.10+)
cd backend
pip install -r requirements.txt
uvicorn app.main:app --port 8000
pytest -q                     # optional: 9 tests

# frontend (Node 18+), in a second terminal
cd frontend
npm install
npm run dev                   # http://localhost:3000
```
If the API is elsewhere, copy `.env.example` to `.env.local` and set `NEXT_PUBLIC_API_URL`.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/samples` | list built-in datasets |
| POST | `/api/columns` | CSV columns and a target guess |
| POST | `/api/analyze` | class counts, imbalance ratio, severity |
| POST | `/api/benchmark` | full strategy x classifier results |
| GET | `/api/samples/{id}/analyze` and `/benchmark` | same, for built-in samples |

Swagger docs at http://localhost:8000/docs.

## Layout
```
backend/app/benchmark.py   analysis + CV benchmark engine
backend/app/samples.py     demo datasets
backend/app/main.py        FastAPI routes
frontend/app/page.tsx      workflow UI
frontend/components/       distribution chart, results chart + table
```

## Limits
Datasets above 6,000 rows are stratified-sampled to keep the SVM benchmark responsive. Uploads are capped at 25 MB. High-cardinality text columns (over 30 categories) are ignored.

## Measured results (built-in samples, 5-fold CV, macro F1)
The best F1 gain over baseline was **+13.9%** on the synthetic fraud sample (Random Forest + ADASYN). Resampling did not help every case. It hurt SVM on fraud and hurt most models on the breast-cancer sample. That is a real finding, not a bug. Quote the number your own run gives you.

## Deploy free on Render (no card)
1. Push this folder to GitHub (repo root = this folder, so `Dockerfile` is at the top).
2. render.com, sign up with GitHub, then New, Web Service, pick the repo.
3. Language: **Docker**, Instance type: **Free**.
4. Environment variable `MAX_ROWS` = `3000` (the free instance has 512 MB RAM).
5. Create Web Service. The first build takes about 8 minutes. Your link is `https://<name>.onrender.com`.
The free service sleeps after 15 idle minutes and takes about a minute to wake.
