"""Imbalance analysis and resampling benchmark engine."""
from __future__ import annotations

import os
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SEED = 42
MAX_ROWS = int(os.getenv("MAX_ROWS", "6000"))  # keeps the RBF-SVM x 5-fold benchmark responsive / within RAM
MAX_CATEGORIES = 30        # one-hot cap for high-cardinality columns

STRATEGIES = ["Baseline", "Random Oversampling", "SMOTE", "ADASYN", "Cost-sensitive"]
CLASSIFIERS = ["Logistic Regression", "Random Forest", "SVM"]


class DatasetError(ValueError):
    """Raised for problems the user can fix (bad target column, too few samples...)."""


# ---------------------------------------------------------------- analysis
def severity(ratio: float) -> str:
    if ratio < 1.5:
        return "balanced"
    if ratio < 3:
        return "mild"
    if ratio < 10:
        return "moderate"
    if ratio < 50:
        return "severe"
    return "extreme"


def analyze(df: pd.DataFrame, target: str) -> dict:
    if target not in df.columns:
        raise DatasetError(f"Target column '{target}' not found.")
    y = df[target].dropna()
    if y.nunique() < 2:
        raise DatasetError("Target column needs at least two classes.")
    if y.nunique() > 20:
        raise DatasetError("Target has more than 20 unique values; it looks continuous, not a class label.")
    counts = y.value_counts()
    maj, mnr = int(counts.iloc[0]), int(counts.iloc[-1])
    ratio = maj / mnr
    return {
        "rows": int(len(df)),
        "features": int(df.shape[1] - 1),
        "target": target,
        "classes": [{"label": str(k), "count": int(v), "share": round(v / len(y), 4)}
                    for k, v in counts.items()],
        "majority_class": str(counts.index[0]),
        "minority_class": str(counts.index[-1]),
        "imbalance_ratio": round(ratio, 2),
        "severity": severity(ratio),
        "missing_target": int(df[target].isna().sum()),
    }


# ---------------------------------------------------------------- benchmark
def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    cat = [c for c in cat if X[c].nunique() <= MAX_CATEGORIES]
    parts = []
    if num:
        parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("sc", StandardScaler())]), num))
    if cat:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    if not parts:
        raise DatasetError("No usable feature columns (all high-cardinality text?).")
    return ColumnTransformer(parts)


def _make_classifier(name: str, cost_sensitive: bool):
    cw = "balanced" if cost_sensitive else None
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight=cw, random_state=SEED)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=150, class_weight=cw, n_jobs=-1, random_state=SEED)
    if name == "SVM":
        return SVC(kernel="rbf", class_weight=cw, random_state=SEED)  # AUC via decision_function
    raise ValueError(name)


def _resample(strategy: str, X: np.ndarray, y: np.ndarray):
    """Returns (X, y, note). Falls back gracefully when a class is too small for SMOTE/ADASYN."""
    if strategy in ("Baseline", "Cost-sensitive"):
        return X, y, None
    min_count = min(Counter(y).values())
    if strategy == "Random Oversampling":
        return (*RandomOverSampler(random_state=SEED).fit_resample(X, y), None)
    if min_count < 2:
        Xr, yr = RandomOverSampler(random_state=SEED).fit_resample(X, y)
        return Xr, yr, f"{strategy}: minority class has 1 sample, fell back to random oversampling"
    k = min(5, min_count - 1)
    sampler = SMOTE(k_neighbors=k, random_state=SEED) if strategy == "SMOTE" \
        else ADASYN(n_neighbors=k, random_state=SEED)
    try:
        return (*sampler.fit_resample(X, y), None)
    except (RuntimeError, ValueError) as e:  # ADASYN raises when no neighbours are from the majority class
        Xr, yr = RandomOverSampler(random_state=SEED).fit_resample(X, y)
        return Xr, yr, f"{strategy} failed ({str(e)[:60]}), fell back to random oversampling"


def _score(clf, X_te, y_te, n_classes: int, minority_idx: int) -> dict:
    pred = clf.predict(X_te)
    out = {
        "f1": f1_score(y_te, pred, average="macro"),
        "precision": precision_score(y_te, pred, average="macro", zero_division=0),
        "recall": recall_score(y_te, pred, average="macro", zero_division=0),
        "minority_f1": f1_score(y_te, pred, labels=[minority_idx], average=None, zero_division=0)[0],
        "roc_auc": None, "pr_auc": None,
    }
    try:
        if n_classes == 2:
            s = clf.predict_proba(X_te)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(X_te)
            out["roc_auc"] = roc_auc_score(y_te, s)
            out["pr_auc"] = average_precision_score(y_te, s)  # PR-AUC for the positive class (label 1)
        else:
            if hasattr(clf, "predict_proba"):
                scores = clf.predict_proba(X_te)
            else:  # SVC without probabilities: softmax over one-vs-rest decision scores
                d = clf.decision_function(X_te)
                e = np.exp(d - d.max(axis=1, keepdims=True))
                scores = e / e.sum(axis=1, keepdims=True)
            out["roc_auc"] = roc_auc_score(y_te, scores, multi_class="ovr", average="macro")
    except ValueError:
        pass
    return out


def _agg(vals: list):
    v = [x for x in vals if x is not None]
    if not v:
        return None, None
    return round(float(np.mean(v)), 4), round(float(np.std(v)), 4)


def run_benchmark(df: pd.DataFrame, target: str, n_folds: int = 5) -> dict:
    """Stratified k-fold benchmark. Preprocessing and resampling are fit on each training fold only."""
    info = analyze(df, target)
    df = df.dropna(subset=[target]).copy()
    if len(df) < 30:
        raise DatasetError("Need at least 30 labelled rows to benchmark.")

    truncated = False
    if len(df) > MAX_ROWS:
        df, _ = train_test_split(df, train_size=MAX_ROWS, stratify=df[target], random_state=SEED)
        truncated = True

    le = LabelEncoder()
    y = le.fit_transform(df[target].astype(str))
    n_classes = len(le.classes_)
    class_counts = np.bincount(y)
    if class_counts.min() < 3:
        raise DatasetError("Every class needs at least 3 samples to evaluate.")
    minority_idx = int(class_counts.argmin())
    folds = min(n_folds, int(class_counts.min()))
    if folds < 2:
        raise DatasetError("Not enough minority samples for cross-validation.")

    X_raw = df.drop(columns=[target]).reset_index(drop=True)
    _build_preprocessor(X_raw)  # fail fast if there are no usable columns

    collected = {(s, c): [] for s in STRATEGIES for c in CLASSIFIERS}
    times = {k: 0.0 for k in collected}
    sizes = {s: [] for s in STRATEGIES}
    notes: list[str] = []
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)

    for tr, te in skf.split(X_raw, y):
        pre = _build_preprocessor(X_raw)
        X_tr = pre.fit_transform(X_raw.iloc[tr])   # fit on the training fold only: no leakage
        X_te = pre.transform(X_raw.iloc[te])
        y_tr, y_te = y[tr], y[te]
        for strategy in STRATEGIES:
            Xs, ys, note = _resample(strategy, X_tr, y_tr)
            if note and note not in notes:
                notes.append(note)
            sizes[strategy].append(len(ys))
            for cname in CLASSIFIERS:
                t0 = time.time()
                clf = _make_classifier(cname, cost_sensitive=(strategy == "Cost-sensitive"))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    clf.fit(Xs, ys)
                    collected[(strategy, cname)].append(_score(clf, X_te, y_te, n_classes, minority_idx))
                times[(strategy, cname)] += time.time() - t0

    rows = []
    for (strategy, cname), folds_m in collected.items():
        row = {"strategy": strategy, "classifier": cname,
               "train_size": int(np.mean(sizes[strategy])), "seconds": round(times[(strategy, cname)], 2)}
        for metric in ("f1", "precision", "recall", "minority_f1", "roc_auc", "pr_auc"):
            mean, std = _agg([m[metric] for m in folds_m])
            row[metric], row[f"{metric}_std"] = mean, std
        rows.append(row)

    # Improvement of each resampling strategy over the baseline of the same classifier (macro-F1)
    base = {r["classifier"]: r["f1"] for r in rows if r["strategy"] == "Baseline"}
    for r in rows:
        b = base[r["classifier"]]
        r["f1_gain_pct"] = None if r["strategy"] == "Baseline" or not b else round((r["f1"] - b) / b * 100, 2)

    best = max(rows, key=lambda r: r["f1"])
    gains = [r for r in rows if r["f1_gain_pct"] is not None]
    best_gain = max(gains, key=lambda r: r["f1_gain_pct"], default=None)
    return {
        "analysis": info,
        "task": "binary" if n_classes == 2 else "multiclass",
        "folds": folds,
        "rows_used": int(len(y)),
        "truncated_to": MAX_ROWS if truncated else None,
        "strategies": STRATEGIES, "classifiers": CLASSIFIERS,
        "results": rows,
        "best": {"strategy": best["strategy"], "classifier": best["classifier"], "f1": best["f1"]},
        "best_gain": None if best_gain is None else {
            "strategy": best_gain["strategy"], "classifier": best_gain["classifier"],
            "f1_gain_pct": best_gain["f1_gain_pct"]},
        "notes": notes,
    }
