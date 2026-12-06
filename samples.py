"""Built-in demo datasets so the app works without uploading anything."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine, make_classification

SEED = 42


def _synthetic_fraud() -> pd.DataFrame:
    X, y = make_classification(n_samples=6000, n_features=12, n_informative=6, n_redundant=2,
                               weights=[0.97, 0.03], class_sep=0.8, flip_y=0.01, random_state=SEED)
    df = pd.DataFrame(X, columns=[f"f{i + 1}" for i in range(X.shape[1])])
    df["is_fraud"] = y
    return df


def _breast_cancer_imbalanced() -> pd.DataFrame:
    d = load_breast_cancer(as_frame=True)
    df = d.frame.copy()
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    df = df.drop(columns="target")
    df = df[[c for c in df.columns if c.endswith("error")] + ["diagnosis"]]  # weakest features: a realistic, harder task
    mal = df[df.diagnosis == "malignant"].sample(frac=0.2, random_state=SEED)  # ~42 malignant
    return pd.concat([mal, df[df.diagnosis == "benign"]]).sample(frac=1, random_state=SEED).reset_index(drop=True)


def _wine_imbalanced() -> pd.DataFrame:
    df = load_wine(as_frame=True).frame.copy()
    df["cultivar"] = df["target"].map({0: "class_0", 1: "class_1", 2: "class_2"})
    df = df.drop(columns="target")
    keep = [df[df.cultivar == "class_1"], df[df.cultivar == "class_0"].sample(25, random_state=SEED),
            df[df.cultivar == "class_2"].sample(12, random_state=SEED)]
    return pd.concat(keep).sample(frac=1, random_state=SEED).reset_index(drop=True)


SAMPLES = {
    "fraud": {"title": "Synthetic fraud detection", "target": "is_fraud", "build": _synthetic_fraud,
              "blurb": "6,000 transactions, about 3% fraud. Binary, severe imbalance."},
    "cancer": {"title": "Breast cancer (down-sampled)", "target": "diagnosis", "build": _breast_cancer_imbalanced,
               "blurb": "UCI Wisconsin data with malignant cases reduced to roughly 1 in 9."},
    "wine": {"title": "Wine cultivars (multiclass)", "target": "cultivar", "build": _wine_imbalanced,
             "blurb": "Three classes at 71 / 25 / 12 samples. Shows multiclass handling."},
}


def list_samples():
    return [{"id": k, "title": v["title"], "target": v["target"], "blurb": v["blurb"]} for k, v in SAMPLES.items()]


def load_sample(sample_id: str):
    s = SAMPLES[sample_id]
    return s["build"](), s["target"]
