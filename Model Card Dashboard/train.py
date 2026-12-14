"""Fit two minority-class detectors and build a self-contained HTML dashboard."""
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42


def evaluate(y, scores, threshold=0.5):
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return dict(precision=precision_score(y, predicted, zero_division=0),
                recall=recall_score(y, predicted), f1=f1_score(y, predicted),
                auc=roc_auc_score(y, scores), ap=average_precision_score(y, scores),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def main():
    data = load_digits()
    y = (data.target == 8).astype(int)
    train, test = train_test_split(range(len(y)), test_size=0.3, random_state=SEED,
                                   stratify=data.target)
    models = {
        "linear": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED)),
        "forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                         random_state=SEED, n_jobs=2),
    }
    results = pd.DataFrame({"sample": test, "digit": data.target[test], "is_eight": y[test]})
    metrics, curves = {}, {}
    for key, model in models.items():
        model.fit(data.data[train], y[train])
        scores = model.predict_proba(data.data[test])[:, 1]
        results[key] = scores
        metrics[key] = evaluate(y[test], scores)
        fpr, tpr, _ = roc_curve(y[test], scores)
        curves[key] = list(zip(fpr.tolist(), tpr.tolist()))
    results.to_csv(ROOT / "predictions.csv", index=False)
    summary = pd.DataFrame.from_dict(metrics, orient="index")
    summary.to_csv(ROOT / "metrics.csv", index_label="model")
    print(summary.to_string())
    payload = dict(rows=results.to_dict("records"), metrics=metrics, curves=curves,
                   images=data.data[test].astype(int).tolist())
    template = (ROOT / "template.html").read_text(encoding="utf-8")
    (ROOT / "Dashboard.html").write_text(
        template.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"))),
        encoding="utf-8")


if __name__ == "__main__":
    main()
