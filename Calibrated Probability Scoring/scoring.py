"""Reproducible churn probability experiment. Run with Python 3.12."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
OUT = Path("results")
NAMES = {"lr": "Logistic regression", "rf": "Random forest"}
METHODS = {"raw": "Uncalibrated", "sigmoid": "Sigmoid", "isotonic": "Isotonic"}


# %% Data
def customers(n=20000):
    """Simulate one snapshot per customer and a next-month churn outcome."""
    rng = np.random.default_rng(SEED)
    x = pd.DataFrame({
        "months_active": rng.integers(1, 73, n),
        "monthly_fee": rng.integers(200, 1501, n),
        "support_calls": rng.poisson(1.5, n),
        "usage_drop_pct": rng.uniform(-20, 80, n).round(2),
        "monthly_contract": rng.binomial(1, 0.55, n),
        "late_payments": rng.poisson(0.6, n),
    })
    # Nonlinear effects and an interaction make the linear baseline imperfect.
    log_odds = (
        -3.7 + 0.001 * x.monthly_fee - 0.02 * x.months_active
        + 0.9 * x.monthly_contract + 0.55 * x.late_payments
        + 1.6 * (x.support_calls >= 3) + 2.4 * (x.usage_drop_pct > 45)
        + 1.1 * (x.months_active <= 8) * x.monthly_contract
    )
    truth = expit(log_odds)
    return x, pd.Series(rng.binomial(1, truth), index=x.index), truth


def split_rows(y):
    development, test = train_test_split(
        y.index, test_size=0.2, stratify=y, random_state=SEED
    )
    train, cal = train_test_split(
        development, test_size=0.25, stratify=y.loc[development], random_state=SEED
    )
    assert len(set(train) | set(cal) | set(test)) == len(y)
    return train, cal, test


# %% Fit
def fit_models(x, y, train, cal):
    models = {
        "lr": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "rf": RandomForestClassifier(
            n_estimators=180, min_samples_leaf=5, random_state=SEED, n_jobs=2
        ),
    }
    fitted = {}
    for key, base in models.items():
        base.fit(x.loc[train], y.loc[train])
        fitted[key + "_raw"] = base
        for method in ("sigmoid", "isotonic"):
            # Freeze the trained classifier. Only the mapping sees calibration labels.
            model = CalibratedClassifierCV(FrozenEstimator(base), method=method, ensemble=False)
            fitted[key + "_" + method] = model.fit(x.loc[cal], y.loc[cal])
    return fitted


# %% Diagnostics
def reliability(y, p, bins=10):
    """Left-closed bins, including 1 in the final bin. Omit empty bins."""
    ids = np.searchsorted(np.linspace(0, 1, bins + 1)[1:-1], p, side="right")
    rows = pd.DataFrame({"bin": ids, "outcome": np.asarray(y), "p": p})
    table = rows.groupby("bin").agg(
        count=("p", "size"), predicted=("p", "mean"), observed=("outcome", "mean")
    ).reset_index()
    table["gap"] = (table.predicted - table.observed).abs()
    return table


def evaluate(models, x_test, y_test, truth):
    scores = x_test.copy()
    scores["churn"] = y_test
    scores["simulated_probability"] = truth
    metrics, tables = [], {}
    for name, model in models.items():
        p = model.predict_proba(x_test)[:, 1]
        assert np.all((p >= 0) & (p <= 1))
        scores[name] = p
        table = reliability(y_test, p)
        tables[name] = table
        metrics.append({
            "model": name,
            "ece": np.average(table.gap, weights=table["count"]),
            "brier": brier_score_loss(y_test, p),
            "log_loss": log_loss(y_test, p),
            "auc": roc_auc_score(y_test, p),
            "truth_mae": np.mean(np.abs(p - truth)),
            "flagged_50": int((p >= 0.5).sum()),
        })
    return scores, pd.DataFrame(metrics).set_index("model"), tables


# %% Visual comparison
def plot_results(scores, tables):
    colors = ["#c25b23", "#1664b2", "#008574"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), height_ratios=[2.4, 1],
                             sharex=True, sharey="row", layout="constrained")
    for col, (key, title) in enumerate(NAMES.items()):
        top, bottom = axes[:, col]
        top.set_title(title, fontsize=14, weight="bold", color="#18304a")
        top.plot([0, 1], [0, 1], "--", color="#7b8797", label="Perfect calibration")
        for (method, label), color in zip(METHODS.items(), colors):
            name = key + "_" + method
            data = tables[name]
            top.plot(data.predicted, data.observed, "o-", color=color, ms=4, label=label)
            bottom.hist(scores[name], bins=np.linspace(0, 1, 11), histtype="step",
                        linewidth=2, color=color)
        top.set_ylim(-0.02, 1.02)
        top.set_xlim(0, 1)
        top.legend(frameon=False, fontsize=9)
        bottom.set_xlabel("Predicted probability of churn")
        for ax in (top, bottom):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Observed churn fraction")
    axes[1, 0].set_ylabel("Customers")
    fig.savefig(OUT / "reliability.png", dpi=170)
    plt.close(fig)


# %% Run
def main():
    OUT.mkdir(exist_ok=True)
    x, y, truth = customers()
    train, cal, test = split_rows(y)
    models = fit_models(x, y, train, cal)
    scores, metrics, tables = evaluate(models, x.loc[test], y.loc[test], truth.loc[test])
    scores.to_csv(OUT / "probabilities.csv", index_label="customer_id")
    metrics.to_csv(OUT / "metrics.csv")
    pd.concat(tables, names=["model", "row"]).to_csv(OUT / "bins.csv")
    plot_results(scores, tables)
    joblib.dump(models, OUT / "models.joblib", compress=3)
    x.loc[test].head(5).to_csv("example.csv", index=False)
    print(f"Train {len(train)} | Calibration {len(cal)} | Test {len(test)}")
    print(f"Test churn rate {y.loc[test].mean():.2%}")
    print(metrics.round(5).to_string())


if __name__ == "__main__":
    main()
