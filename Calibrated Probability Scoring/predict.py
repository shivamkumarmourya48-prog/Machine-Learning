"""Score a CSV using the fitted models created by scoring.py."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def predict(source, destination):
    models = joblib.load(Path(__file__).parent / "results" / "models.joblib")
    data = pd.read_csv(source)
    columns = models["lr_raw"].feature_names_in_
    features = data.loc[:, columns].apply(pd.to_numeric)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("All six inputs must be finite numbers.")
    for name, model in models.items():
        data[name] = model.predict_proba(features)[:, 1]
    data.to_csv(destination, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()
    predict(args.source, args.destination)
