"""Stateless CSV analysis with Isolation Forest."""
import csv
import io
from pathlib import Path

import numpy as np
import plotly
from flask import Flask, jsonify, request, send_file, send_from_directory
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024
MISSING = {"", "na", "nan", "null", "n/a"}


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/plotly.js")
def chart_library():
    path = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    return send_file(path, max_age=86400)


@app.get("/examples/<name>")
def example(name):
    return send_from_directory(ROOT / "examples", name)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.errorhandler(413)
def too_large(_):
    return {"error": "Upload a CSV smaller than 3 MB."}, 413


def parse_csv(stream):
    reader = csv.reader(io.StringIO(stream.read().decode("utf-8-sig")), strict=True)
    names = [name.strip() for name in next(reader, [])]
    if not 1 <= len(names) <= 40 or len(set(names)) != len(names):
        raise ValueError("Use between 1 and 40 unique headers.")
    if any(not name or len(name) > 80 or not name.isprintable() for name in names):
        raise ValueError("Use nonempty, printable column names up to 80 characters.")
    rows = []
    for row in reader:
        if not row:
            continue
        if len(row) != len(names):
            raise ValueError(f"Check the field count near line {reader.line_num}.")
        rows.append(row)
        if len(rows) > 10000:
            raise ValueError("Use at most 10,000 rows.")
    if len(rows) < 10:
        raise ValueError("At least 10 data rows are required.")

    columns = {}
    for name, values in zip(names, zip(*rows)):
        try:
            vector = np.array([np.nan if v.strip().lower() in MISSING else float(v)
                               for v in values], dtype=float)
        except ValueError:
            continue  # Text fields never enter the model.
        if np.isinf(vector).any() or np.any(np.abs(vector) > 1e30):
            raise ValueError("Numeric values must be finite and within ±1e30.")
        if np.unique(vector[np.isfinite(vector)]).size > 1:
            columns[name] = vector
    if not columns:
        raise ValueError("Include a varying numeric column. Check the delimiter and values.")
    return columns, [name for name in names if name not in columns]


def analyze(upload, form):
    if not upload or not upload.filename.lower().endswith(".csv"):
        raise ValueError("Choose a .csv file.")
    try:
        fraction = float(form.get("contamination", "0.05"))
        trees = int(form.get("estimators", "100"))
    except ValueError:
        raise ValueError("Enter numeric model settings.") from None
    if not 0.001 <= fraction <= 0.5 or not 10 <= trees <= 500:
        raise ValueError("Use contamination 0.001–0.5 and 10–500 trees.")
    columns, ignored = parse_csv(upload.stream)
    selected = form.getlist("features") or list(columns)
    if len(set(selected)) != len(selected) or any(f not in columns for f in selected):
        raise ValueError("Select unique numeric features from the uploaded file.")
    matrix = np.column_stack([columns[f] for f in selected])
    missing = np.isnan(matrix)
    matrix = np.where(missing, np.nanmedian(matrix, axis=0), matrix)
    forest = IsolationForest(n_estimators=trees, contamination=fraction,
                             random_state=42, n_jobs=1)
    forest.fit(matrix)
    # Reverse sklearn's sign so larger scores mean more unusual observations.
    scores = -forest.score_samples(matrix)
    cutoff = -float(forest.offset_)
    labels = np.where(scores > cutoff, -1, 1)
    return dict(available=list(columns), ignored=ignored, features=selected,
                imputed=int(missing.sum()), values=matrix.tolist(),
                imputed_rows=(np.flatnonzero(missing.any(axis=1)) + 1).tolist(),
                labels=labels.tolist(), scores=scores.tolist(), cutoff=cutoff,
                contamination=fraction, estimators=trees)


@app.post("/api/detect")
def detect():
    try:
        return jsonify(analyze(request.files.get("file"), request.form))
    except (UnicodeError, csv.Error):
        return {"error": "Use a valid UTF-8 comma-separated CSV."}, 400
    except ValueError as exc:
        return {"error": str(exc)}, 400


if __name__ == "__main__":
    app.run(port=5000)
