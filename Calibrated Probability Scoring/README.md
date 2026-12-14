# Customer churn probability scoring

Open Calibration.ipynb for the worked analysis or read Calibration_Report.pdf. The
notebook contains the training code and outputs. It can run independently with
the packages in requirements.txt. The ZIP includes trained models for local use.

## Windows PowerShell

Extract the entire folder. In that folder, run the following with Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scoring.py
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe predict.py example.csv scored.csv
```

Training is optional for inference if the bundled models and pinned versions are used.
Only load trusted joblib files. Rerunning scoring.py replaces generated results
and example.csv. The PDF and notebook outputs document the original run.

## Inputs and outputs

Use example.csv as a template. Each row is a synthetic customer. Enter months_active
(1–72), monthly_fee (200–1500 in simulated currency units), support_calls (count),
usage_drop_pct (-20 to 80, negative means growth), monthly_contract (1 for monthly,
0 otherwise), and late_payments (count). Keep the column names. The program
appends six probabilities of churn next month. lr means logistic regression and
rf means random forest. raw, sigmoid and isotonic identify the calibration method.

- results/probabilities.csv contains held-out inputs, outcomes, simulation truth and scores.
- results/metrics.csv compares the six methods. truth_mae is mean absolute deviation
  from simulation truth. flagged_50 counts scores at or above 0.50.
- results/bins.csv gives the counts and means behind reliability.png. Bin 0 starts at
  zero and bin 9 ends at one. Empty bins are omitted.
- results/models.joblib stores all six fitted estimators.

The generator in scoring.py is the data source. Seed 42 fixes the experiment.
No customer records, downloads or API keys are needed. Results illustrate a single
synthetic population and do not establish performance for a real business.
