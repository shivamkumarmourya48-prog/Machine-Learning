"""Compare the dashboard's JS scoring functions with scikit-learn using Node.js."""
import json
import subprocess

import pandas as pd

from train import ROOT, evaluate

html = (ROOT / "Dashboard.html").read_text(encoding="utf-8")
script = html.split("<script>")[1].split("</script>")[0]
# Test the actual functions without requesting a browser or drawing the UI.
prefix = script.split("function update()")[0]
checks = """
let cutoff = 0;
const document = {getElementById: () => ({value:cutoff})};
for (cutoff = 0; cutoff <= 100; cutoff++) {
    console.log(JSON.stringify(keys.map(compute)));
}
"""
output = subprocess.check_output(["node"], input=prefix + checks, text=True)
rows = pd.read_csv(ROOT / "predictions.csv", float_precision="round_trip")
assert len(output.splitlines()) == 101
for step, line in enumerate(output.splitlines()):
    for key, actual in zip(("linear", "forest"), json.loads(line)):
        expected = evaluate(rows.is_eight, rows[key], step / 100)
        for metric, value in expected.items():
            assert abs(actual[metric] - value) < 1e-10, (step, key, metric)
subprocess.run(["node", "--check"], input=script, text=True, check=True)
print("Both models passed all 101 threshold checks and JS syntax validation.")
