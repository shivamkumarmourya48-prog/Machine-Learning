# Handwritten digit detection • Model evaluation dashboard

Open **Dashboard.html** directly in Chrome or Edge. It runs offline without a
server, Python installation or internet connection. The Model cards & analysis
tab contains the written findings and limitations. On a small screen, scroll
the comparison table sideways to see every metric.

## Demonstration
1. At 0.50 compare the 34 images flagged by the forest with the 66 flagged by logistic regression.
2. Select False negatives to inspect missed eights. Switch classifiers and use Row % to compare recall.
3. Move the score threshold. The confusion matrix, flags, precision, recall, F1 and ROC markers update. Zoom focuses on false positive rates below 0.20 and recall above 0.80. Points outside that region are hidden during zoom.
4. Export metrics CSV saves the current cutoff for both classifiers. Reset restores the original view.

## Data and results
The source is the [UCI Optical Recognition of Handwritten Digits dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
by E. Alpaydin and C. Kaynak, distributed in scikit-learn as load_digits.
The image gallery renders 8 by 8 pixel intensities from the real test samples.
We treat eight as positive and all other digits as negative. The class weighting
is confined to training. The underlying ten-class data is roughly balanced.

predictions.csv contains the original sample index, true digit, binary label
and two positive-class scores. metrics.csv summarizes performance at 0.50.
The columns tn, fp, fn and tp count true negatives, false positives, false negatives
and true positives. AP means average precision. Results reflect one split.
The explanations in template.html describe the supplied experiment. Update
those passages if you change the data split, target, models or training settings.

## Rebuild on Windows (optional)

In PowerShell inside the extracted DigitReview folder with Python 3.12 installed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
Start-Process .\Dashboard.html
```

train.py rebuilds Dashboard.html from template.html and replaces both CSV files.
All data is bundled with scikit-learn. No API keys are needed.

## Optional verification

With Node.js on PATH, run the following to compare the JavaScript metrics
with scikit-learn for every threshold from 0 to 1 in steps of 0.01.

```powershell
.\.venv\Scripts\python.exe verify.py
```

The separate browser test checks controls, downloads and two screen widths.

```powershell
.\.venv\Scripts\python.exe -m pip install playwright
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe test_dashboard.py
```
