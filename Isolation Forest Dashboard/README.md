# Outlier • Interactive Isolation Forest

Explore unusual observations in a CSV with Flask, scikit-learn and Plotly.js.
The app opens with 600 synthetic motor readings. Try the sliders, change the
visible axes, or upload your own data. No API key, database or external chart
service is required. The Python plotly package supplies Plotly.js locally.

![Motor sensor dashboard](Preview.png)

## Windows 11 quick start

Extract the ZIP. Install 64-bit Python 3.12 with the Python launcher.
Double-click start.bat, wait for Flask to start, then open
[the dashboard](http://127.0.0.1:5000). Keep the terminal open. Press Ctrl+C
to stop the server. The first install needs internet access. To start manually
in PowerShell from the extracted Outlier folder, run these commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Once installed, only the last command is needed. No PowerShell activation is required.

## macOS or Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open http://127.0.0.1:5000. The development server is for local use.

## Three-minute demonstration

1. Motor sensors has 600 rows of speed, temperature and vibration. At 5% contamination and 100 trees, 30 rows are flagged. The green circles are typical observations. Orange diamonds are candidates for review. Hover over them to read scores.
2. Increase contamination to 10%. This flags 60 rows on the example. The ranking stays the same because only the threshold changes. The API refits deterministically on each request to avoid retaining user data.
3. Change the tree count to 200. More trees average more random partitions. This can stabilize scores but increases computation and may change the ranking.
4. Set Y to vibration. Changing axes only redraws the chart. Unchecking a model feature reruns detection using the remaining features. With one feature, choose anomaly score as the other axis.
5. Reset model settings and choose Payment activity. This sample has 1,000 rows of transaction amount in INR, distance and order count. Review the highest scores, switch to all rows and export the results.
6. To test uploads, download either sample and drop it onto Upload CSV. Both datasets are simulated with seed 42. Run python examples.py to regenerate them.

## Data contract and interpretation

- Supply a UTF-8 comma-separated file with 1–40 unique headers, 10–10,000 data rows and a total multipart request size below 3 MiB. Blank lines are skipped. Use plain decimal numbers without currency symbols or thousands separators.
- Columns containing text, no observations or just one distinct numeric value are excluded. At least one varying numeric feature must remain. Review the feature list and deselect numeric IDs, targets and unrelated columns.
- Empty fields, NA, NaN, NULL and N/A in numeric features receive the column median. The summary counts replacements. The CSV export marks affected rows with imputed=1 and includes modeled values only. Row numbers start at 1 in original data order.
- Isolation Forest isolates points with random splits. Short isolation paths suggest unusual records. We display the negative of score_samples, so larger values mean more unusual. The cutoff is the negative of the fitted offset. Only scores strictly above it receive label -1. Other rows receive +1. Boundary ties may yield fewer flags than expected.
- Scores are not probabilities. The synthetic examples do not establish real fraud or fault detection accuracy. Review flagged cases with domain evidence. A normal-looking point in two dimensions can be unusual in another modeled feature.
- The browser resubmits the CSV when settings change after a 350 ms pause. Flask processes each request without a persistent dataset store. Multipart uploads may use temporary server files. Use non-sensitive data for public demos. Add authentication and rate limiting before exposing private workflows.

## API and testing

POST /api/detect accepts multipart form fields file, contamination (0.001–0.5),
estimators (10–500) and optional repeated features names. The JSON response
includes features, values, scores, labels, cutoff, imputation details and ignored
columns. Invalid input returns a JSON error with status 400 or 413.
GET /health returns HTTP 200 when the service is running.

```sh
curl -F "file=@examples/motors.csv" -F "contamination=0.05" -F "estimators=100" http://127.0.0.1:5000/api/detect
python -m unittest -v
```

Use curl.exe and .\.venv\Scripts\python.exe on Windows. Tests cover reference
scores and labels, parameters, CSV validation, features, missing values and routes.

## Docker and cloud deployment

Build from the folder containing Dockerfile. Run locally before deploying.

```sh
docker build -t outlier .
docker run --rm -p 8080:8080 outlier
```

Open http://localhost:8080/health and then http://localhost:8080.
The container runs Gunicorn as a non-root user and reads PORT, defaulting to 8080.

For a Docker web service on Render, push the extracted project contents to
a Git repository with Dockerfile at the repository root. Create a web service
from that repository, select Docker and point the service to ./Dockerfile.
If the project is in a subfolder, set the service root to that folder.
Use the image's default command, set PORT to 8080 and use /health for health
checks. Deploy, check the service logs, then open the assigned HTTPS URL and
confirm the motor example loads. No persistent disk is required. Hosting may
incur charges. The package contains deployment configuration, not a hosted instance.

## Source files

- app.py handles parsing, validation, model fitting and API responses.
- static/index.html, style.css and app.js implement the interactive interface.
- examples/ contains two CSVs. examples.py generates both.
- test_app.py contains the backend regression tests.
