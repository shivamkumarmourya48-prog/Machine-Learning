import io
import unittest

import numpy as np
from sklearn.ensemble import IsolationForest

from app import ROOT, app


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.sample = (ROOT / "examples/motors.csv").read_bytes()

    def post(self, content=None, **settings):
        data = self.sample if content is None else content
        return self.client.post("/api/detect", data={
            "file": (io.BytesIO(data), "sample.csv"), **settings
        })

    def test_reference_model(self):
        result = self.post(contamination="0.08", estimators="70").get_json()
        matrix = np.loadtxt(io.BytesIO(self.sample), delimiter=",", skiprows=1)
        model = IsolationForest(contamination=.08, n_estimators=70, random_state=42)
        model.fit(matrix)
        np.testing.assert_allclose(result["scores"], -model.score_samples(matrix))
        np.testing.assert_array_equal(result["labels"], model.predict(matrix))

    def test_contamination(self):
        low = self.post().get_json()
        high = self.post(contamination=".1").get_json()
        self.assertEqual(low["scores"], high["scores"])
        self.assertEqual(low["labels"].count(-1), 30)
        self.assertEqual(high["labels"].count(-1), 60)

    def test_features(self):
        result = self.post(features=["Temperature (C)"]).get_json()
        self.assertEqual(result["features"], ["Temperature (C)"])
        self.assertEqual(len(result["values"][0]), 1)
        self.assertEqual(self.post(features=["unknown"]).status_code, 400)

    def test_cleaning(self):
        data = b"x,category,constant\n" + b"1,A,4\n3,B,4\n,C,4\n" * 4
        result = self.post(data).get_json()
        self.assertEqual(result["ignored"], ["category", "constant"])
        self.assertEqual(result["imputed_rows"], [3, 6, 9, 12])
        self.assertEqual(result["values"][2], [2])

    def test_invalid_settings(self):
        for args in [{"contamination": "nan"}, {"contamination": ".6"},
                     {"estimators": "2"}, {"estimators": "bad"}]:
            self.assertEqual(self.post(**args).status_code, 400)

    def test_bad_csv(self):
        for content in (b"", b"x\n1\n", b"x,x\n1,2", b"\xff", b"x\n1,2",
                        b"a\n" + b"word\n"*20, b"x\n" + b"1\n"*10001):
            self.assertEqual(self.post(content).status_code, 400)
        with self.client.post("/api/detect", data=b"1"*3145729, content_type="multipart/form-data; boundary=demo") as response:
            self.assertEqual(response.status_code, 413)
            response.request.close()

    def test_routes(self):
        for path in ["/", "/health", "/plotly.js", "/examples/payments.csv"]:
            with self.client.get(path) as response:
                self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
