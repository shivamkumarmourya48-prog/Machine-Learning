import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from predict import predict
from scoring import customers, reliability, split_rows


class ScoringTests(unittest.TestCase):
    def test_bins(self):
        table = reliability([0, 1, 1, 0], [0, 0.5, 0.75, 1], bins=2)
        self.assertEqual(table["count"].tolist(), [1, 3])
        self.assertAlmostEqual(np.average(table.gap, weights=table["count"]), 0.0625)

    def test_split(self):
        _, y, _ = customers()
        groups = split_rows(y)
        self.assertEqual(list(map(len, groups)), [12000, 4000, 4000])
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)), y.index)

    def test_saved_models(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "predictions.csv"
            predict("example.csv", output)
            actual = pd.read_csv(output).iloc[:, -6:]
            expected = pd.read_csv("results/probabilities.csv").head(5)
            np.testing.assert_allclose(actual, expected[actual.columns], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
