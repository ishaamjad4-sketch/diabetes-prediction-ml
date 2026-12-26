import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from diabetes_ml.model import build_pipeline, predict, save_artifacts, train
from diabetes_ml.schema import FEATURES, mark_missing_measurements, validate_features


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv("data/diabetes.csv")
        cls.model, cls.report = train(cls.data)

    def test_schema_reorders_columns(self):
        row = self.data.loc[:, list(reversed(FEATURES))].iloc[:1]
        self.assertEqual(list(validate_features(row).columns), list(FEATURES))

    def test_missing_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_features(pd.DataFrame([{"Age": 30}]))

    def test_zero_placeholders_are_marked(self):
        row = self.data.loc[:, list(FEATURES)].iloc[:1].copy()
        row["Pregnancies"] = 0
        row["Glucose"] = 0
        cleaned = mark_missing_measurements(row)
        self.assertEqual(cleaned.iloc[0]["Pregnancies"], 0)
        self.assertTrue(np.isnan(cleaned.iloc[0]["Glucose"]))

    def test_negative_values_are_rejected(self):
        row = self.data.loc[:, list(FEATURES)].iloc[:1].copy()
        row["Age"] = -1
        with self.assertRaises(ValueError):
            validate_features(row)

    def test_training_report_and_prediction(self):
        self.assertEqual(self.report["training_rows"] + self.report["test_rows"], len(self.data))
        self.assertTrue(0 <= self.report["test_metrics"]["roc_auc"] <= 1)
        example = json.loads(Path("examples/patient.json").read_text(encoding="utf-8"))
        self.assertIn(predict(self.model, example)["model_class"], [0, 1])

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path, report_path = Path(tmp) / "model.joblib", Path(tmp) / "metrics.json"
            save_artifacts(self.model, self.report, model_path, report_path)
            loaded = joblib.load(model_path)
            row = self.data.loc[:2, list(FEATURES)]
            np.testing.assert_array_equal(self.model.predict(row), loaded.predict(row))
            self.assertEqual(json.loads(report_path.read_text())["seed"], 42)


if __name__ == "__main__":
    unittest.main()
