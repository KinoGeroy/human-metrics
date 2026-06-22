from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from scripts.build_dataset import validate_no_leakage
from scripts.extract_features import derivatives, positive_dt_seconds, spectral_features
from scripts.train_models import aggregate_session_predictions, grouped_bootstrap_intervals


FEATURE_CONFIG = {
    "windowing": {"min_points": 16},
}


class FeatureExtractionTests(unittest.TestCase):
    def test_time_deltas_are_converted_from_milliseconds_to_seconds(self):
        result = positive_dt_seconds(np.array([1000.0, 1010.0, 1035.0]))
        np.testing.assert_allclose(result, np.array([0.01, 0.025]))

    def test_non_positive_deltas_do_not_create_physical_spikes(self):
        velocity, acceleration, jerk, dt = derivatives(
            np.array([0.0, 0.1, 0.2]),
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 100.0]),
        )
        self.assertEqual(dt[0], 0.0)
        self.assertEqual(velocity[1], 0.0)
        self.assertTrue(np.isfinite(acceleration).all())
        self.assertTrue(np.isfinite(jerk).all())

    def test_spectral_transform_excludes_dc_component(self):
        signal = np.ones(64)
        t_ms = np.arange(64, dtype=float) * 10.0
        features, report = spectral_features(signal, t_ms, FEATURE_CONFIG)
        self.assertLessEqual(report["dc_abs"], 1e-9)
        self.assertEqual(features["v_power_0_5_3hz"], 0.0)
        self.assertEqual(features["v_power_8_12hz"], 0.0)

    def test_spectral_transform_resamples_irregular_timestamps(self):
        t_ms = np.cumsum(np.resize(np.array([8.0, 12.0, 10.0]), 96))
        signal = np.sin(2 * np.pi * 5 * t_ms / 1000.0)
        _, report = spectral_features(signal, t_ms, FEATURE_CONFIG)
        self.assertGreaterEqual(report["resampled_points"], 64)
        self.assertGreater(report["dt_cv"], 0.0)


class SessionEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.predictions = pd.DataFrame({
            "split": ["validation"] * 4,
            "session": ["human", "human", "bot", "bot"],
            "origin_group_id": ["h", "h", "b", "b"],
            "model": ["XGBoost"] * 4,
            "label": [0, 0, 1, 1],
            "score": [0.1, 0.2, 0.8, 0.9],
        })

    def test_session_aggregation_produces_one_row_per_session(self):
        result = aggregate_session_predictions(self.predictions, "median")
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result.set_index("session").loc["human", "score"], 0.15)
        self.assertAlmostEqual(result.set_index("session").loc["bot", "score"], 0.85)

    def test_grouped_bootstrap_returns_interval_for_each_metric(self):
        result = grouped_bootstrap_intervals(
            self.predictions,
            threshold=0.5,
            level="window",
            n_bootstrap=50,
            seed=42,
        )
        self.assertIn("roc_auc", set(result["metric"]))
        self.assertTrue((result["bootstrap_samples"] > 0).all())


class LeakageTests(unittest.TestCase):
    def test_origin_group_overlap_is_detected(self):
        dataset = pd.DataFrame({
            "split": ["train", "validation"],
            "origin_group_id": ["shared", "shared"],
            "source_human_session_id": ["source-a", "source-b"],
            "external_id": ["session-a", "session-b"],
            "x": [0.1, 0.2],
            "y": [0.1, 0.2],
            "t": [1.0, 2.0],
            "label": [0, 1],
        })
        report = validate_no_leakage(dataset)
        self.assertTrue(report["origin_group_leakage"])
        self.assertEqual(report["origin_group_overlaps"]["train_validation"], ["shared"])


if __name__ == "__main__":
    unittest.main()
