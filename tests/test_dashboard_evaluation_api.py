"""Focused tests for the dashboard's read-only evaluation artifact endpoints."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dashboard.server as dashboard_server
from dashboard.server import DashboardHandler


class DashboardEvaluationApiTests(unittest.TestCase):
    def setUp(self):
        self.handler = DashboardHandler.__new__(DashboardHandler)
        self.json_response = None
        self.file_response = None
        self.error_response = None
        self.handler._send_json = lambda data, status=200: setattr(
            self, "json_response", (data, status)
        )
        self.handler._send_file = lambda path, content_type: setattr(
            self, "file_response", (Path(path), content_type)
        )
        self.handler.send_error = lambda status, message: setattr(
            self, "error_response", (status, message)
        )

    def test_evaluation_endpoint_returns_csv_metrics_and_explicit_undefined(self):
        self.handler._handle_api_evaluation()
        data, status = self.json_response

        self.assertEqual(status, 200)
        self.assertEqual(data["schema_version"], "elliptic-evaluation-api-v1")
        self.assertEqual(data["status"], "available")
        self.assertEqual(len(data["models"]), 5)
        self.assertEqual(len(data["groups"]["classification"]), 10)
        self.assertEqual(len(data["groups"]["regression"]), 8)

        mape = next(row for row in data["groups"]["regression"] if row["metric"] == "mape")
        self.assertEqual(mape["results"]["gcn"]["status"], "undefined")
        self.assertIsNone(mape["results"]["gcn"]["value"])

        accuracy = next(row for row in data["groups"]["classification"] if row["metric"] == "accuracy")
        self.assertEqual(accuracy["results"]["gcn"]["status"], "calculated")
        self.assertAlmostEqual(accuracy["results"]["gcn"]["value"], 0.9092981403719256)
        self.assertEqual(accuracy["results"]["gcn"]["sample_count"], 16670)

    def test_before_preprocessing_loads_all_models_and_regression_metrics_from_current_directory(self):
        self.handler._handle_api_evaluation()
        data, status = self.json_response

        self.assertEqual(status, 200)
        before = data["before_preprocessing"]
        self.assertEqual(before["status"], "available")
        self.assertIsNone(before["reason"])
        self.assertEqual(
            before["source"],
            "evaluation_metrics/before_preprocessing/{model}.json and *_test_predictions.csv",
        )

        expected_sources = {
            "gcn": (
                "evaluation_metrics/before_preprocessing/gcn.json",
                "evaluation_metrics/before_preprocessing/gcn_test_predictions.csv",
            ),
            "graphsage": (
                "evaluation_metrics/before_preprocessing/graphsage.json",
                "evaluation_metrics/before_preprocessing/graphsage_test_predictions.csv",
            ),
            "gru": (
                "evaluation_metrics/before_preprocessing/gru.json",
                "evaluation_metrics/before_preprocessing/gru_test_predictions.csv",
            ),
            "logistic": (
                "evaluation_metrics/before_preprocessing/logistic_regression.json",
                "evaluation_metrics/before_preprocessing/logistic_regression_test_predictions.csv",
            ),
            "risk_scorer": (
                "evaluation_metrics/before_preprocessing/calibrated_risk_scorer.json",
                "evaluation_metrics/before_preprocessing/calibrated_risk_scorer_test_predictions.csv",
            ),
        }
        expected_regression_metrics = ("rmse", "mse", "mae", "mape", "r2", "nrmse", "medae", "bias")
        expected_classification_metrics = (
            "accuracy", "precision", "recall", "specificity", "f1",
            "pr_auc", "roc_auc", "fpr", "fnr", "error_rate",
        )

        self.assertEqual(set(before["models"].keys()), set(expected_sources.keys()))
        for model_id, (json_source, csv_source) in expected_sources.items():
            entry = before["models"][model_id]
            self.assertEqual(entry["source"], json_source)
            self.assertEqual(entry["predictions_source"], csv_source)
            self.assertEqual(entry["test_count"], 16670)
            self.assertEqual(set(entry["metrics"].keys()), set(expected_classification_metrics))
            self.assertTrue(all(math.isfinite(val) for val in entry["metrics"].values()))

            reg_metrics = entry["regression_metrics"]
            self.assertEqual(set(reg_metrics.keys()), set(expected_regression_metrics))
            for metric_name in expected_regression_metrics:
                metric_row = reg_metrics[metric_name]
                self.assertEqual(metric_row["sample_count"], 16670)
                if metric_name == "mape":
                    self.assertEqual(metric_row["status"], "undefined")
                    self.assertIsNone(metric_row["value"])
                else:
                    self.assertEqual(metric_row["status"], "calculated")
                    self.assertIsInstance(metric_row["value"], (int, float))
                    self.assertTrue(math.isfinite(metric_row["value"]))

    def test_before_preprocessing_falls_back_to_artifacts_subfolder_when_present(self):
        model_files = {
            "gcn": ("gcn.json", "gcn_test_predictions.csv"),
            "graphsage": ("graphsage.json", "graphsage_test_predictions.csv"),
            "gru": ("gru.json", "gru_test_predictions.csv"),
            "logistic": ("logistic_regression.json", "logistic_regression_test_predictions.csv"),
            "risk_scorer": ("calibrated_risk_scorer.json", "calibrated_risk_scorer_test_predictions.csv"),
        }
        rows = ["txId,timestep,label,probability,prediction"]
        for idx in range(16670):
            label = 1 if idx % 10 == 0 else 0
            prob = 0.8 if label == 1 else 0.2
            rows.append(f"{100000 + idx},{35 + (idx % 15)},{label},{prob},{label}")
        csv_payload = "\n".join(rows) + "\n"

        report_payload = {
            "schema_version": "elliptic-before-preprocessing-v1",
            "device": "cpu",
            "validation": {"selected_epoch": 1},
            "test_population": {"timesteps": [35, 49]},
            "test": {
                "count": 16670,
                "accuracy": 0.9,
                "precision": 0.8,
                "recall": 0.7,
                "specificity": 0.92,
                "f1": 0.75,
                "pr_auc": 0.78,
                "roc_auc": 0.88,
                "fpr": 0.08,
                "fnr": 0.3,
                "error_rate": 0.1,
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_eval_dir = Path(tmp_dir)
            temp_before_dir = temp_eval_dir / "before_preprocessing"
            temp_artifacts_dir = temp_before_dir / "artifacts"
            temp_artifacts_dir.mkdir(parents=True, exist_ok=True)
            (temp_before_dir / "experiment_summary.json").write_text(
                json.dumps({"schema_version": "elliptic-before-preprocessing-run-v1", "completed": True}),
                encoding="utf-8",
            )
            for json_name, csv_name in model_files.values():
                (temp_before_dir / json_name).write_text(json.dumps(report_payload), encoding="utf-8")
                (temp_artifacts_dir / csv_name).write_text(csv_payload, encoding="utf-8")

            with patch.object(dashboard_server, "EVALUATION_DIR", temp_eval_dir):
                self.handler._handle_api_evaluation()

        data, status = self.json_response
        self.assertEqual(status, 200)
        before = data["before_preprocessing"]
        self.assertEqual(before["status"], "available")
        self.assertIsNone(before["reason"])
        self.assertEqual(
            before["source"],
            "evaluation_metrics/before_preprocessing/{model}.json and artifacts/*_test_predictions.csv",
        )
        self.assertEqual(set(before["models"].keys()), set(model_files.keys()))
        for model_id, (_, csv_name) in model_files.items():
            entry = before["models"][model_id]
            self.assertTrue(entry["predictions_source"].endswith(f"/artifacts/{csv_name}"))
            self.assertEqual(
                set(entry["regression_metrics"].keys()),
                {"rmse", "mse", "mae", "mape", "r2", "nrmse", "medae", "bias"},
            )

    def test_graph_manifest_lists_only_existing_generated_pngs(self):
        self.handler._handle_api_graphs()
        data, status = self.json_response

        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "available")
        self.assertEqual(data["generated_count"], 17)
        self.assertEqual(len(data["graphs"]), 17)
        self.assertEqual(data["skipped_count"], 1)
        self.assertEqual(data["skipped_graphs"][0]["metric"], "mape")
        self.assertIn("undefined", data["skipped_graphs"][0]["reason"])
        self.assertTrue(all(row["url"].startswith("/api/metric-graphs/") for row in data["graphs"]))

    def test_graph_endpoint_serves_existing_png_and_rejects_unlisted_mape(self):
        self.handler._handle_metric_graph("classification/auc_roc_comparison.png")
        path, content_type = self.file_response
        self.assertEqual(content_type, "image/png")
        self.assertTrue(path.is_file())

        self.file_response = None
        self.handler._handle_metric_graph("regression/mape_comparison.png")
        self.assertIsNone(self.file_response)
        self.assertEqual(self.error_response[0], 404)

    def test_missing_gcn_prediction_stays_null_and_known_tx_is_not_called_unsupported(self):
        known_tx = 123
        row = {
            "txId": str(known_tx),
            "Time step": "35",
            "rank": "1",
            "calibrated_illicit_risk": "0.72",
            "in_degree_asof": "2",
            "out_degree_asof": "3",
            "directed_total_degree_asof": "5",
            "undirected_degree_asof": "4",
            "scored_neighbor_count_asof": "2",
            "mean_scored_neighbor_risk_asof": "0.61",
            "structural_suspicion_rank_score": "0.83",
        }
        store = type("Store", (), {})()
        store.loaded = True
        store.load_data = lambda: None
        store.suspicious_rows = [row]
        store.suspicious_by_id = {known_tx: row}
        store.model_predictions_by_id = {}
        store.in_edges = {}
        store.out_edges = {}

        with patch("dashboard.server.STORE", store), patch("dashboard.server.HAS_NATIVE_INFERENCE", False):
            self.handler._handle_api_suspicious({"page": ["1"], "limit": ["25"]})
            result = self.json_response[0]["records"][0]
            self.assertIsNone(result["probability"])
            self.assertIsNone(result["model"])

            score = self.handler._execute_inference(known_tx, "gcn")
            self.assertEqual(score["status"], "inference_unavailable")
            self.assertEqual(score["record"]["status"], "inference_unavailable")
            self.assertEqual(score["record"]["timestep"], 35)

    def test_suspicious_endpoint_serves_calibrated_gru_predictions_not_gcn(self):
        self.handler._handle_api_suspicious({"page": ["1"], "limit": ["10"]})
        data, status = self.json_response

        self.assertEqual(status, 200)
        self.assertEqual(len(data["records"]), 10)
        first = data["records"][0]
        self.assertEqual(first["txId"], 218061363)
        self.assertEqual(first["timestep"], 47)
        self.assertEqual(first["probability"], 0.6919)
        self.assertEqual(first["calibrated_risk"], 0.2385)
        self.assertEqual(first["model"], "CRGRU")
        self.assertEqual(first["model_full"], "CRGRU (Calibrated Risk GRU)")
        self.assertEqual(first["status"], "High Risk")
        self.assertEqual(first["total_degree"], 1)
        for rec in data["records"]:
            self.assertNotEqual(rec["model"], "GCN")
            self.assertEqual(rec["model"], "CRGRU")
            self.assertEqual(rec["model_full"], "CRGRU (Calibrated Risk GRU)")
            self.assertGreaterEqual(rec["calibrated_risk"], 0.218)
            self.assertEqual(rec["status"], "High Risk")

        self.handler._handle_api_models()
        models_data, models_status = self.json_response
        self.assertEqual(models_status, 200)
        crgru = next(item for item in models_data["models"] if item["id"] == "risk_scorer")
        self.assertEqual(crgru["name"], "CRGRU (Calibrated Risk GRU)")


if __name__ == "__main__":
    unittest.main()
