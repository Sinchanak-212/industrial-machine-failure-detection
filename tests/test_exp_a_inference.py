"""Focused integration tests for the Experiment A dashboard inference path.

Numerical parity tolerances: score absolute error <= 1e-5 (no relative
tolerance), threshold absolute error <= 1e-9, and exact binary predictions.
"""

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "app"))
sys.path.insert(0, str(ROOT_DIR / "src"))

import inference
from model import CNN_Autoencoder
from views import research_performance


SECTIONS = ("section_00", "section_01", "section_02")
DATASETS = ("source_test", "target_test")
SCORE_ATOL = 1e-5
THRESHOLD_ATOL = 1e-9
MODEL_DIR = ROOT_DIR / "models" / "exp_a_per_coeff_norm"
REPORT_DIR = ROOT_DIR / "reports" / "exp_a"
METRICS_PATH = REPORT_DIR / "metrics.csv"


def _metric_values(actual, scores, predicted):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(actual, scores),
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "fpr": fp / (fp + tn),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "n": len(actual),
    }


class ExperimentAInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = pd.read_csv(METRICS_PATH)
        cls.expected_predictions = {}
        cls.actual_predictions = {}

        for dataset in DATASETS:
            expected = pd.read_csv(REPORT_DIR / f"predictions_{dataset.split('_')[0]}.csv")
            cls.expected_predictions[dataset] = expected
            test_dir = ROOT_DIR / "data" / "raw" / "fan" / dataset
            actual_rows = []
            for row in expected.itertuples(index=False):
                result = inference.predict_audio(test_dir / row.filename, row.section)
                actual_rows.append({
                    "section": row.section,
                    "filename": row.filename,
                    "actual": int(row.actual),
                    "score": result["anomaly_score"],
                    "threshold": result["threshold"],
                    "predicted": int(result["is_anomaly"]),
                    "prediction": result["prediction"],
                    "is_anomaly": result["is_anomaly"],
                })
            cls.actual_predictions[dataset] = pd.DataFrame(actual_rows)

    def test_all_section_checkpoint_contracts_and_statistics(self):
        for section in SECTIONS:
            with self.subTest(section=section):
                checkpoint_path = MODEL_DIR / f"{section}_autoencoder.pth"
                checkpoint = torch.load(
                    checkpoint_path,
                    map_location="cpu",
                    weights_only=False,
                )
                self.assertEqual(checkpoint["section"], section)
                self.assertEqual(checkpoint["normalization"], "per_coefficient")
                self.assertIn("model_state_dict", checkpoint)

                for key in ("coeff_mean", "coeff_std"):
                    values = np.asarray(checkpoint[key])
                    self.assertEqual(values.shape, (40,))
                    self.assertTrue(np.isfinite(values).all())
                self.assertTrue(np.all(np.asarray(checkpoint["coeff_std"]) > 0))

                loaded = inference.load_model(section)
                self.assertIsInstance(loaded["model"], CNN_Autoencoder)
                self.assertFalse(loaded["model"].training)
                self.assertEqual(loaded["coeff_mean"].shape, (40,))
                self.assertEqual(loaded["coeff_std"].shape, (40,))
                self.assertNotIn("mean", loaded)
                self.assertNotIn("std", loaded)

    def test_mfcc_shape_and_normalization_match_evaluation_pipeline(self):
        sample = (
            ROOT_DIR
            / "data"
            / "raw"
            / "fan"
            / "target_test"
            / "section_00_target_test_normal_0000.wav"
        )
        audio, sample_rate = sf.read(sample)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sample_rate != inference.SAMPLE_RATE:
            import librosa

            audio = librosa.resample(
                audio.astype(np.float32),
                orig_sr=sample_rate,
                target_sr=inference.SAMPLE_RATE,
            )
        expected_features = inference.librosa.feature.mfcc(
            y=audio.astype(np.float32),
            sr=inference.SAMPLE_RATE,
            n_mfcc=40,
            n_fft=1024,
            hop_length=256,
        )
        features = inference.extract_mfcc(sample)
        np.testing.assert_array_equal(features, expected_features)
        self.assertEqual(features.ndim, 2)
        self.assertEqual(features.shape[0], 40)

        loaded = inference.load_model("section_00")
        expected_normalized = (
            features.astype(np.float32) - loaded["coeff_mean"][:, np.newaxis].astype(np.float32)
        ) / (
            loaded["coeff_std"][:, np.newaxis].astype(np.float32) + 1e-8
        )
        normalized = (
            features.astype(np.float32)
            - loaded["coeff_mean"][:, np.newaxis].astype(np.float32)
        ) / (
            loaded["coeff_std"][:, np.newaxis].astype(np.float32) + 1e-8
        )
        np.testing.assert_array_equal(normalized, expected_normalized)

        tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(
            device=inference.DEVICE,
            dtype=torch.float32,
        )
        self.assertEqual(tuple(tensor.shape[:3]), (1, 1, 40))
        with torch.no_grad():
            reconstructed = loaded["model"](tensor)
        self.assertEqual(tuple(reconstructed.shape), tuple(tensor.shape))

        result = inference.predict_audio(sample, "section_00")
        expected_row = self.expected_predictions["target_test"].set_index("filename").loc[sample.name]
        self.assertAlmostEqual(
            result["anomaly_score"],
            float(expected_row["score"]),
            delta=SCORE_ATOL,
        )

    def test_thresholds_match_experiment_a_metrics(self):
        for section in SECTIONS:
            with self.subTest(section=section):
                self.assertTrue(np.isfinite(inference.THRESHOLDS[section]))
                for dataset in DATASETS:
                    metric_row = self.metrics[
                        (self.metrics["dataset"] == dataset)
                        & (self.metrics["section"] == section)
                    ].iloc[0]
                    self.assertAlmostEqual(
                        inference.THRESHOLDS[section],
                        float(metric_row["threshold"]),
                        delta=THRESHOLD_ATOL,
                    )

    def test_predictions_and_metrics_match_all_evaluation_outputs(self):
        for dataset in DATASETS:
            expected = self.expected_predictions[dataset].set_index("filename")
            actual = self.actual_predictions[dataset].set_index("filename")
            self.assertEqual(set(expected.index), set(actual.index))

            joined = expected.join(actual, lsuffix="_expected", rsuffix="_actual")
            score_differences = np.abs(
                joined["score_expected"].to_numpy()
                - joined["score_actual"].to_numpy()
            )
            self.assertTrue(
                np.all(score_differences <= SCORE_ATOL),
                f"{dataset} maximum absolute score difference: {score_differences.max()}",
            )
            threshold_differences = np.abs(
                joined["threshold_expected"].to_numpy()
                - joined["threshold_actual"].to_numpy()
            )
            self.assertTrue(
                np.all(threshold_differences <= THRESHOLD_ATOL),
                f"{dataset} maximum threshold difference: {threshold_differences.max()}",
            )
            np.testing.assert_array_equal(
                joined["predicted_expected"].to_numpy(),
                joined["predicted_actual"].to_numpy(),
            )
            self.assertTrue(
                (
                    actual["prediction"]
                    == np.where(actual["predicted"] == 1, "Anomalous", "Normal")
                ).all()
            )

            section_metrics = []
            for section in SECTIONS:
                section_rows = actual[actual["section"] == section]
                result = _metric_values(
                    section_rows["actual"].to_numpy(),
                    section_rows["score"].to_numpy(),
                    section_rows["predicted"].to_numpy(),
                )
                section_metrics.append(result)
                report_row = self.metrics[
                    (self.metrics["dataset"] == dataset)
                    & (self.metrics["section"] == section)
                ].iloc[0]
                for metric in ("roc_auc", "accuracy", "precision", "recall", "f1", "fpr"):
                    self.assertAlmostEqual(
                        result[metric],
                        float(report_row[metric]),
                        places=8,
                        msg=f"{dataset}/{section}/{metric}",
                    )
                for count in ("tp", "tn", "fp", "fn", "n"):
                    self.assertEqual(result[count], int(report_row[count]))

            macro_row = self.metrics[
                (self.metrics["dataset"] == dataset)
                & (self.metrics["section"] == "macro")
            ].iloc[0]
            for metric in ("roc_auc", "accuracy", "precision", "recall", "f1", "fpr"):
                self.assertAlmostEqual(
                    float(np.mean([row[metric] for row in section_metrics])),
                    float(macro_row[metric]),
                    places=8,
                    msg=f"{dataset}/macro/{metric}",
                )
            for count in ("tp", "tn", "fp", "fn", "n"):
                self.assertEqual(
                    sum(row[count] for row in section_metrics),
                    int(macro_row[count]),
                )

    def test_normal_and_anomalous_wav_uploads_use_prediction_entry_point(self):
        examples = (
            (
                "section_00",
                ROOT_DIR / "data" / "raw" / "fan" / "target_test"
                / "section_00_target_test_normal_0000.wav",
                0,
            ),
            (
                "section_00",
                ROOT_DIR / "data" / "raw" / "fan" / "target_test"
                / "section_00_target_test_anomaly_0044.wav",
                1,
            ),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            for section, source, expected_actual in examples:
                with self.subTest(source=source.name):
                    uploaded_copy = Path(temp_dir) / f"upload_{source.name}"
                    shutil.copyfile(source, uploaded_copy)
                    result = inference.predict_audio(uploaded_copy, section)
                    self.assertEqual(
                        set(result),
                        {
                            "filename",
                            "section",
                            "anomaly_score",
                            "threshold",
                            "prediction",
                            "is_anomaly",
                            "device",
                        },
                    )
                    expected_row = (
                        self.expected_predictions["target_test"]
                        .set_index("filename")
                        .loc[source.name]
                    )
                    self.assertEqual(int(expected_row["actual"]), expected_actual)
                    self.assertEqual(result["section"], section)
                    self.assertAlmostEqual(
                        result["threshold"],
                        inference.THRESHOLDS[section],
                        delta=THRESHOLD_ATOL,
                    )
                    self.assertAlmostEqual(
                        result["anomaly_score"],
                        float(expected_row["score"]),
                        delta=SCORE_ATOL,
                    )
                    self.assertEqual(
                        result["is_anomaly"],
                        result["anomaly_score"] > result["threshold"],
                    )
                    self.assertEqual(
                        int(result["is_anomaly"]),
                        int(expected_row["predicted"]),
                    )
                    self.assertEqual(
                        result["prediction"],
                        "Anomalous" if result["is_anomaly"] else "Normal",
                    )

    def test_known_section_02_target_anomaly_remains_a_miss(self):
        filename = "section_02_target_test_anomaly_0017.wav"
        result = self.actual_predictions["target_test"].set_index("filename").loc[filename]
        self.assertEqual(int(result["actual"]), 1)
        self.assertLess(float(result["score"]), inference.THRESHOLDS["section_02"])
        self.assertEqual(int(result["predicted"]), 0)
        self.assertEqual(result["prediction"], "Normal")

    def test_dashboard_metrics_thresholds_plots_and_upload_flow_are_current(self):
        metrics = research_performance.load_exp_a_metrics()
        target_macro = research_performance._metric_row(metrics, "target_test", "macro")
        self.assertAlmostEqual(float(target_macro["roc_auc"]), 0.6336666666666667)
        self.assertAlmostEqual(float(target_macro["recall"]), 0.19333333333333336)
        self.assertAlmostEqual(float(target_macro["fpr"]), 0.043333333333333335)
        self.assertEqual(
            research_performance.THRESHOLDS,
            inference.THRESHOLDS,
        )

        for plot in ("roc_curves.png", "confusion_matrices.png", "score_distributions.png"):
            self.assertTrue((research_performance.EXP_A_REPORT_DIR / plot).is_file())

        performance_source = (
            ROOT_DIR / "app" / "views" / "research_performance.py"
        ).read_text(encoding="utf-8")
        audio_source = (ROOT_DIR / "app" / "views" / "audio_analysis.py").read_text(
            encoding="utf-8"
        )
        overview_source = (ROOT_DIR / "app" / "views" / "overview.py").read_text(
            encoding="utf-8"
        )
        visualizations_source = (
            ROOT_DIR / "app" / "components" / "visualizations.py"
        ).read_text(encoding="utf-8")
        self.assertIn('EXP_A_REPORT_DIR / "roc_curves.png"', performance_source)
        self.assertIn('EXP_A_REPORT_DIR / "confusion_matrices.png"', performance_source)
        self.assertIn('EXP_A_REPORT_DIR / "score_distributions.png"', performance_source)
        self.assertNotIn("strongest_model_roc_curves.png", performance_source)
        self.assertNotIn("threshold_sensitivity.png", performance_source)
        self.assertIn('type=["wav"]', audio_source)
        self.assertIn("predict_audio(path_to_infer, selected_section)", audio_source)
        self.assertIn("NamedTemporaryFile", audio_source)
        self.assertIn("Known Experiment A miss", audio_source)
        self.assertNotIn("0.057597", audio_source)
        self.assertNotIn("0.061663", audio_source)
        self.assertNotIn("0.057954", audio_source)
        self.assertNotIn("guaranteeing an empirical false alarm", overview_source)
        self.assertNotIn("0.0035", visualizations_source)
        self.assertNotIn("0.002", visualizations_source)


if __name__ == "__main__":
    unittest.main()
