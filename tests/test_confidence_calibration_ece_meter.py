import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from confidence_calibration_ece_meter import (
    CalibrationError,
    compute_calibration_report,
    fit_temperature_scale,
)
from confidence_calibration_ece_meter.cli import main


class TestConfidenceCalibrationEceMeter(unittest.TestCase):
    def test_perfect_calibration_zero_ece(self):
        # 50% confidence with 50% accuracy in one bin -> ECE = 0, MCE = 0
        samples = [(0.5, 1), (0.5, 0), (0.5, 1), (0.5, 0)]
        rep = compute_calibration_report(samples, num_bins=5)
        self.assertAlmostEqual(rep.ece, 0.0, places=6)
        self.assertAlmostEqual(rep.mce, 0.0, places=6)
        self.assertAlmostEqual(rep.brier_score, 0.25, places=6)

    def test_overconfident_model_metrics(self):
        samples = [
            {"confidence": 0.95, "correct": 0},
            {"confidence": 0.95, "correct": 0},
            {"confidence": 0.95, "correct": 1},
            {"confidence": 0.95, "correct": 1},
        ]
        rep = compute_calibration_report(samples, num_bins=10)
        self.assertAlmostEqual(rep.ece, 0.45, places=5)
        self.assertAlmostEqual(rep.mce, 0.45, places=5)
        self.assertEqual(rep.overconfidence_rate, 1.0)

    def test_quantile_binning_handles_skewed_confidences(self):
        samples = [(0.81, 1), (0.83, 0), (0.85, 1), (0.87, 1), (0.91, 0), (0.94, 1)]
        rep = compute_calibration_report(samples, num_bins=3, binning="quantile")
        self.assertEqual(len(rep.bins), 3)
        self.assertTrue(all(b.count == 2 for b in rep.bins))

    def test_temperature_scaling_reduces_overconfident_nll(self):
        samples = [
            (0.99, 1), (0.99, 0), (0.98, 0), (0.95, 1),
            (0.90, 1), (0.85, 0), (0.20, 0), (0.15, 0),
        ]
        fit = fit_temperature_scale(samples, num_bins=4)
        self.assertGreater(fit.optimal_temperature, 1.0)
        self.assertLessEqual(fit.calibrated_nll, fit.uncalibrated_nll)

    def test_invalid_inputs_raise_error(self):
        with self.assertRaises(CalibrationError):
            compute_calibration_report([])
        with self.assertRaises(CalibrationError):
            compute_calibration_report([(1.2, 1)])
        with self.assertRaises(CalibrationError):
            compute_calibration_report([(0.5, 2)])
        with self.assertRaises(CalibrationError):
            compute_calibration_report([(0.5, 1)], binning="bad")

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertIn("ece", out["report"])
        self.assertIn("optimal_temperature", out["temperature_fit"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cal.json"
            p.write_text(json.dumps({"num_bins": 2, "samples": [{"confidence": 0.8, "correct": 1}, {"confidence": 0.2, "correct": 0}]}), encoding="utf-8")
            out2 = io.StringIO()
            with redirect_stdout(out2):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertAlmostEqual(json.loads(out2.getvalue())["report"]["ece"], 0.2, places=5)


if __name__ == "__main__":
    unittest.main()
