"""Expected Calibration Error (ECE), MCE, Brier score, reliability diagrams, and temperature scaling."""
from .core import (
    CalibrationBin,
    CalibrationError,
    CalibrationReport,
    TemperatureFitResult,
    compute_calibration_report,
    fit_temperature_scale,
)

__version__ = "0.1.0"
__all__ = [
    "CalibrationBin",
    "CalibrationError",
    "CalibrationReport",
    "TemperatureFitResult",
    "compute_calibration_report",
    "fit_temperature_scale",
]
