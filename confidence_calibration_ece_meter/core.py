"""Core calibration metrics (ECE, MCE, Brier, NLL), binning, and temperature scaling."""
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


VALID_BINNINGS = {"uniform", "quantile"}


class CalibrationError(ValueError):
    """Raised when calibration inputs or parameters are invalid."""


@dataclass(frozen=True)
class CalibrationBin:
    """Single bin of a reliability diagram."""

    bin_index: int
    lower_bound: float
    upper_bound: float
    count: int
    mean_confidence: float
    empirical_accuracy: float
    calibration_gap: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bin_index": self.bin_index,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "count": self.count,
            "mean_confidence": self.mean_confidence,
            "empirical_accuracy": self.empirical_accuracy,
            "calibration_gap": self.calibration_gap,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Comprehensive calibration metrics and reliability diagram bins."""

    count: int
    accuracy: float
    mean_confidence: float
    ece: float
    mce: float
    brier_score: float
    brier_reliability: float
    brier_resolution: float
    brier_uncertainty: float
    nll: float
    overconfidence_rate: float
    binning: str
    bins: Tuple[CalibrationBin, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "count": self.count,
            "accuracy": self.accuracy,
            "mean_confidence": self.mean_confidence,
            "ece": self.ece,
            "mce": self.mce,
            "brier_score": self.brier_score,
            "brier_reliability": self.brier_reliability,
            "brier_resolution": self.brier_resolution,
            "brier_uncertainty": self.brier_uncertainty,
            "nll": self.nll,
            "overconfidence_rate": self.overconfidence_rate,
            "binning": self.binning,
            "bins": [b.to_dict() for b in self.bins],
        }


@dataclass(frozen=True)
class TemperatureFitResult:
    """Result of fitting a scalar temperature T > 0 to binary confidence probabilities."""

    optimal_temperature: float
    uncalibrated_nll: float
    calibrated_nll: float
    uncalibrated_ece: float
    calibrated_ece: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "optimal_temperature": self.optimal_temperature,
            "uncalibrated_nll": self.uncalibrated_nll,
            "calibrated_nll": self.calibrated_nll,
            "uncalibrated_ece": self.uncalibrated_ece,
            "calibrated_ece": self.calibrated_ece,
        }


def _parse_samples(samples: Sequence[Any]) -> List[Tuple[float, int]]:
    if not isinstance(samples, (list, tuple)) or not samples:
        raise CalibrationError("samples must be a non-empty sequence.")
    parsed: List[Tuple[float, int]] = []
    for idx, item in enumerate(samples):
        if isinstance(item, dict):
            conf_raw = item.get("confidence")
            corr_raw = item.get("correct")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            conf_raw, corr_raw = item[0], item[1]
        else:
            raise CalibrationError(f"Sample {idx} must be a dict or (confidence, correct) pair.")
        if isinstance(conf_raw, bool) or not isinstance(conf_raw, (int, float)):
            raise CalibrationError(f"Sample {idx} confidence must be numeric.")
        conf = float(conf_raw)
        if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
            raise CalibrationError(f"Sample {idx} confidence={conf} must be in [0.0, 1.0].")
        if isinstance(corr_raw, bool):
            corr = 1 if corr_raw else 0
        elif isinstance(corr_raw, int) and corr_raw in (0, 1):
            corr = corr_raw
        else:
            raise CalibrationError(f"Sample {idx} correct must be boolean or 0/1.")
        parsed.append((conf, corr))
    return parsed


def _bin_samples_uniform(parsed: List[Tuple[float, int]], num_bins: int) -> List[Tuple[float, float, List[Tuple[float, int]]]]:
    buckets: List[List[Tuple[float, int]]] = [[] for _ in range(num_bins)]
    for conf, corr in parsed:
        idx = min(num_bins - 1, int(conf * num_bins))
        buckets[idx].append((conf, corr))
    out = []
    for i in range(num_bins):
        lo = i / float(num_bins)
        hi = (i + 1) / float(num_bins)
        out.append((lo, hi, buckets[i]))
    return out


def _bin_samples_quantile(parsed: List[Tuple[float, int]], num_bins: int) -> List[Tuple[float, float, List[Tuple[float, int]]]]:
    sorted_pts = sorted(parsed, key=lambda x: x[0])
    n = len(sorted_pts)
    effective_bins = min(num_bins, n)
    out = []
    for i in range(effective_bins):
        start = (i * n) // effective_bins
        end = ((i + 1) * n) // effective_bins
        chunk = sorted_pts[start:end]
        lo = chunk[0][0]
        hi = chunk[-1][0]
        out.append((lo, hi, chunk))
    return out


def _compute_nll(parsed: List[Tuple[float, int]], eps: float = 1e-12) -> float:
    total = 0.0
    for conf, corr in parsed:
        p = max(eps, min(1.0 - eps, conf))
        total -= math.log(p) if corr == 1 else math.log(1.0 - p)
    return total / float(len(parsed))


def compute_calibration_report(
    samples: Sequence[Any],
    num_bins: int = 10,
    binning: str = "uniform",
) -> CalibrationReport:
    """Compute ECE, MCE, Brier score + Murphy decomposition, NLL, and reliability bins."""
    if num_bins < 1:
        raise CalibrationError("num_bins must be >= 1.")
    if binning not in VALID_BINNINGS:
        raise CalibrationError(f"Unsupported binning {binning!r}; expected {sorted(VALID_BINNINGS)}.")

    parsed = _parse_samples(samples)
    n = len(parsed)
    overall_acc = sum(y for _, y in parsed) / float(n)
    overall_conf = sum(p for p, _ in parsed) / float(n)
    brier = sum((p - y) ** 2 for p, y in parsed) / float(n)
    nll = _compute_nll(parsed)

    raw_bins = _bin_samples_uniform(parsed, num_bins) if binning == "uniform" else _bin_samples_quantile(parsed, num_bins)
    cal_bins: List[CalibrationBin] = []
    ece = 0.0
    mce = 0.0
    brier_rel = 0.0
    brier_res = 0.0
    overconf_count = 0

    for idx, (lo, hi, items) in enumerate(raw_bins):
        cnt = len(items)
        if cnt == 0:
            cal_bins.append(
                CalibrationBin(
                    bin_index=idx,
                    lower_bound=round(lo, 6),
                    upper_bound=round(hi, 6),
                    count=0,
                    mean_confidence=0.0,
                    empirical_accuracy=0.0,
                    calibration_gap=0.0,
                )
            )
            continue
        mean_c = sum(p for p, _ in items) / float(cnt)
        emp_a = sum(y for _, y in items) / float(cnt)
        gap = abs(emp_a - mean_c)
        ece += (cnt / float(n)) * gap
        mce = max(mce, gap)
        brier_rel += (cnt / float(n)) * ((mean_c - emp_a) ** 2)
        brier_res += (cnt / float(n)) * ((emp_a - overall_acc) ** 2)
        if mean_c > emp_a:
            overconf_count += cnt
        cal_bins.append(
            CalibrationBin(
                bin_index=idx,
                lower_bound=round(lo, 6),
                upper_bound=round(hi, 6),
                count=cnt,
                mean_confidence=round(mean_c, 6),
                empirical_accuracy=round(emp_a, 6),
                calibration_gap=round(gap, 6),
            )
        )

    brier_unc = overall_acc * (1.0 - overall_acc)
    return CalibrationReport(
        count=n,
        accuracy=round(overall_acc, 6),
        mean_confidence=round(overall_conf, 6),
        ece=round(ece, 6),
        mce=round(mce, 6),
        brier_score=round(brier, 6),
        brier_reliability=round(brier_rel, 6),
        brier_resolution=round(brier_res, 6),
        brier_uncertainty=round(brier_unc, 6),
        nll=round(nll, 6),
        overconfidence_rate=round(overconf_count / float(n), 6),
        binning=binning,
        bins=tuple(cal_bins),
    )


def _scale_probs(parsed: List[Tuple[float, int]], temp: float, eps: float = 1e-12) -> List[Tuple[float, int]]:
    scaled: List[Tuple[float, int]] = []
    for p, y in parsed:
        pc = max(eps, min(1.0 - eps, p))
        logit = math.log(pc / (1.0 - pc))
        z = logit / temp
        if z >= 0:
            sp = 1.0 / (1.0 + math.exp(-z))
        else:
            ez = math.exp(z)
            sp = ez / (1.0 + ez)
        scaled.append((sp, y))
    return scaled


def fit_temperature_scale(
    samples: Sequence[Any],
    num_bins: int = 10,
    min_temp: float = 0.2,
    max_temp: float = 5.0,
) -> TemperatureFitResult:
    """Fit scalar temperature T > 0 via golden-section search minimizing NLL."""
    if min_temp <= 0 or min_temp >= max_temp:
        raise CalibrationError("Invalid temperature bounds.")
    parsed = _parse_samples(samples)
    uncal_rep = compute_calibration_report(parsed, num_bins=num_bins)

    def nll_at(t: float) -> float:
        return _compute_nll(_scale_probs(parsed, t))

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = min_temp, max_temp
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = nll_at(c), nll_at(d)
    for _ in range(40):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = nll_at(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = nll_at(d)

    opt_t = (a + b) / 2.0
    cal_samples = _scale_probs(parsed, opt_t)
    cal_rep = compute_calibration_report(cal_samples, num_bins=num_bins)

    return TemperatureFitResult(
        optimal_temperature=round(opt_t, 6),
        uncalibrated_nll=uncal_rep.nll,
        calibrated_nll=cal_rep.nll,
        uncalibrated_ece=uncal_rep.ece,
        calibrated_ece=cal_rep.ece,
    )
