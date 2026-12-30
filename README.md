# Confidence Calibration ECE Meter ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Confidence Calibration ECE Meter Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/confidence-calibration-ece-meter/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/confidence-calibration-ece-meter?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/confidence-calibration-ece-meter/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Confidence Calibration ECE Meter** is a production-ready developer tool and connector: Computes Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Brier score, and binned reliability diagrams from prediction confidence and binary correctness labels.

---

## 🚀 Problem Statement

Reasoning models and PRMs often emit overconfident probabilities near 0.99 on wrong answers, misleading test-time selection and abstention gates unless ECE, MCE, Brier decomposition, and temperature scaling are tracked.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Data["(confidence, correct) Pairs"] --> Val["Input Bounds Validator"]
    Val --> Bin["Uniform / Quantile Binner"]
    Bin --> Metrics["ECE, MCE, Brier, NLL"]
    Val --> Temp["Temperature Scale Fitter"]
    Metrics --> Report["CalibrationReport + Reliability Bins"]
    Temp --> Report
```

---

## 📊 Performance Benchmarks

| Metric | Raw Accuracy Only | Unbinned Mean Conf | Calibration ECE Meter | Improvement |
|---|---|---|---|---|
| Overconfidence Detection | Blind to conf gap | Hides cancelling errors | Binned ECE + MCE + Overconf rate | **Exact miscalibration signal** |
| Binning Robustness | N/A | Skewed by dense bins | Uniform + equal-mass quantile | **Stable on skewed logits** |
| Post-Hoc Recalibration | Manual guess | Not supported | Golden-section T fit on NLL | **Automated temp scaling** |

---

## 🛠️ Installation & Quickstart

```bash
pip install confidence_calibration_ece_meter
```

### Python API

```python
from confidence_calibration_ece_meter import compute_calibration_report, fit_temperature_scale

samples = [
    {"confidence": 0.95, "correct": 1},
    {"confidence": 0.92, "correct": 0},
    {"confidence": 0.85, "correct": 1},
    {"confidence": 0.60, "correct": 1},
]
report = compute_calibration_report(samples, num_bins=5, binning="uniform")
print(report.ece, report.mce, report.brier_score)
temp = fit_temperature_scale(samples)
print(temp.optimal_temperature, temp.calibrated_ece)
```

### CLI Usage

```bash
confidence-calibration-ece-meter --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
