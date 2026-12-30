"""CLI entrypoint for confidence-calibration-ece-meter."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import CalibrationError, compute_calibration_report, fit_temperature_scale


def _demo_payload() -> Dict[str, Any]:
    return {
        "num_bins": 5,
        "binning": "uniform",
        "samples": [
            {"confidence": 0.95, "correct": 1},
            {"confidence": 0.92, "correct": 0},
            {"confidence": 0.88, "correct": 0},
            {"confidence": 0.84, "correct": 1},
            {"confidence": 0.72, "correct": 1},
            {"confidence": 0.65, "correct": 1},
            {"confidence": 0.42, "correct": 0},
            {"confidence": 0.25, "correct": 0},
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="confidence-calibration-ece-meter",
        description="Compute ECE, MCE, Brier score, reliability diagram bins, and temperature scaling.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in calibration ECE demo")
    parser.add_argument("--input", type=str, help="Path to JSON payload with 'samples'")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        demo = _demo_payload()
        rep = compute_calibration_report(demo["samples"], num_bins=demo["num_bins"], binning=demo["binning"]).to_dict()
        temp = fit_temperature_scale(demo["samples"], num_bins=demo["num_bins"]).to_dict()
        if args.json:
            print(json.dumps({"demo": True, "report": rep, "temperature_fit": temp}, indent=2))
        else:
            print(f"demo ece={rep['ece']} mce={rep['mce']} brier={rep['brier_score']} opt_T={temp['optimal_temperature']}")
        return 0

    if not args.input:
        parser.error("Provide --input <path> or --demo")

    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        samples = payload.get("samples", [])
        num_bins = int(payload.get("num_bins", 10))
        binning = payload.get("binning", "uniform")
        rep = compute_calibration_report(samples, num_bins=num_bins, binning=binning).to_dict()
        temp = fit_temperature_scale(samples, num_bins=num_bins).to_dict()
        out = {"report": rep, "temperature_fit": temp}
    except (OSError, json.JSONDecodeError, CalibrationError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"ece={rep['ece']} mce={rep['mce']} brier={rep['brier_score']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
