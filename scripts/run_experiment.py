#!/usr/bin/env python3
"""CLI entry point for SX-CH-001 experiment.

Usage:
    python scripts/run_experiment.py [--config config/default.json] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.runner import load_config, run_experiment, save_report


def main() -> None:
    """Parse arguments and run the experiment."""
    parser = argparse.ArgumentParser(
        description="SX-CH-001: Multi-Hop Causal Chain Uncertainty Quantification"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to JSON config file (default: built-in defaults)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed (overrides config)",
    )
    parser.add_argument(
        "--output", type=str, default="report",
        help="Output directory for reports",
    )
    args = parser.parse_args()

    # Load and merge config
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed

    # Run experiment
    report = run_experiment(config)

    # Save results
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.output)
    save_report(report, output_dir)

    # Print summary
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
    print(f"\nBest method by Brier score:")
    best = min(
        report["calibration_results"].items(),
        key=lambda x: x[1]["brier_score"],
    )
    print(f"  {best[0]}: Brier = {best[1]['brier_score']:.4f}")


if __name__ == "__main__":
    main()
