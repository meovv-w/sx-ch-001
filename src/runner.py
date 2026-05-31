"""Main experiment runner.

Orchestrates chain generation, aggregation, stopping, calibration,
and report generation.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

import numpy as np

from src.aggregation import AGGREGATION_METHODS, aggregate
from src.calibration import evaluate_method
from src.chain_generator import generate_synthetic_chains, get_chain_summary
from src.stopping import evaluate_stopping_criteria
from src.types import AggregationMethod, CalibrationResult, CausalChain


def load_config(config_path: str | None = None) -> dict[str, Any]:
    """Load experiment configuration from JSON file or return defaults."""
    default: dict[str, Any] = {
        "seed": 42,
        "n_per_template": 6,
        "extra_random_chains": 15,
        "noise_std": 0.08,
        "correlation_strength": 0.15,
        "aggregation_methods": [m.value for m in AggregationMethod],
        "stopping": {
            "max_hops": 6,
            "confidence_floor": 0.05,
            "ci_threshold": 0.15,
            "gain_threshold": 0.01,
        },
        "calibration_bins": 10,
        "method_params": {
            "log_odds": {"prior": 0.5},
            "bayesian": {"prior": 0.5},
            "noisy_or": {"leak_probability": 0.01},
            "dampened": {"dampening_factor": 0.3},
        },
    }

    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            user_cfg = json.load(f)
        # Shallow merge
        for k, v in user_cfg.items():
            if isinstance(v, dict) and isinstance(default.get(k), dict):
                default[k].update(v)  # type: ignore[union-attr]
            else:
                default[k] = v

    return default


def run_experiment(config: dict[str, Any]) -> dict[str, Any]:
    """Run the full experiment pipeline.
    
    Steps:
        1. Generate synthetic chains.
        2. Run all aggregation methods.
        3. Evaluate stopping criteria.
        4. Compute calibration metrics.
        5. Compare against naive baseline.
    
    Args:
        config: Experiment configuration.
    
    Returns:
        Dictionary with all results.
    """
    print("=" * 70)
    print("SX-CH-001: Multi-Hop Causal Chain Uncertainty Quantification")
    print("=" * 70)

    # Step 1: Generate chains
    print("\n[1/5] Generating synthetic chains...")
    chains = generate_synthetic_chains(
        n_per_template=config["n_per_template"],
        noise_std=config["noise_std"],
        dampening=config.get("dampening", 0.30),
        seed=config["seed"],
        extra_random_chains=config["extra_random_chains"],
    )
    summary = get_chain_summary(chains)
    print(f"  Generated {summary['total_chains']} chains")
    print(f"  Hop distribution: {summary['hop_count_distribution']}")
    print(f"  Mean hops: {summary['mean_hops']:.1f}")
    print(f"  Outcome rate: {summary['outcome_rate']:.2%}")

    # Step 2: Run aggregation methods
    print("\n[2/5] Running aggregation methods...")
    all_results: dict[str, list] = {}
    method_params = config.get("method_params", {})

    for method_name in config["aggregation_methods"]:
        method = AggregationMethod(method_name)
        params = method_params.get(method_name, {})
        results = [aggregate(c, method, **params) for c in chains]
        all_results[method_name] = results
        mean_conf = np.mean([r.final_confidence for r in results])
        print(f"  {method_name:20s}: mean confidence = {mean_conf:.4f}")

    # Step 3: Evaluate stopping criteria
    print("\n[3/5] Evaluating stopping criteria...")
    stop_cfg = config["stopping"]
    stopping_results: list[dict[str, Any]] = []

    for chain in chains[:10]:  # Show examples for first 10 chains
        for i in range(len(chain.hops)):
            # Use naive confidence as the running value for demo
            from src.aggregation import _clamp
            conf = 1.0
            for j in range(i + 1):
                conf *= _clamp(chain.hops[j].confidence)
            decision = evaluate_stopping_criteria(chain, i, conf, stop_cfg)
            if decision.should_stop:
                stopping_results.append({
                    "chain_id": chain.chain_id,
                    "stopped_at_hop": i,
                    "reason": decision.reason.value,
                    "confidence": round(conf, 4),
                })
                break

    print(f"  {len(stopping_results)} chains stopped early (out of first 10 examples)")
    for sr in stopping_results[:5]:
        print(f"    {sr['chain_id']}: stopped at hop {sr['stopped_at_hop']} "
              f"({sr['reason']}, conf={sr['confidence']})")

    # Step 4: Calibration evaluation
    print("\n[4/5] Computing calibration metrics...")
    calibration_results: dict[str, dict[str, Any]] = {}

    for method_name in config["aggregation_methods"]:
        method = AggregationMethod(method_name)
        params = method_params.get(method_name, {})
        cal = evaluate_method(chains, method, params, config["calibration_bins"])
        calibration_results[method_name] = {
            "brier_score": round(cal.brier_score, 4),
            "ece": round(cal.metadata.get("expected_calibration_error", 0), 4),
            "mean_confidence": round(cal.metadata.get("mean_confidence", 0), 4),
            "outcome_rate": round(cal.metadata.get("outcome_rate", 0), 4),
            "win_rates_by_hop": {str(k): round(v, 4) for k, v in cal.win_rates.items()},
            "calibration_bins": cal.bins,
        }
        print(f"  {method_name:20s}: Brier={cal.brier_score:.4f}  "
              f"ECE={cal.metadata.get('expected_calibration_error', 0):.4f}")

    # Step 5: Baseline comparison
    print("\n[5/5] Comparing against naive multiplication baseline...")
    naive_bs = calibration_results["naive_multiply"]["brier_score"]
    print(f"\n  {'Method':<20} {'Brier Score':>12} {'vs Naive':>10} {'ECE':>8}")
    print(f"  {'-'*52}")
    for method_name, cal in calibration_results.items():
        delta = cal["brier_score"] - naive_bs
        marker = "BASELINE" if method_name == "naive_multiply" else (
            f"{'+' if delta > 0 else ''}{delta:.4f}"
        )
        print(f"  {method_name:<20} {cal['brier_score']:>12.4f} {marker:>10} {cal['ece']:>8.4f}")

    # Assemble final report
    report = {
        "experiment": "SX-CH-001",
        "timestamp": datetime.now().isoformat(),
        "config": config,
        "chain_summary": summary,
        "calibration_results": calibration_results,
        "stopping_examples": stopping_results,
    }

    return report


def save_report(report: dict[str, Any], output_dir: str = "report") -> str:
    """Save the experiment report to a JSON file.
    
    Args:
        report: The experiment report dictionary.
        output_dir: Directory to save the report.
    
    Returns:
        Path to the saved report file.
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"report_{timestamp}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nReport saved to: {path}")
    return path
