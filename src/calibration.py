"""Calibration evaluation and validation.

Provides tools for assessing how well predicted confidences match
actual outcomes, including Brier score, calibration tables, and
reliability diagram data.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.types import (
    AggregationMethod,
    AggregationResult,
    CalibrationResult,
    CausalChain,
)
from src.aggregation import AGGREGATION_METHODS, aggregate


def brier_score(predictions: list[float], outcomes: list[bool]) -> float:
    """Compute the Brier score: mean squared error of probabilistic predictions.
    
    BS = (1/N) Σ (p_i - o_i)²
    
    where p_i is the predicted probability and o_i is the binary outcome (0 or 1).
    Lower is better. Perfect score is 0, worst is 1.
    
    Args:
        predictions: List of predicted probabilities.
        outcomes: List of boolean outcomes.
    
    Returns:
        Brier score (float).
    """
    assert len(predictions) == len(outcomes), "Length mismatch"
    preds = np.array(predictions)
    obs = np.array(outcomes, dtype=float)
    return float(np.mean((preds - obs) ** 2))


def calibration_table(
    predictions: list[float],
    outcomes: list[bool],
    n_bins: int = 10,
) -> list[dict[str, float]]:
    """Compute binned calibration data.
    
    Groups predictions into bins and compares mean predicted probability
    with observed frequency. Returns data suitable for plotting a
    reliability diagram.
    
    Args:
        predictions: List of predicted probabilities.
        outcomes: List of boolean outcomes.
        n_bins: Number of bins.
    
    Returns:
        List of dicts with bin info: lower, upper, mean_predicted,
        observed_frequency, count.
    """
    preds = np.array(predictions)
    obs = np.array(outcomes, dtype=float)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bins: list[dict[str, float]] = []

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (preds >= lo) & (preds < hi + 1e-10)
        count = int(mask.sum())
        if count > 0:
            bins.append({
                "lower": float(lo),
                "upper": float(hi),
                "mean_predicted": float(preds[mask].mean()),
                "observed_frequency": float(obs[mask].mean()),
                "count": float(count),
            })
        else:
            bins.append({
                "lower": float(lo),
                "upper": float(hi),
                "mean_predicted": float((lo + hi) / 2),
                "observed_frequency": 0.0,
                "count": 0.0,
            })

    return bins


def win_rate_by_hop_count(
    chains: list[CausalChain],
    results: list[AggregationResult],
    confidence_threshold: float = 0.5,
) -> dict[int, float]:
    """Compute win rate (accuracy) stratified by hop count.
    
    A "win" means the model's binary prediction (above/below threshold)
    matches the ground truth outcome.
    
    Expected pattern: 1-hop > 2-hop > 3-hop (confidence degrades with hops).
    
    Args:
        chains: List of causal chains with outcomes.
        results: Aggregation results for each chain.
        confidence_threshold: Threshold for binary prediction.
    
    Returns:
        Dict mapping hop count to win rate.
    """
    hop_data: dict[int, list[bool]] = {}

    for chain, result in zip(chains, results):
        if chain.outcome is None:
            continue
        n_hops = len(chain.hops)
        prediction = result.final_confidence >= confidence_threshold
        correct = prediction == chain.outcome
        hop_data.setdefault(n_hops, []).append(correct)

    return {k: float(np.mean(v)) for k, v in sorted(hop_data.items())}


def expected_calibration_error(
    predictions: list[float],
    outcomes: list[bool],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE).
    
    ECE = Σ (n_b / N) |acc_b - conf_b|
    
    where the sum is over bins, n_b is bin count, acc_b is observed accuracy,
    and conf_b is mean predicted confidence.
    
    Args:
        predictions: Predicted probabilities.
        outcomes: Binary outcomes.
        n_bins: Number of bins.
    
    Returns:
        ECE value (lower is better).
    """
    preds = np.array(predictions)
    obs = np.array(outcomes, dtype=float)
    N = len(preds)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (preds >= lo) & (preds < hi + 1e-10)
        count = mask.sum()
        if count > 0:
            acc = obs[mask].mean()
            conf = preds[mask].mean()
            ece += (count / N) * abs(acc - conf)

    return float(ece)


def evaluate_method(
    chains: list[CausalChain],
    method: AggregationMethod,
    method_kwargs: dict[str, Any] | None = None,
    n_bins: int = 10,
) -> CalibrationResult:
    """Run full calibration evaluation for one aggregation method.
    
    Args:
        chains: Labeled causal chains.
        method: Aggregation method to evaluate.
        method_kwargs: Extra kwargs for the aggregation method.
        n_bins: Number of calibration bins.
    
    Returns:
        CalibrationResult with all metrics.
    """
    if method_kwargs is None:
        method_kwargs = {}

    results = [aggregate(c, method, **method_kwargs) for c in chains]
    labeled = [(c, r) for c, r in zip(chains, results) if c.outcome is not None]
    predictions = [r.final_confidence for _, r in labeled]
    outcomes = [c.outcome for c, _ in labeled]  # type: ignore[misc]

    bs = brier_score(predictions, outcomes)
    bins = calibration_table(predictions, outcomes, n_bins)
    wr = win_rate_by_hop_count(chains, results)
    ece = expected_calibration_error(predictions, outcomes, n_bins)

    return CalibrationResult(
        method=method,
        brier_score=bs,
        bins=bins,
        win_rates=wr,
        n_chains=len(labeled),
        metadata={
            "expected_calibration_error": ece,
            "mean_confidence": float(np.mean(predictions)),
            "outcome_rate": float(np.mean(outcomes)),
        },
    )
