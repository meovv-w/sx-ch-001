"""Stopping criteria for multi-hop causal chain evaluation.

Provides principled stopping rules to determine when additional hops
no longer provide sufficient value to justify continued analysis.
"""

from __future__ import annotations

import math
from typing import Any

from src.types import (
    AggregationMethod,
    AggregationResult,
    CausalChain,
    StoppingDecision,
    StoppingReason,
)
from src.aggregation import aggregate, _clamp


def _entropy(p: float) -> float:
    """Binary entropy H(p) = -p·log(p) - (1-p)·log(1-p)."""
    p = _clamp(p)
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def check_max_hops(
    chain: CausalChain,
    current_hop: int,
    max_hops: int = 6,
    **kwargs: Any,
) -> StoppingDecision:
    """Stop if the number of hops exceeds the maximum.
    
    Simple hard constraint to prevent arbitrarily long chains.
    """
    should_stop = current_hop >= max_hops
    return StoppingDecision(
        should_stop=should_stop,
        reason=StoppingReason.MAX_HOPS,
        confidence=0.0,
        hop_index=current_hop,
        details=f"hop {current_hop} >= max {max_hops}" if should_stop else "",
    )


def check_confidence_floor(
    chain: CausalChain,
    current_hop: int,
    confidence: float,
    floor: float = 0.05,
    **kwargs: Any,
) -> StoppingDecision:
    """Stop if aggregated confidence drops below a minimum floor.
    
    If the chain's confidence falls below the floor, the signal is too
    weak to be actionable. This prevents wasting analysis on chains that
    have already become implausible.
    """
    should_stop = confidence < floor
    return StoppingDecision(
        should_stop=should_stop,
        reason=StoppingReason.CONFIDENCE_FLOOR,
        confidence=confidence,
        hop_index=current_hop,
        details=f"confidence {confidence:.4f} < floor {floor}" if should_stop else "",
    )


def check_ci_width(
    chain: CausalChain,
    current_hop: int,
    confidence: float,
    n_samples: int = 100,
    ci_threshold: float = 0.15,
    **kwargs: Any,
) -> StoppingDecision:
    """Stop if the confidence interval width is narrow enough.
    
    Uses a Beta distribution approximation. Treat the current confidence
    as the posterior mean of a Beta distribution, compute the credible
    interval width, and stop if it's narrow enough (high certainty).
    
    The effective sample size grows with each hop, narrowing the CI.
    """
    # Effective alpha/beta from confidence and accumulated evidence
    # Use a pseudo-count that grows with hops
    effective_n = 2 + current_hop * n_samples / 6
    alpha = _clamp(confidence) * effective_n + 1
    beta_param = (1 - _clamp(confidence)) * effective_n + 1

    # Approximate CI width using normal approximation to Beta
    mean = alpha / (alpha + beta_param)
    var = (alpha * beta_param) / ((alpha + beta_param) ** 2 * (alpha + beta_param + 1))
    std = math.sqrt(var) if var > 0 else 0.0
    ci_width = 2 * 1.96 * std  # 95% CI width

    should_stop = ci_width < ci_threshold
    return StoppingDecision(
        should_stop=should_stop,
        reason=StoppingReason.CI_WIDTH,
        confidence=confidence,
        hop_index=current_hop,
        details=f"CI width {ci_width:.4f} < threshold {ci_threshold}" if should_stop else "",
    )


def check_information_gain(
    chain: CausalChain,
    current_hop: int,
    confidence: float,
    gain_threshold: float = 0.01,
    next_hop_confidence: float | None = None,
    **kwargs: Any,
) -> StoppingDecision:
    """Stop if the expected information gain from the next hop is too small.
    
    Information gain is the expected reduction in entropy:
    
    IG = H(P_current) - E[H(P_after_next_hop)]
    
    E[H] = P(next_true) · H(P|next_true) + P(next_false) · H(P|next_false)
    
    where:
        P(next_true) = next_hop_confidence (the probability the next link holds)
        P|next_true = updated posterior if next hop succeeds
        P|next_false = updated posterior if next hop fails
    
    If gain < threshold, the next hop won't meaningfully change our belief.
    """
    if current_hop >= len(chain.hops) - 1:
        return StoppingDecision(
            should_stop=True,
            reason=StoppingReason.INFO_GAIN,
            confidence=confidence,
            hop_index=current_hop,
            details="No more hops available",
        )

    p = _clamp(confidence)
    H_current = _entropy(p)

    # Estimate next hop confidence (use the actual next hop)
    if next_hop_confidence is None:
        next_hop_confidence = chain.hops[current_hop].confidence
    q = _clamp(next_hop_confidence)

    # If next hop succeeds: confidence goes up
    p_success = _clamp(p * q / (p * q + (1 - p) * (1 - q)))
    # If next hop fails: confidence goes down
    p_fail = _clamp(p * (1 - q) / (p * (1 - q) + (1 - p) * q))

    H_success = _entropy(p_success)
    H_fail = _entropy(p_fail)

    expected_H = q * H_success + (1 - q) * H_fail
    gain = H_current - expected_H

    should_stop = gain < gain_threshold
    return StoppingDecision(
        should_stop=should_stop,
        reason=StoppingReason.INFO_GAIN,
        confidence=confidence,
        hop_index=current_hop,
        details=f"info gain {gain:.4f} < threshold {gain_threshold}" if should_stop else "",
    )


def evaluate_stopping_criteria(
    chain: CausalChain,
    current_hop: int,
    confidence: float,
    config: dict[str, Any],
) -> StoppingDecision:
    """Evaluate all stopping criteria and return the first triggered one.
    
    Checks criteria in order: max_hops → confidence_floor → ci_width → info_gain.
    
    Args:
        chain: The causal chain being evaluated.
        current_hop: Index of the current hop.
        confidence: Current aggregated confidence.
        config: Configuration dict with stopping parameters.
    
    Returns:
        StoppingDecision indicating whether to stop and why.
    """
    # Max hops
    decision = check_max_hops(chain, current_hop, max_hops=config.get("max_hops", 6))
    if decision.should_stop:
        return decision

    # Confidence floor
    decision = check_confidence_floor(
        chain, current_hop, confidence, floor=config.get("confidence_floor", 0.05)
    )
    if decision.should_stop:
        return decision

    # CI width
    decision = check_ci_width(
        chain, current_hop, confidence,
        ci_threshold=config.get("ci_threshold", 0.15),
    )
    if decision.should_stop:
        return decision

    # Information gain
    decision = check_information_gain(
        chain, current_hop, confidence,
        gain_threshold=config.get("gain_threshold", 0.01),
    )
    if decision.should_stop:
        return decision

    return StoppingDecision(
        should_stop=False,
        reason=StoppingReason.COMPLETED,
        confidence=confidence,
        hop_index=current_hop,
    )
