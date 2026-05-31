"""Confidence aggregation models for multi-hop causal chains.

This module implements several non-naive aggregation methods that address
the limitations of simple probability multiplication for causal chains.
"""

from __future__ import annotations

import math
from typing import Any

from src.types import AggregationMethod, AggregationResult, CausalChain


def _clamp(x: float, lo: float = 1e-6, hi: float = 1 - 1e-6) -> float:
    """Clamp a value to (lo, hi) to avoid log(0) or division by zero."""
    return max(lo, min(hi, x))


def _log_odds(p: float) -> float:
    """Convert probability to log-odds: log(p / (1-p))."""
    p = _clamp(p)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    """Convert log-odds back to probability: 1 / (1 + exp(-x))."""
    if x < -500:
        return 0.0
    if x > 500:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# Naive multiplication (baseline)
# ---------------------------------------------------------------------------

def naive_multiply(chain: CausalChain, **kwargs: Any) -> AggregationResult:
    """Baseline: multiply all hop confidences directly.
    
    P_chain = ∏ p_i
    
    This assumes all hops are independent, which is rarely true and leads
    to overly pessimistic confidence estimates for long chains.
    """
    hop_confs: list[float] = []
    result = 1.0
    for hop in chain.hops:
        p = _clamp(hop.confidence)
        result *= p
        hop_confs.append(result)

    return AggregationResult(
        method=AggregationMethod.NAIVE_MULTIPLY,
        final_confidence=result,
        hop_confidences=hop_confs,
        chain_id=chain.chain_id,
    )


# ---------------------------------------------------------------------------
# Log-odds aggregation
# ---------------------------------------------------------------------------

def log_odds_aggregate(
    chain: CausalChain,
    prior: float = 0.35,
    weight_decay: float = 0.85,
    **kwargs: Any,
) -> AggregationResult:
    """Aggregate confidences in log-odds space with decaying weights.
    
    Instead of multiplying probabilities, we work in log-odds space where
    evidence combines additively. Weights decay geometrically to prevent
    over-confidence on long chains.
    
    L_prior = log(prior / (1 - prior))
    L_chain = L_prior + Σ_i  w_i * log(p_i / (1 - p_i))
    P_chain = sigmoid(L_chain)
    
    where w_i = γ^(i-1) with γ ∈ (0, 1) being the weight decay factor.
    
    The weight decay models the fact that causal propagation weakens over
    distance — each additional hop provides diminishing evidence.
    """
    L = _log_odds(prior)
    hop_confs: list[float] = []
    weight = 1.0

    for hop in chain.hops:
        p = _clamp(hop.confidence)
        w = weight * hop.source_reliability
        L += w * _log_odds(p)
        hop_confs.append(_sigmoid(L))
        weight *= weight_decay

    return AggregationResult(
        method=AggregationMethod.LOG_ODDS,
        final_confidence=_sigmoid(L),
        hop_confidences=hop_confs,
        chain_id=chain.chain_id,
        metadata={"prior": prior, "weight_decay": weight_decay},
    )


# ---------------------------------------------------------------------------
# Bayesian sequential updating
# ---------------------------------------------------------------------------

def bayesian_update(
    chain: CausalChain,
    prior: float = 0.35,
    evidence_strength: float = 0.6,
    **kwargs: Any,
) -> AggregationResult:
    """Bayesian sequential updating with moderated evidence.
    
    For each hop, we update the posterior using a moderated likelihood ratio.
    Instead of using the full odds ratio (which can be extreme), we scale
    the evidence by an `evidence_strength` parameter.
    
    The update rule:
        LR_i = 1 + evidence_strength * (p_i / (1 - p_i) - 1)
        posterior = LR_i * prior / (LR_i * prior + (1 - prior))
    
    When evidence_strength=1, this is standard Bayesian with full odds.
    When evidence_strength<1, evidence is tempered (more conservative).
    
    This addresses the over-confidence problem where standard Bayesian
    updating pushes posteriors to extremes too quickly.
    """
    posterior = _clamp(prior)
    hop_confs: list[float] = []

    for hop in chain.hops:
        p = _clamp(hop.confidence)
        
        # Full odds ratio
        full_odds = p / (1 - p)
        # Moderate the evidence: interpolate between 1 (no evidence) and full odds
        moderated_odds = 1.0 + evidence_strength * (full_odds - 1.0)
        
        # Bayesian update with moderated LR
        numerator = moderated_odds * posterior
        posterior = numerator / (numerator + (1 - posterior))
        posterior = _clamp(posterior)
        hop_confs.append(posterior)

    return AggregationResult(
        method=AggregationMethod.BAYESIAN,
        final_confidence=posterior,
        hop_confidences=hop_confs,
        chain_id=chain.chain_id,
        metadata={"prior": prior, "evidence_strength": evidence_strength},
    )


# ---------------------------------------------------------------------------
# Noisy-OR model (multi-path)
# ---------------------------------------------------------------------------

def noisy_or_aggregate(
    chain: CausalChain,
    leak_probability: float = 0.02,
    mechanism_decay: float = 0.9,
    **kwargs: Any,
) -> AggregationResult:
    """Noisy-OR model with mechanism decay for sequential chains.
    
    Models the scenario where the final effect can be triggered through
    multiple causal paths. For sequential chains, each hop provides an
    independent "opportunity" for the causal link to hold, but later
    mechanisms have decaying effectiveness.
    
    P(effect) = 1 - ∏(1 - p_i · q_i · δ^(i-1)) · (1 - λ)
    
    where:
        p_i = confidence of hop i
        q_i = source reliability of hop i
        δ = mechanism decay factor (models weakening over distance)
        λ = leak probability (background cause)
    
    The key difference from naive multiplication: MORE hops → HIGHER
    confidence (more paths to the effect), not lower.
    """
    prob_no_effect = 1.0 - leak_probability
    hop_confs: list[float] = []
    decay = 1.0

    for hop in chain.hops:
        p = _clamp(hop.confidence)
        q = _clamp(hop.source_reliability, lo=0.1, hi=1.0)
        # Probability this mechanism fails
        prob_no_effect *= (1.0 - p * q * decay)
        decay *= mechanism_decay
        # P(at least one mechanism succeeds)
        conf = 1.0 - prob_no_effect
        hop_confs.append(conf)

    final = 1.0 - prob_no_effect

    return AggregationResult(
        method=AggregationMethod.NOISY_OR,
        final_confidence=_clamp(final, lo=0.0, hi=1.0),
        hop_confidences=hop_confs,
        chain_id=chain.chain_id,
        metadata={"leak_probability": leak_probability, "mechanism_decay": mechanism_decay},
    )


# ---------------------------------------------------------------------------
# Dampened multiplication
# ---------------------------------------------------------------------------

def dampened_multiply(
    chain: CausalChain,
    dampening_factor: float = 0.35,
    **kwargs: Any,
) -> AggregationResult:
    """Dampened multiplication that counters naive multiplication's excessive decay.
    
    Simple multiplication P = ∏p_i decays exponentially with chain length.
    This method applies a dampening exponent that reduces the compounding decay:
    
    P_chain = (∏ p_i) ^ (1 / (1 + α·n))
    
    where:
        α = dampening_factor (≥ 0)
        n = number of hops
    
    When α = 0, this reduces to naive multiplication.
    When α > 0, the exponent < 1, raising the product closer to 1 and
    countering the excessive decay. More hops → more correction.
    
    This is the simplest and most intuitive correction to naive multiplication,
    and it matches the ground truth model used for synthetic chain generation.
    """
    naive_product = 1.0
    hop_confs: list[float] = []
    n = len(chain.hops)
    alpha = dampening_factor

    for hop in chain.hops:
        p = _clamp(hop.confidence)
        naive_product *= p

    # Dampening exponent: 1 / (1 + α·n)
    exponent = 1.0 / (1.0 + alpha * n)
    dampened = naive_product ** exponent

    # Compute intermediate hop confidences (cumulative dampened)
    running = 1.0
    for i, hop in enumerate(chain.hops):
        p = _clamp(hop.confidence)
        running *= p
        k = i + 1  # number of hops so far
        exp_k = 1.0 / (1.0 + alpha * k)
        hop_confs.append(running ** exp_k)

    return AggregationResult(
        method=AggregationMethod.DAMPENED,
        final_confidence=_clamp(dampened, lo=0.0, hi=1.0),
        hop_confidences=hop_confs,
        chain_id=chain.chain_id,
        metadata={"dampening_factor": dampening_factor, "exponent": exponent},
    )


# ---------------------------------------------------------------------------
# Registry of all aggregation methods
# ---------------------------------------------------------------------------

AGGREGATION_METHODS: dict[AggregationMethod, callable] = {
    AggregationMethod.NAIVE_MULTIPLY: naive_multiply,
    AggregationMethod.LOG_ODDS: log_odds_aggregate,
    AggregationMethod.BAYESIAN: bayesian_update,
    AggregationMethod.NOISY_OR: noisy_or_aggregate,
    AggregationMethod.DAMPENED: dampened_multiply,
}


def aggregate(
    chain: CausalChain,
    method: AggregationMethod,
    **kwargs: Any,
) -> AggregationResult:
    """Run a specified aggregation method on a causal chain.
    
    Args:
        chain: The causal chain to evaluate.
        method: Which aggregation method to use.
        **kwargs: Method-specific parameters.
    
    Returns:
        AggregationResult with the aggregated confidence.
    """
    fn = AGGREGATION_METHODS[method]
    return fn(chain, **kwargs)
