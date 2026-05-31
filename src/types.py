"""Data types and structures for causal chain uncertainty quantification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AggregationMethod(Enum):
    """Supported confidence aggregation methods."""
    NAIVE_MULTIPLY = "naive_multiply"
    LOG_ODDS = "log_odds"
    BAYESIAN = "bayesian"
    NOISY_OR = "noisy_or"
    DAMPENED = "dampened"


class StoppingReason(Enum):
    """Reasons for stopping chain evaluation."""
    MAX_HOPS = "max_hops"
    CONFIDENCE_FLOOR = "confidence_floor"
    CI_WIDTH = "ci_width"
    INFO_GAIN = "info_gain"
    COMPLETED = "completed"


@dataclass
class Hop:
    """A single hop in a causal chain.
    
    Attributes:
        description: Human-readable description of the causal link.
        confidence: Estimated probability that this causal link holds (0, 1).
        base_rate: Base rate of the effect occurring without the cause.
        source_reliability: Reliability of the confidence estimate (0, 1].
    """
    description: str
    confidence: float
    base_rate: float = 0.5
    source_reliability: float = 0.8


@dataclass
class CausalChain:
    """A multi-hop causal chain.
    
    Attributes:
        chain_id: Unique identifier.
        hops: Ordered list of causal hops.
        outcome: Ground truth outcome (True/False) if known.
        description: Human-readable description of the full chain.
    """
    chain_id: str
    hops: list[Hop]
    outcome: bool | None = None
    description: str = ""


@dataclass
class AggregationResult:
    """Result of aggregating confidence across a causal chain.
    
    Attributes:
        method: The aggregation method used.
        final_confidence: The aggregated confidence value.
        hop_confidences: Confidence at each intermediate hop.
        chain_id: ID of the chain this result belongs to.
        metadata: Additional method-specific information.
    """
    method: AggregationMethod
    final_confidence: float
    hop_confidences: list[float]
    chain_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StoppingDecision:
    """Decision about whether to stop evaluating a chain.
    
    Attributes:
        should_stop: Whether to stop.
        reason: Why the decision was made.
        confidence: Current aggregated confidence.
        hop_index: Which hop triggered the decision.
        details: Additional details.
    """
    should_stop: bool
    reason: StoppingReason
    confidence: float
    hop_index: int
    details: str = ""


@dataclass
class CalibrationResult:
    """Result of calibration analysis.
    
    Attributes:
        method: The aggregation method evaluated.
        brier_score: Brier score (lower is better).
        bins: Calibration bins with predicted/observed frequencies.
        win_rates: Win rate by hop count.
        n_chains: Number of chains evaluated.
        metadata: Additional metrics.
    """
    method: AggregationMethod
    brier_score: float
    bins: list[dict[str, float]]
    win_rates: dict[int, float]
    n_chains: int
    metadata: dict[str, Any] = field(default_factory=dict)
