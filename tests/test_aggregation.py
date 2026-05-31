"""Tests for aggregation models."""

from __future__ import annotations

import math
import pytest

from src.aggregation import (
    naive_multiply,
    log_odds_aggregate,
    bayesian_update,
    noisy_or_aggregate,
    dampened_multiply,
    aggregate,
    _clamp,
    _log_odds,
    _sigmoid,
)
from src.types import AggregationMethod, CausalChain, Hop


def _make_chain(confs: list[float], chain_id: str = "test") -> CausalChain:
    """Helper to make a chain from a list of confidences."""
    hops = [Hop(description=f"hop_{i}", confidence=c) for i, c in enumerate(confs)]
    return CausalChain(chain_id=chain_id, hops=hops)


class TestHelpers:
    def test_clamp(self):
        assert _clamp(0.5) == 0.5
        assert _clamp(0.0) > 0
        assert _clamp(1.0) < 1

    def test_log_odds_sigmoid_roundtrip(self):
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            assert abs(_sigmoid(_log_odds(p)) - p) < 1e-6


class TestNaiveMultiply:
    def test_single_hop(self):
        chain = _make_chain([0.8])
        r = naive_multiply(chain)
        assert abs(r.final_confidence - 0.8) < 1e-6

    def test_two_hops(self):
        chain = _make_chain([0.8, 0.7])
        r = naive_multiply(chain)
        assert abs(r.final_confidence - 0.56) < 1e-6

    def test_monotonic_decay(self):
        """More hops → lower confidence (naive multiplication's flaw)."""
        chain_short = _make_chain([0.8, 0.8])
        chain_long = _make_chain([0.8, 0.8, 0.8, 0.8])
        assert naive_multiply(chain_short).final_confidence > \
               naive_multiply(chain_long).final_confidence


class TestLogOdds:
    def test_single_hop(self):
        chain = _make_chain([0.8])
        r = log_odds_aggregate(chain)
        assert r.final_confidence > 0.5  # Should be pulled towards 0.8

    def test_less_decay_than_naive(self):
        """Log-odds should decay less aggressively than naive."""
        chain = _make_chain([0.7, 0.7, 0.7, 0.7])
        naive = naive_multiply(chain)
        lo = log_odds_aggregate(chain)
        assert lo.final_confidence > naive.final_confidence

    def test_bounded(self):
        chain = _make_chain([0.9, 0.9, 0.9, 0.9, 0.9])
        r = log_odds_aggregate(chain)
        assert 0 < r.final_confidence < 1


class TestBayesian:
    def test_single_hop(self):
        chain = _make_chain([0.8])
        r = bayesian_update(chain)
        assert 0 < r.final_confidence < 1

    def test_higher_confidence_gives_higher_posterior(self):
        """Higher confidence should yield higher posterior."""
        hop_high = Hop(description="h", confidence=0.8, base_rate=0.3)
        hop_low = Hop(description="h", confidence=0.5, base_rate=0.3)
        chain_high = CausalChain(chain_id="a", hops=[hop_high])
        chain_low = CausalChain(chain_id="b", hops=[hop_low])
        r_high = bayesian_update(chain_high)
        r_low = bayesian_update(chain_low)
        assert r_high.final_confidence > r_low.final_confidence


class TestNoisyOR:
    def test_single_hop(self):
        chain = _make_chain([0.8])
        r = noisy_or_aggregate(chain)
        assert r.final_confidence > 0.5  # includes leak + mechanism

    def test_more_hops_increase_confidence(self):
        """Noisy-OR: more independent paths → higher confidence."""
        chain_short = _make_chain([0.3])
        chain_long = _make_chain([0.3, 0.3, 0.3])
        assert noisy_or_aggregate(chain_long).final_confidence > \
               noisy_or_aggregate(chain_short).final_confidence


class TestDampened:
    def test_reduces_decay(self):
        """Dampened should give higher confidence than naive for long chains."""
        chain = _make_chain([0.7, 0.7, 0.7, 0.7])
        naive = naive_multiply(chain)
        damp = dampened_multiply(chain)
        assert damp.final_confidence > naive.final_confidence

    def test_zero_dampening_equals_naive(self):
        """With dampening_factor=0, should match naive."""
        chain = _make_chain([0.7, 0.7, 0.7])
        naive = naive_multiply(chain).final_confidence
        damp = dampened_multiply(chain, dampening_factor=0.0).final_confidence
        assert abs(naive - damp) < 1e-6

    def test_bounded(self):
        chain = _make_chain([0.95, 0.95, 0.95, 0.95, 0.95])
        r = dampened_multiply(chain)
        assert 0 < r.final_confidence <= 1


class TestRegistry:
    def test_all_methods_registered(self):
        for method in AggregationMethod:
            chain = _make_chain([0.7, 0.7])
            r = aggregate(chain, method)
            assert 0 < r.final_confidence <= 1
