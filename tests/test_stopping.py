"""Tests for stopping criteria."""

from __future__ import annotations

import pytest

from src.stopping import (
    check_max_hops,
    check_confidence_floor,
    check_ci_width,
    check_information_gain,
    evaluate_stopping_criteria,
)
from src.types import CausalChain, Hop, StoppingReason


def _chain(n: int = 3) -> CausalChain:
    hops = [Hop(description=f"h{i}", confidence=0.7) for i in range(n)]
    return CausalChain(chain_id="test", hops=hops)


class TestMaxHops:
    def test_stops_at_max(self):
        c = _chain(5)
        d = check_max_hops(c, 5, max_hops=5)
        assert d.should_stop
        assert d.reason == StoppingReason.MAX_HOPS

    def test_continues_below_max(self):
        c = _chain(5)
        d = check_max_hops(c, 3, max_hops=5)
        assert not d.should_stop


class TestConfidenceFloor:
    def test_stops_below_floor(self):
        c = _chain()
        d = check_confidence_floor(c, 2, confidence=0.03, floor=0.05)
        assert d.should_stop
        assert d.reason == StoppingReason.CONFIDENCE_FLOOR

    def test_continues_above_floor(self):
        c = _chain()
        d = check_confidence_floor(c, 2, confidence=0.5, floor=0.05)
        assert not d.should_stop


class TestCIWidth:
    def test_narrows_with_hops(self):
        """CI should narrow as more hops are accumulated."""
        c = _chain(6)
        d_early = check_ci_width(c, 1, confidence=0.5, ci_threshold=0.01)
        d_late = check_ci_width(c, 5, confidence=0.5, ci_threshold=0.01)
        # Later hops have narrower CI (more evidence)
        assert not d_early.should_stop or d_late.should_stop


class TestInformationGain:
    def test_stops_when_gain_low(self):
        c = _chain(3)
        d = check_information_gain(c, 2, confidence=0.99, gain_threshold=0.5)
        assert d.should_stop

    def test_continues_when_gain_high(self):
        c = _chain(3)
        d = check_information_gain(c, 0, confidence=0.6, gain_threshold=0.001)
        assert not d.should_stop


class TestEvaluateAll:
    def test_returns_decision(self):
        c = _chain(3)
        d = evaluate_stopping_criteria(c, 0, 0.7, {"max_hops": 6, "confidence_floor": 0.05, "ci_threshold": 0.15, "gain_threshold": 0.01})
        assert isinstance(d.should_stop, bool)
