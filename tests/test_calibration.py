"""Tests for calibration evaluation."""

from __future__ import annotations

import pytest

from src.calibration import (
    brier_score,
    calibration_table,
    win_rate_by_hop_count,
    expected_calibration_error,
    evaluate_method,
)
from src.types import AggregationMethod, AggregationResult, CausalChain, Hop


class TestBrierScore:
    def test_perfect_prediction(self):
        preds = [1.0, 0.0, 1.0, 0.0]
        outcomes = [True, False, True, False]
        assert brier_score(preds, outcomes) == pytest.approx(0.0)

    def test_worst_prediction(self):
        preds = [0.0, 1.0, 0.0, 1.0]
        outcomes = [True, False, True, False]
        assert brier_score(preds, outcomes) == pytest.approx(1.0)

    def test_constant_half(self):
        preds = [0.5, 0.5, 0.5, 0.5]
        outcomes = [True, False, True, False]
        assert brier_score(preds, outcomes) == pytest.approx(0.25)


class TestCalibrationTable:
    def test_returns_bins(self):
        preds = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        outcomes = [False, False, True, True, True, True]
        bins = calibration_table(preds, outcomes, n_bins=5)
        assert len(bins) == 5
        for b in bins:
            assert "mean_predicted" in b
            assert "observed_frequency" in b
            assert "count" in b


class TestWinRateByHopCount:
    def test_computes_rates(self):
        chains = [
            CausalChain(chain_id="a", hops=[Hop(description="h", confidence=0.8)], outcome=True),
            CausalChain(chain_id="b", hops=[Hop(description="h", confidence=0.8),
                                            Hop(description="h2", confidence=0.7)], outcome=True),
        ]
        results = [
            AggregationResult(method=AggregationMethod.NAIVE_MULTIPLY,
                              final_confidence=0.8, hop_confidences=[0.8], chain_id="a"),
            AggregationResult(method=AggregationMethod.NAIVE_MULTIPLY,
                              final_confidence=0.56, hop_confidences=[0.7, 0.56], chain_id="b"),
        ]
        wr = win_rate_by_hop_count(chains, results)
        assert 1 in wr
        assert 2 in wr


class TestECE:
    def test_perfect_calibration(self):
        # Predictions that perfectly match outcomes
        preds = [0.0, 0.0, 1.0, 1.0]
        outcomes = [False, False, True, True]
        ece = expected_calibration_error(preds, outcomes, n_bins=2)
        assert ece < 0.1


class TestEvaluateMethod:
    def test_runs_all_methods(self):
        chains = [
            CausalChain(
                chain_id="test",
                hops=[Hop(description="h", confidence=0.7, base_rate=0.3)],
                outcome=True,
            ),
        ]
        for method in AggregationMethod:
            result = evaluate_method(chains, method)
            assert result.brier_score >= 0
