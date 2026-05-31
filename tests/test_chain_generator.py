"""Tests for chain generation."""

from __future__ import annotations

import pytest

from src.chain_generator import generate_synthetic_chains, get_chain_summary


class TestChainGeneration:
    def test_generates_enough_chains(self):
        chains = generate_synthetic_chains(seed=42)
        assert len(chains) >= 50

    def test_chains_have_outcomes(self):
        chains = generate_synthetic_chains(seed=42)
        labeled = [c for c in chains if c.outcome is not None]
        assert len(labeled) >= 50

    def test_hops_have_valid_confidences(self):
        chains = generate_synthetic_chains(seed=42)
        for chain in chains:
            for hop in chain.hops:
                assert 0.0 < hop.confidence < 1.0
                assert 0.0 < hop.base_rate < 1.0

    def test_reproducible(self):
        c1 = generate_synthetic_chains(seed=123)
        c2 = generate_synthetic_chains(seed=123)
        assert len(c1) == len(c2)
        for a, b in zip(c1, c2):
            assert len(a.hops) == len(b.hops)

    def test_various_hop_counts(self):
        chains = generate_synthetic_chains(seed=42)
        hop_counts = set(len(c.hops) for c in chains)
        assert len(hop_counts) >= 4  # At least 4 different hop counts


class TestChainSummary:
    def test_summary_fields(self):
        chains = generate_synthetic_chains(seed=42)
        s = get_chain_summary(chains)
        assert "total_chains" in s
        assert "hop_count_distribution" in s
        assert "mean_hops" in s
        assert "outcome_rate" in s
        assert s["total_chains"] >= 50
