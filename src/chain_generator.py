"""Synthetic causal chain generation for calibration and testing.

Generates labeled causal chains where ground truth is determined by a
dampened/correlated model that reflects real-world causal dependencies.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from src.types import CausalChain, Hop


# Predefined causal chain templates for realistic synthetic data
CHAIN_TEMPLATES: list[dict[str, Any]] = [
    # 1-hop chains (direct causal links)
    {
        "description": "Fed rate hike → Bond yield increase",
        "hops": [("Fed signals rate hike", 0.78, 0.30)],
        "difficulty": "easy",
    },
    {
        "description": "Strong earnings report → Stock price rise",
        "hops": [("Company beats earnings expectations", 0.72, 0.40)],
        "difficulty": "easy",
    },
    {
        "description": "OPEC production cut → Oil price increase",
        "hops": [("OPEC announces supply cut", 0.82, 0.35)],
        "difficulty": "easy",
    },
    {
        "description": "CPI surprise → Market selloff",
        "hops": [("CPI comes in above expectations", 0.75, 0.35)],
        "difficulty": "easy",
    },
    # 2-hop chains
    {
        "description": "Supply chain disruption → Price pressure → Retail stock decline",
        "hops": [
            ("Factory shutdown reduces supply", 0.68, 0.30),
            ("Reduced supply increases prices, hurting retailers", 0.62, 0.40),
        ],
        "difficulty": "medium",
    },
    {
        "description": "Geopolitical tension → Energy spike → Transportation cost rise",
        "hops": [
            ("Middle East conflict escalates", 0.55, 0.25),
            ("Energy prices spike on supply fears", 0.70, 0.30),
        ],
        "difficulty": "medium",
    },
    {
        "description": "Drought → Crop failure → Food inflation",
        "hops": [
            ("Severe drought damages crops", 0.52, 0.20),
            ("Crop failure raises food prices", 0.65, 0.35),
        ],
        "difficulty": "medium",
    },
    {
        "description": "Rate hike → Housing slowdown → Construction sector decline",
        "hops": [
            ("Central bank raises rates aggressively", 0.70, 0.30),
            ("Housing demand falls on higher mortgage rates", 0.60, 0.35),
        ],
        "difficulty": "medium",
    },
    # 3-hop chains
    {
        "description": "Tech regulation → Compliance costs → Margin compression → Stock decline",
        "hops": [
            ("New tech regulation enacted", 0.60, 0.30),
            ("Compliance costs increase significantly", 0.65, 0.35),
            ("Margin compression leads to earnings miss", 0.55, 0.40),
        ],
        "difficulty": "hard",
    },
    {
        "description": "China slowdown → Commodity demand drop → Mining layoffs → Regional recession",
        "hops": [
            ("China GDP growth slows sharply", 0.45, 0.25),
            ("Commodity demand falls on weak construction", 0.60, 0.30),
            ("Mining companies announce layoffs", 0.50, 0.25),
        ],
        "difficulty": "hard",
    },
    {
        "description": "Pandemic → Remote work → Office REIT decline → Commercial loan stress",
        "hops": [
            ("New pandemic variant causes lockdowns", 0.40, 0.15),
            ("Remote work adoption accelerates", 0.70, 0.40),
            ("Office REIT occupancy drops sharply", 0.55, 0.30),
        ],
        "difficulty": "hard",
    },
    # 4-hop chains
    {
        "description": "Middle East conflict → Hormuz blockade → Oil supply tension → "
                       "Chemical raw material cost → Chemical sector short",
        "hops": [
            ("Middle East conflict escalates to military action", 0.40, 0.15),
            ("Hormuz Strait shipping disrupted", 0.55, 0.20),
            ("Crude oil supply tension drives prices up 20%+", 0.65, 0.30),
            ("Chemical raw material costs spike, hurting margins", 0.60, 0.35),
        ],
        "difficulty": "expert",
    },
    {
        "description": "Housing bubble → Mortgage defaults → Bank losses → Credit contraction → Recession",
        "hops": [
            ("Housing prices decline 15%+", 0.35, 0.15),
            ("Mortgage default rate spikes", 0.55, 0.20),
            ("Banks report significant loan losses", 0.60, 0.25),
            ("Credit conditions tighten sharply", 0.50, 0.30),
        ],
        "difficulty": "expert",
    },
    # 5-hop chain
    {
        "description": "AI breakthrough → Automation wave → Job displacement → "
                       "Consumer spending drop → Retail recession → Market correction",
        "hops": [
            ("Major AI capability breakthrough announced", 0.45, 0.20),
            ("Companies rapidly adopt automation", 0.50, 0.25),
            ("Significant white-collar job displacement", 0.40, 0.20),
            ("Consumer spending contracts meaningfully", 0.45, 0.30),
            ("Retail sector enters recession", 0.50, 0.35),
        ],
        "difficulty": "expert",
    },
]


def _ground_truth_probability(
    hop_probs: list[float],
    dampening: float = 0.30,
    noise_std: float = 0.04,
    rng: np.random.Generator | None = None,
) -> float:
    """Compute ground truth probability using a dampened model.
    
    In real-world causal chains, hops are NOT independent. Positive
    correlations between consecutive hops mean the true chain probability
    is HIGHER than the naive product. The dampened model captures this:
    
    P_true = (∏ p_i)^(1/(1 + α·n)) + noise
    
    where α is the dampening factor and n is the number of hops.
    
    This is motivated by the observation that causal chains in markets
    have "momentum" — if early links hold, later links are more likely.
    
    Args:
        hop_probs: Marginal probability of each hop.
        dampening: Dampening factor (higher → less decay).
        noise_std: Noise added to the true probability.
        rng: Random generator.
    
    Returns:
        Ground truth probability (clipped to [0.01, 0.99]).
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(hop_probs)
    naive_product = float(np.prod(hop_probs))

    # Dampened probability: raises naive product closer to 1
    exponent = 1.0 / (1.0 + dampening * n)
    dampened_p = naive_product ** exponent

    # Add small noise to avoid perfect calibration
    noise = rng.normal(0, noise_std)
    true_p = dampened_p + noise

    return float(np.clip(true_p, 0.01, 0.99))


def _generate_chain_instance(
    template: dict[str, Any],
    instance_id: int,
    noise_std: float = 0.06,
    dampening: float = 0.30,
    rng: np.random.Generator | None = None,
) -> CausalChain:
    """Generate a single chain instance from a template with noise.
    
    Args:
        template: Chain template with hop descriptions and base probabilities.
        instance_id: Unique ID for this instance.
        noise_std: Standard deviation of noise added to hop confidences.
        dampening: Dampening factor for ground truth generation.
        rng: NumPy random generator for reproducibility.
    
    Returns:
        A CausalChain with noisy confidences and a ground truth outcome.
    """
    if rng is None:
        rng = np.random.default_rng()

    hops: list[Hop] = []
    base_probs: list[float] = []

    for desc, base_conf, base_rate in template["hops"]:
        # Add noise to the base confidence (the ANALYST's estimate)
        noise = rng.normal(0, noise_std)
        conf = float(np.clip(base_conf + noise, 0.05, 0.95))

        # Base rate also has noise
        br_noise = rng.normal(0, noise_std * 0.5)
        br = float(np.clip(base_rate + br_noise, 0.05, 0.80))

        # Source reliability
        reliability = float(np.clip(rng.normal(0.8, 0.08), 0.4, 1.0))

        hops.append(Hop(
            description=desc,
            confidence=conf,
            base_rate=br,
            source_reliability=reliability,
        ))
        base_probs.append(base_conf)  # Use BASE conf for ground truth (no noise)

    # Generate ground truth probability using dampened model
    true_p = _ground_truth_probability(
        base_probs, dampening=dampening, noise_std=0.03, rng=rng
    )

    # Sample outcome
    outcome = bool(rng.random() < true_p)

    chain_id = f"{template['difficulty']}_{instance_id:03d}"
    return CausalChain(
        chain_id=chain_id,
        hops=hops,
        outcome=outcome,
        description=template["description"],
    )


def generate_synthetic_chains(
    n_per_template: int = 6,
    noise_std: float = 0.06,
    dampening: float = 0.30,
    seed: int = 42,
    extra_random_chains: int = 15,
) -> list[CausalChain]:
    """Generate a diverse set of synthetic causal chains with ground truth.
    
    Creates chains from predefined templates (with noise) plus additional
    randomly generated chains to ensure diversity.
    
    The ground truth uses a dampened model where:
    - True probability = (∏p_i)^(1/(1+α·n)) + noise
    - This models positive correlation between hops
    - Naive multiplication is too pessimistic (the core problem)
    - The dampened aggregation method should be best calibrated
    
    Args:
        n_per_template: Number of instances per template.
        noise_std: Noise level for hop confidence perturbation.
        dampening: Dampening factor for ground truth generation.
        seed: Random seed for reproducibility.
        extra_random_chains: Number of additional random chains.
    
    Returns:
        List of CausalChain objects with ground truth outcomes.
    """
    rng = np.random.default_rng(seed)
    chains: list[CausalChain] = []

    # Generate from templates
    for template in CHAIN_TEMPLATES:
        for i in range(n_per_template):
            chain = _generate_chain_instance(
                template, i,
                noise_std=noise_std,
                dampening=dampening,
                rng=rng,
            )
            chains.append(chain)

    # Generate extra random chains of varying lengths
    for i in range(extra_random_chains):
        n_hops = int(rng.integers(1, 7))
        # Generate realistic hop probabilities (decreasing with distance)
        base_p = float(np.clip(rng.normal(0.65, 0.12), 0.3, 0.9))
        template = {
            "description": f"Random chain {i} ({n_hops} hops)",
            "hops": [
                (f"Hop {j}: random causal link",
                 float(np.clip(base_p - 0.03 * j + rng.normal(0, 0.05), 0.15, 0.90)),
                 float(np.clip(rng.normal(0.30, 0.08), 0.10, 0.60)))
                for j in range(n_hops)
            ],
            "difficulty": "random",
        }
        chain = _generate_chain_instance(
            template, 1000 + i,
            noise_std=noise_std,
            dampening=dampening,
            rng=rng,
        )
        chains.append(chain)

    return chains


def get_chain_summary(chains: list[CausalChain]) -> dict[str, Any]:
    """Get summary statistics for a set of chains.
    
    Args:
        chains: List of causal chains.
    
    Returns:
        Dictionary with summary statistics.
    """
    hop_counts = [len(c.hops) for c in chains]
    outcomes = [c.outcome for c in chains if c.outcome is not None]
    return {
        "total_chains": len(chains),
        "hop_count_distribution": {i: hop_counts.count(i) for i in sorted(set(hop_counts))},
        "mean_hops": float(np.mean(hop_counts)),
        "outcome_rate": float(np.mean(outcomes)) if outcomes else None,
        "chains_with_outcomes": len(outcomes),
    }
