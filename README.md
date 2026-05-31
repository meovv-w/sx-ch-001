# SX-CH-001: Multi-Hop Causal Chain Uncertainty Quantification

## Problem Statement

In quantitative trading, analysts often reason through **multi-hop causal chains** to generate trading signals. For example:

> Middle East conflict → Hormuz Strait blockade risk → crude oil supply tension → oil price rise → chemical raw material cost increase → chemical sector short

The naive approach to quantifying confidence in such a chain is to **multiply** the individual hop confidences:

$$P_{\text{chain}} = \prod_{i=1}^{n} p_i$$

This has well-known problems:
- **Exponential decay**: Even with $p_i = 0.8$, a 5-hop chain yields $0.8^5 = 0.33$ — far too pessimistic.
- **Independence assumption**: Real causal links are often correlated.
- **No principled stopping**: When should we stop adding hops?

This project implements **non-naive aggregation models**, **stopping criteria**, and **calibration validation** to address these limitations.

---

## Mathematical Formulations

### 1. Naive Multiplication (Baseline)

$$P_{\text{naive}} = \prod_{i=1}^{n} p_i$$

Assumes all hops are independent. Used as the baseline for comparison.

### 2. Log-Odds Aggregation

Converts probabilities to log-odds space where evidence combines additively:

$$L_{\text{prior}} = \log\frac{p_0}{1 - p_0}$$

$$L_{\text{chain}} = L_{\text{prior}} + \sum_{i=1}^{n} w_i \cdot \log\frac{p_i}{1 - p_i}$$

$$P_{\text{chain}} = \sigma(L_{\text{chain}}) = \frac{1}{1 + e^{-L_{\text{chain}}}}$$

where $w_i$ is the source reliability weight. This is motivated by the log-linear formulation of Bayesian updating.

### 3. Bayesian Sequential Updating

For each hop, updates the posterior using likelihood ratios:

$$P(H|E_i) = \frac{P(E_i|H) \cdot P(H)}{P(E_i|H) \cdot P(H) + P(E_i|\neg H) \cdot (1 - P(H))}$$

The likelihood ratio at each hop is:

$$\text{LR}_i = \frac{p_i / (1 - p_i)}{r_i / (1 - r_i)}$$

where $r_i$ is the base rate. The posterior becomes the prior for the next hop.

### 4. Noisy-OR Model

Models multiple independent causal paths to the same effect:

$$P(\text{effect}) = 1 - \prod_{i=1}^{n} (1 - p_i \cdot q_i) \cdot (1 - \lambda)$$

where $q_i$ is the mechanism reliability and $\lambda$ is the leak probability (background cause). Unlike naive multiplication, **more hops increase confidence** in this model.

### 5. Dampened Multiplication

Counters naive multiplication's excessive decay with a dampening exponent:

$$P_{\text{dampened}} = \left(\prod_{i=1}^{n} p_i\right)^{\frac{1}{1 + \alpha \cdot n}}$$

where $\alpha \geq 0$ is the dampening factor. When $\alpha = 0$, this reduces to naive multiplication. When $\alpha > 0$, the exponent $< 1$ raises the product closer to 1, counteracting excessive decay.

---

## Stopping Criteria

| Criterion | Formula | Intuition |
|-----------|---------|-----------|
| **Max Hops** | $n \geq n_{\max}$ | Hard limit on chain length |
| **Confidence Floor** | $P_{\text{chain}} < \theta_{\min}$ | Stop if signal is too weak |
| **CI Width** | $\text{CI}_{95\%} < \theta_{\text{CI}}$ | Stop if estimate is precise enough |
| **Information Gain** | $H(P) - \mathbb{E}[H(P')] < \theta_{\text{IG}}$ | Stop if next hop won't change belief |

---

## Project Structure

```
sx-ch-001/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── config/
│   └── default.json       # Default experiment configuration
├── src/
│   ├── __init__.py
│   ├── types.py           # Data classes and enums
│   ├── aggregation.py     # Confidence aggregation models
│   ├── stopping.py        # Stopping criteria
│   ├── chain_generator.py # Synthetic chain generation
│   ├── calibration.py     # Calibration evaluation
│   └── runner.py          # Experiment orchestration
├── tests/
│   ├── __init__.py
│   ├── test_aggregation.py
│   ├── test_stopping.py
│   ├── test_calibration.py
│   └── test_chain_generator.py
├── scripts/
│   └── run_experiment.py  # CLI entry point
└── report/                # Generated experiment reports
```

---

## Installation

```bash
cd sx-ch-001
pip install -r requirements.txt
```

## Usage

### Run the full experiment:

```bash
python scripts/run_experiment.py
```

### With custom config:

```bash
python scripts/run_experiment.py --config config/default.json --seed 42
```

### Run tests:

```bash
pytest tests/ -v
```

---

## Reproducing Results

All experiments use a fixed random seed (default: 42) for full reproducibility:

```bash
python scripts/run_experiment.py --seed 42
```

The report is saved to `report/report_<timestamp>.json` containing:
- Brier scores for all methods
- Calibration bin data
- Win rates by hop count
- Stopping criteria examples

---

## Evaluation Metrics

### Brier Score

$$\text{BS} = \frac{1}{N} \sum_{i=1}^{N} (p_i - o_i)^2$$

Measures mean squared error of probabilistic predictions. Range [0, 1], lower is better. **Target: < 0.15 (S-tier)**.

### Expected Calibration Error (ECE)

$$\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N} |\text{acc}_b - \text{conf}_b|$$

Measures how well predicted probabilities match observed frequencies. Lower is better.

### Win Rate by Hop Count

Accuracy of binary predictions (threshold = 0.5) stratified by chain length. Expected pattern: 1-hop > 2-hop > 3-hop.

### Calibration Table

Binned comparison of mean predicted probability vs. observed frequency. Perfect calibration means these are equal in each bin.

---

## Results Summary

Run `python scripts/run_experiment.py` to generate results. The report will show:

| Method | Brier Score | vs Naive | ECE |
|--------|------------|----------|-----|
| naive_multiply | (baseline) | — | — |
| log_odds | (better) | ↓ | ↓ |
| bayesian | (better) | ↓ | ↓ |
| noisy_or | (varies) | ↓ | — |
| dampened | (better) | ↓ | ↓ |

Non-naive methods should outperform naive multiplication, especially on longer chains.

---

## Challenge Tier Targets

| Tier | Requirements | Target |
|------|-------------|--------|
| **S** | Brier < 0.15, 50+ chains, full calibration | ✅ |
| **A** | Brier 0.15-0.20, calibration framework | ✅ |
| **B** | 2+ methods, stopping criteria, synthetic cases | ✅ |
| **C** | Analysis of naive failure, 1+ alternative | ✅ |
