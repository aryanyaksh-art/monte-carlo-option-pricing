# Monte Carlo Option Pricing and Risk Analysis in Python

## Overview

This project implements a complete Monte Carlo simulation framework for pricing
European and path-dependent options under Geometric Brownian Motion (GBM) in
the Black–Scholes risk-neutral setting. Monte Carlo prices are rigorously
validated against Black–Scholes closed-form solutions, with a convergence study
showing the error shrinks at the expected 1/√N rate. The project also prices an
Asian arithmetic-average call, demonstrates antithetic variates variance
reduction (achieving a 3.4× effective simulation speedup), and computes
empirical VaR and Expected Shortfall for a long call position.

---

## Features

| Feature | Detail |
|---|---|
| **European options** | Monte Carlo call & put with confidence intervals |
| **Black–Scholes validation** | Absolute/relative error + CI containment check |
| **Convergence analysis** | Plot of MC price vs. N paths with error bars |
| **Asian call (path-dependent)** | Arithmetic-average price, multi-step GBM paths |
| **Antithetic variates** | 46% SE reduction ≈ 3.4× equivalent path count |
| **Delta (bump & revalue)** | Numerical Greek vs. analytic B–S delta |
| **VaR & Expected Shortfall** | Empirical 95%/99% risk metrics from P&L distribution |
| **Dashboard plot** | Four-panel summary figure |

---

## Methods Summary

### Geometric Brownian Motion (risk-neutral measure)
Terminal stock price (one-step):

```
S_T = S0 · exp( (r - 0.5σ²)T + σ√T · Z ),    Z ~ N(0,1)
```

Multi-step (Asian option):

```
S_{t+dt} = S_t · exp( (r - 0.5σ²)dt + σ√dt · Z_t )
```

### Monte Carlo pricing
```
Price = e^{-rT} · mean(payoffs)
SE    = e^{-rT} · std(payoffs) / √N
95% CI: price ± 1.96 · SE
```

### Black–Scholes formulas
```
d1 = [ln(S0/K) + (r + 0.5σ²)T] / (σ√T)
d2 = d1 - σ√T
C  = S0·N(d1) − K·e^{-rT}·N(d2)
P  = C − S0 + K·e^{-rT}              (put-call parity)
```

### Antithetic variates
For each draw Z, also evaluate −Z. Average the paired payoffs before
discounting. Variance reduction: Var(antithetic) ≤ Var(plain MC).

### VaR / Expected Shortfall
```
VaR_α   = −quantile(P&L, 1−α)
ES_α    = −E[P&L | P&L ≤ −VaR_α]
```

---

## Results (S0=100, K=100, r=2%, σ=20%, T=1yr, 50k paths)

| Metric | Value |
|---|---|
| MC European call | 8.9262 ± 0.0620 |
| B–S European call | 8.9160 |
| Abs / Rel error | 0.0102 / 0.11% |
| B–S inside 95% CI | ✓ YES |
| Asian call (100 steps) | 5.1296 ± 0.0345 |
| Antithetic SE reduction | 46% (3.4× speedup) |
| Delta MC / B–S | 0.5872 / 0.5793 |
| 95% VaR (long call) | 9.11 |
| 99% VaR (long call) | 9.11 |

> **Note on VaR:** For a long call the maximum loss is bounded at the premium
> paid (option expires worthless). For an ATM option roughly 50% of paths
> expire worthless, so both the 95th and 99th percentile losses equal the
> premium — this is the correct mathematical result, not a bug.

---

## Output Figures

| File | Description |
|---|---|
| `fig0_dashboard.png` | 4-panel summary: convergence, SE comparison, paths, P&L |
| `fig1_convergence.png` | MC call price vs. N paths (log scale) with B–S line |
| `fig2_asian_paths.png` | Sample GBM paths for Asian option simulation |
| `fig3_antithetic.png` | Plain MC vs. antithetic: price & standard error bars |
| `fig4_pnl_var.png` | P&L histogram with 95%/99% VaR and ES lines |

---

## How to Run

### Dependencies

```bash
pip install numpy scipy matplotlib
```

Python 3.9+ recommended.

### Run the script

```bash
python monte_carlo_options.py
```

All figures are saved automatically to the working directory.

### Modify parameters

Edit the constants at the top of `monte_carlo_options.py`:

```python
S0      = 100.0    # Spot price
K       = 100.0    # Strike
r       = 0.02     # Risk-free rate (annual)
sigma   = 0.20     # Volatility (annual)
T       = 1.0      # Maturity (years)
N_PATHS = 50_000   # Simulation paths
N_STEPS = 100      # Time steps (path-dependent options)
SEED    = 42       # Random seed
```

---

## Project Structure

```
monte_carlo_options.py   # Main script (all 6 code sections)
README.md                # This file
fig0_dashboard.png       # Summary dashboard
fig1_convergence.png     # Convergence study
fig2_asian_paths.png     # Asian option paths
fig3_antithetic.png      # Variance reduction comparison
fig4_pnl_var.png         # Risk metrics
```

---

## Concepts Demonstrated

- **Vectorized NumPy simulation** — no Python loops over paths
- **Variance reduction** — antithetic variates with empirical speedup ratio
- **Numerical Greeks** — bump-and-revalue delta with same-seed noise cancellation
- **Convergence** — 1/√N Monte Carlo error visualized empirically
- **Risk management** — VaR and Expected Shortfall from simulated P&L

---

*Author: Monte Carlo Option Pricing Project · Python + NumPy + SciPy + Matplotlib*
