"""
Monte Carlo Option Pricing and Risk Analysis in Python
======================================================
Sections:
  1. Setup & Parameters
  2. Core MC Pricing – European Options
  3. Black–Scholes Analytic Pricing & Validation
  4. Path-Dependent Option – Asian Arithmetic-Average Call
  5. Extension – Antithetic Variates Variance Reduction
  6. Risk Metrics – VaR / Expected Shortfall
  7. README is in README.md
"""

import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 ── Setup & Parameters
# ─────────────────────────────────────────────────────────────────────────────

# Base parameters
S0    = 100.0   # Spot price
K     = 100.0   # Strike price (at-the-money)
r     = 0.02    # Risk-free rate (annual, continuously compounded)
sigma = 0.20    # Volatility (annual)
T     = 1.0     # Time to maturity (years)

# Simulation parameters
N_PATHS  = 50_000   # Number of Monte Carlo paths
N_STEPS  = 100      # Time steps for path-dependent options
SEED     = 42       # Global random seed for reproducibility

rng = np.random.default_rng(SEED)   # Modern NumPy RNG — pass to functions

print("=" * 60)
print("  Monte Carlo Option Pricing & Risk Analysis")
print("=" * 60)
print(f"\n  Parameters: S0={S0}, K={K}, r={r}, σ={sigma}, T={T}")
print(f"  Simulations: {N_PATHS:,} paths  |  Time steps: {N_STEPS}\n")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 ── Core Monte Carlo Pricing – European Options
# ─────────────────────────────────────────────────────────────────────────────

def mc_european_call(S0, K, r, sigma, T, n_paths, seed=None):
    """
    Price a European call option via Monte Carlo under GBM (one time step).

    Risk-neutral terminal stock price:
        S_T = S0 * exp((r - 0.5*sigma^2)*T + sigma*sqrt(T)*Z),  Z ~ N(0,1)

    Parameters
    ----------
    S0, K, r, sigma, T : float
        Standard option parameters.
    n_paths : int
        Number of simulated paths.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    price : float   Discounted mean payoff
    se    : float   Monte Carlo standard error (95% CI: price ± 1.96*se)
    ST    : ndarray Terminal stock prices (reusable for risk metrics)
    """
    rng = np.random.default_rng(seed)
    Z   = rng.standard_normal(n_paths)                        # Z ~ N(0,1)
    ST  = S0 * np.exp((r - 0.5 * sigma**2) * T               # GBM formula
                      + sigma * np.sqrt(T) * Z)
    payoffs = np.maximum(ST - K, 0.0)                         # Call payoff
    disc    = np.exp(-r * T)                                   # Discount factor
    price   = disc * payoffs.mean()
    se      = disc * payoffs.std(ddof=1) / np.sqrt(n_paths)
    return price, se, ST


def mc_european_put(S0, K, r, sigma, T, n_paths, seed=None):
    """
    Price a European put option via Monte Carlo under GBM (one time step).
    Mirrors mc_european_call with put payoff max(K - S_T, 0).
    """
    rng = np.random.default_rng(seed)
    Z   = rng.standard_normal(n_paths)
    ST  = S0 * np.exp((r - 0.5 * sigma**2) * T
                      + sigma * np.sqrt(T) * Z)
    payoffs = np.maximum(K - ST, 0.0)                         # Put payoff
    disc    = np.exp(-r * T)
    price   = disc * payoffs.mean()
    se      = disc * payoffs.std(ddof=1) / np.sqrt(n_paths)
    return price, se, ST


# ── Print Section 2 results
call_mc, call_se, ST_call = mc_european_call(S0, K, r, sigma, T, N_PATHS, SEED)
put_mc,  put_se,  ST_put  = mc_european_put (S0, K, r, sigma, T, N_PATHS, SEED)

print("─" * 60)
print("  SECTION 2 │ Monte Carlo – European Options")
print("─" * 60)
for label, price, se in [("Call", call_mc, call_se), ("Put", put_mc, put_se)]:
    lo, hi = price - 1.96 * se, price + 1.96 * se
    print(f"  {label:<4}  price = {price:.4f}  SE = {se:.4f}"
          f"  95% CI = [{lo:.4f}, {hi:.4f}]")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 ── Black–Scholes Analytic Pricing & Validation
# ─────────────────────────────────────────────────────────────────────────────

def bs_european_call(S0, K, r, sigma, T):
    """
    Black–Scholes closed-form price for a European call.
        d1 = [ln(S0/K) + (r + 0.5σ²)T] / (σ√T)
        d2 = d1 - σ√T
        C  = S0·N(d1) - K·e^{-rT}·N(d2)
    """
    d1  = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2  = d1 - sigma * np.sqrt(T)
    return S0 * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)


def bs_european_put(S0, K, r, sigma, T):
    """
    Black–Scholes closed-form price for a European put (via put-call parity).
        P = C - S0 + K·e^{-rT}
    """
    call = bs_european_call(S0, K, r, sigma, T)
    return call - S0 + K * np.exp(-r * T)


def bs_delta_call(S0, K, r, sigma, T):
    """Analytic Black–Scholes delta for a European call: N(d1)."""
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return stats.norm.cdf(d1)


call_bs = bs_european_call(S0, K, r, sigma, T)
put_bs  = bs_european_put (S0, K, r, sigma, T)

print("\n" + "─" * 60)
print("  SECTION 3 │ Black–Scholes Validation")
print("─" * 60)

for label, mc_p, mc_s, bs_p in [
        ("Call", call_mc, call_se, call_bs),
        ("Put",  put_mc,  put_se,  put_bs )]:
    abs_err = abs(mc_p - bs_p)
    rel_err = abs_err / bs_p * 100
    ci_lo, ci_hi = mc_p - 1.96 * mc_s, mc_p + 1.96 * mc_s
    inside = "✓ YES" if ci_lo <= bs_p <= ci_hi else "✗ NO"
    print(f"\n  {label}")
    print(f"    MC  price  = {mc_p:.4f}  (SE {mc_s:.4f})")
    print(f"    B–S price  = {bs_p:.4f}")
    print(f"    Abs error  = {abs_err:.4f}  |  Rel error = {rel_err:.3f}%")
    print(f"    BS inside MC 95% CI? {inside}")


# ── Convergence plot
path_grid = [500, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000]
mc_prices_conv, mc_se_conv = [], []

for n in path_grid:
    p, s, _ = mc_european_call(S0, K, r, sigma, T, n, seed=SEED)
    mc_prices_conv.append(p)
    mc_se_conv.append(s)

mc_prices_conv = np.array(mc_prices_conv)
mc_se_conv     = np.array(mc_se_conv)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.errorbar(path_grid, mc_prices_conv, yerr=1.96 * mc_se_conv,
            fmt="o-", color="#2563eb", ecolor="#93c5fd",
            elinewidth=1.5, capsize=4, label="MC price ± 1.96 SE")
ax.axhline(call_bs, color="#dc2626", linewidth=1.8,
           linestyle="--", label=f"Black–Scholes = {call_bs:.4f}")
ax.set_xscale("log")
ax.set_xlabel("Number of paths (log scale)", fontsize=11)
ax.set_ylabel("Call price", fontsize=11)
ax.set_title("Monte Carlo Convergence – European Call", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("./fig1_convergence.png", dpi=150)
plt.close()
print("\n  [✓] Saved fig1_convergence.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 ── Path-Dependent Option: Asian Arithmetic-Average Call
# ─────────────────────────────────────────────────────────────────────────────

def mc_asian_call(S0, K, r, sigma, T, n_paths, n_steps, seed=None):
    """
    Price an Asian arithmetic-average-price call option via Monte Carlo.

    The payoff is:  max( (1/n_steps) * Σ S_{t_i}  -  K,  0 )
    Paths are simulated with n_steps discrete GBM steps.

    Parameters
    ----------
    n_steps : int
        Number of monitoring dates (time discretization).

    Returns
    -------
    price : float   Discounted mean payoff
    se    : float   Standard error
    paths : ndarray Shape (n_paths, n_steps+1) — full price paths
    """
    rng = np.random.default_rng(seed)
    dt  = T / n_steps                                         # Step size

    # Draw all random shocks at once: shape (n_paths, n_steps)
    Z = rng.standard_normal((n_paths, n_steps))

    # GBM multiplicative increments
    increments = np.exp((r - 0.5 * sigma**2) * dt
                        + sigma * np.sqrt(dt) * Z)            # (n_paths, n_steps)

    # Build price paths: prepend S0, then cumprod gives S_{t1}, ..., S_{T}
    ones  = np.ones((n_paths, 1))
    paths = S0 * np.cumprod(np.hstack([ones, increments]), axis=1)
                                                               # (n_paths, n_steps+1)
    # Arithmetic average of prices on each path (exclude S0 at index 0)
    avg_price = paths[:, 1:].mean(axis=1)                    # (n_paths,)

    payoffs = np.maximum(avg_price - K, 0.0)
    disc    = np.exp(-r * T)
    price   = disc * payoffs.mean()
    se      = disc * payoffs.std(ddof=1) / np.sqrt(n_paths)
    return price, se, paths


asian_price, asian_se, asian_paths = mc_asian_call(
    S0, K, r, sigma, T, N_PATHS, N_STEPS, seed=SEED)
asian_ci_lo = asian_price - 1.96 * asian_se
asian_ci_hi = asian_price + 1.96 * asian_se

print("\n" + "─" * 60)
print("  SECTION 4 │ Path-Dependent – Asian Arithmetic-Average Call")
print("─" * 60)
print(f"  Asian call price = {asian_price:.4f}  SE = {asian_se:.4f}")
print(f"  95% CI = [{asian_ci_lo:.4f}, {asian_ci_hi:.4f}]")
print(f"  (European call BS = {call_bs:.4f}  → Asian discount reflects averaging)")

# ── Plot a sample of simulated paths
fig, ax = plt.subplots(figsize=(9, 4.5))
t_grid  = np.linspace(0, T, N_STEPS + 1)
n_show  = 200   # plot subset only

for i in range(n_show):
    ax.plot(t_grid, asian_paths[i], lw=0.35, alpha=0.4, color="#60a5fa")

# Highlight a few paths
for i in range(5):
    ax.plot(t_grid, asian_paths[i], lw=1.2, alpha=0.9)

ax.axhline(K, color="#dc2626", lw=1.5, linestyle="--", label=f"Strike K = {K}")
ax.set_xlabel("Time (years)", fontsize=11)
ax.set_ylabel("Stock price", fontsize=11)
ax.set_title(f"Asian Option – Sample GBM Paths ({n_show} shown)", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("./fig2_asian_paths.png", dpi=150)
plt.close()
print("  [✓] Saved fig2_asian_paths.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 ── Extension: Antithetic Variates Variance Reduction
# ─────────────────────────────────────────────────────────────────────────────

def mc_european_call_antithetic(S0, K, r, sigma, T, n_paths, seed=None):
    """
    European call price via Monte Carlo with antithetic variates.

    For each standard normal draw Z, we also use -Z.
    The average payoff of the (Z, -Z) pair reduces variance because
    the two terminal prices are negatively correlated.

    Returns
    -------
    price : float   Discounted mean payoff
    se    : float   Standard error (reduced vs. plain MC)
    """
    rng  = np.random.default_rng(seed)
    Z    = rng.standard_normal(n_paths)                       # Half the paths

    # Terminal prices for Z and -Z
    drift = (r - 0.5 * sigma**2) * T
    vol   = sigma * np.sqrt(T)
    ST_p  = S0 * np.exp(drift + vol *  Z)                    # "Positive" paths
    ST_m  = S0 * np.exp(drift + vol * -Z)                    # "Mirror" paths

    # Payoffs and pathwise average (variance reduction happens here)
    pay_p = np.maximum(ST_p - K, 0.0)
    pay_m = np.maximum(ST_m - K, 0.0)
    avg_payoffs = 0.5 * (pay_p + pay_m)                       # (n_paths,)

    disc  = np.exp(-r * T)
    price = disc * avg_payoffs.mean()
    se    = disc * avg_payoffs.std(ddof=1) / np.sqrt(n_paths)
    return price, se


call_av, call_av_se = mc_european_call_antithetic(
    S0, K, r, sigma, T, N_PATHS, seed=SEED)

# Reuse plain MC estimates from Section 2
variance_ratio  = (call_se / call_av_se) ** 2    # >1 means antithetic is better
effective_paths = N_PATHS * variance_ratio        # Equivalent plain-MC path count

print("\n" + "─" * 60)
print("  SECTION 5 │ Variance Reduction – Antithetic Variates")
print("─" * 60)
print(f"  Plain MC   price = {call_mc:.4f}  SE = {call_se:.5f}")
print(f"  Antithetic price = {call_av:.4f}  SE = {call_av_se:.5f}")
print(f"  SE reduction     = {(1 - call_av_se/call_se)*100:.1f}%")
print(f"  Variance ratio   = {variance_ratio:.2f}x  "
      f"(≈ equivalent to {int(effective_paths):,} plain-MC paths)")


# ── Comparison bar chart
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

labels   = ["Plain MC", "Antithetic"]
prices   = [call_mc, call_av]
ses      = [call_se, call_av_se]
colors   = ["#60a5fa", "#34d399"]

# Left: price with error bars
ax = axes[0]
bars = ax.bar(labels, prices, color=colors, width=0.4, zorder=3)
ax.errorbar(labels, prices, yerr=[1.96 * s for s in ses],
            fmt="none", ecolor="black", elinewidth=2, capsize=8, zorder=4)
ax.axhline(call_bs, color="#dc2626", lw=1.5, linestyle="--",
           label=f"B–S = {call_bs:.4f}")
ax.set_title("Call Price + 95% CI", fontsize=12, fontweight="bold")
ax.set_ylabel("Price")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(call_bs * 0.97, call_bs * 1.03)

# Right: standard error
ax = axes[1]
ax.bar(labels, ses, color=colors, width=0.4, zorder=3)
for i, (label, se) in enumerate(zip(labels, ses)):
    ax.text(i, se + 0.00005, f"{se:.5f}", ha="center", va="bottom", fontsize=10)
ax.set_title("Monte Carlo Standard Error", fontsize=12, fontweight="bold")
ax.set_ylabel("Standard error")
ax.grid(axis="y", alpha=0.3)

plt.suptitle("Antithetic Variates – Variance Reduction", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("./fig3_antithetic.png", dpi=150)
plt.close()
print("  [✓] Saved fig3_antithetic.png")


# ── Delta via bump-and-revalue (bonus: both Greeks shown)
h = 0.01 * S0   # Bump size (1% of spot)

# Use the SAME seed so noise largely cancels
price_up, _, _ = mc_european_call(S0 + h, K, r, sigma, T, N_PATHS, seed=SEED)
price_0,  _, _ = mc_european_call(S0,     K, r, sigma, T, N_PATHS, seed=SEED)
delta_mc       = (price_up - price_0) / h
delta_bs       = bs_delta_call(S0, K, r, sigma, T)

print(f"\n  Delta (bump & revalue, h={h:.2f}): {delta_mc:.4f}")
print(f"  Delta (Black–Scholes analytic)  : {delta_bs:.4f}")
print(f"  Error: {abs(delta_mc - delta_bs):.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 ── Risk Metrics: VaR and Expected Shortfall
# ─────────────────────────────────────────────────────────────────────────────

def compute_risk_metrics(pnl, confidence_levels=(0.95, 0.99)):
    """
    Compute empirical VaR and Expected Shortfall from a P&L array.

    VaR_α   = −quantile(P&L, 1−α)   [loss convention: positive = loss]
    ES_α    = −mean of P&L below −VaR_α
    """
    results = {}
    for cl in confidence_levels:
        var    = -np.quantile(pnl, 1 - cl)   # loss is positive
        es_arr = pnl[pnl <= -var]
        es     = -es_arr.mean() if len(es_arr) > 0 else var
        results[cl] = {"VaR": var, "ES": es}
    return results


# Simulate P&L for a long call position
# Today: pay the MC call price. At maturity: receive max(S_T - K, 0)
# P&L (undiscounted for simplicity, as of maturity)
pnl_call = np.maximum(ST_call - K, 0.0) - call_mc * np.exp(r * T)

metrics = compute_risk_metrics(pnl_call)

print("\n" + "─" * 60)
print("  SECTION 6 │ Risk Metrics – VaR & Expected Shortfall (Long Call)")
print("─" * 60)
print(f"  P&L  mean  = {pnl_call.mean():.4f}   std = {pnl_call.std():.4f}")
for cl, m in metrics.items():
    print(f"  {int(cl*100)}%  VaR = {m['VaR']:.4f}   ES = {m['ES']:.4f}")

# ── P&L histogram with VaR lines
fig, ax = plt.subplots(figsize=(9, 4.5))

ax.hist(pnl_call, bins=80, color="#60a5fa", edgecolor="white",
        linewidth=0.3, alpha=0.85, density=True, label="P&L distribution")

colors_risk = {"95%": "#f97316", "99%": "#dc2626"}
for cl, m in metrics.items():
    label_pct = f"{int(cl*100)}%"
    ax.axvline(-m["VaR"], color=colors_risk[label_pct], lw=2,
               linestyle="--", label=f"VaR {label_pct} = {m['VaR']:.2f}")
    ax.axvline(-m["ES"], color=colors_risk[label_pct], lw=1.5,
               linestyle=":", label=f"ES  {label_pct} = {m['ES']:.2f}")

ax.axvline(0, color="black", lw=1, linestyle="-", alpha=0.5)
ax.set_xlabel("P&L at maturity", fontsize=11)
ax.set_ylabel("Density", fontsize=11)
ax.set_title("P&L Distribution – Long Call Position", fontsize=13, fontweight="bold")
ax.legend(fontsize=9, loc="upper right")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("./fig4_pnl_var.png", dpi=150)
plt.close()
print("  [✓] Saved fig4_pnl_var.png")


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(14, 10))
fig.suptitle("Monte Carlo Option Pricing — Summary Dashboard",
             fontsize=15, fontweight="bold", y=0.98)

gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

# ── Panel 1: Convergence
ax1 = fig.add_subplot(gs[0, :2])
ax1.errorbar(path_grid, mc_prices_conv, yerr=1.96 * mc_se_conv,
             fmt="o-", color="#2563eb", ecolor="#93c5fd",
             elinewidth=1.2, capsize=3, label="MC price ± 1.96 SE")
ax1.axhline(call_bs, color="#dc2626", lw=1.5, linestyle="--",
            label=f"B–S = {call_bs:.3f}")
ax1.set_xscale("log")
ax1.set_xlabel("Paths", fontsize=9); ax1.set_ylabel("Call price", fontsize=9)
ax1.set_title("Convergence", fontsize=11, fontweight="bold")
ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

# ── Panel 2: Antithetic SE comparison
ax2 = fig.add_subplot(gs[0, 2])
ax2.bar(["Plain MC", "Antithetic"], ses, color=["#60a5fa", "#34d399"], width=0.5)
ax2.set_title("SE Comparison", fontsize=11, fontweight="bold")
ax2.set_ylabel("Standard error", fontsize=9)
ax2.grid(axis="y", alpha=0.3)

# ── Panel 3: Sample Asian paths
ax3 = fig.add_subplot(gs[1, :2])
for i in range(150):
    ax3.plot(t_grid, asian_paths[i], lw=0.3, alpha=0.35, color="#60a5fa")
ax3.axhline(K, color="#dc2626", lw=1.3, linestyle="--", label="Strike K")
ax3.set_xlabel("Time (years)", fontsize=9); ax3.set_ylabel("Price", fontsize=9)
ax3.set_title(f"Asian Option Paths  (MC price = {asian_price:.3f})",
              fontsize=11, fontweight="bold")
ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3)

# ── Panel 4: P&L histogram
ax4 = fig.add_subplot(gs[1, 2])
ax4.hist(pnl_call, bins=60, color="#60a5fa", edgecolor="white",
         linewidth=0.2, alpha=0.85, density=True)
for cl, m in metrics.items():
    label_pct = f"{int(cl*100)}%"
    ax4.axvline(-m["VaR"], color=colors_risk[label_pct], lw=1.5,
                linestyle="--", label=f"VaR {label_pct}")
ax4.set_xlabel("P&L", fontsize=9); ax4.set_ylabel("Density", fontsize=9)
ax4.set_title("P&L Dist. – Long Call", fontsize=11, fontweight="bold")
ax4.legend(fontsize=7); ax4.grid(True, alpha=0.3)

plt.savefig("./fig0_dashboard.png", dpi=150)
plt.close()
print("\n  [✓] Saved fig0_dashboard.png")

print("\n" + "=" * 60)
print("  All sections complete. Outputs saved to ./")
print("=" * 60)
