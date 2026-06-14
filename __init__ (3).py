"""
models/stochastic.py — Core stochastic models
  • Ornstein-Uhlenbeck (mean-reversion)
  • Hidden Markov Chain (regime detection)
  • Monte Carlo Black-Scholes (option pricing)
"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm
from dataclasses import dataclass


# ══════════════════════════════════════════════════════════════════════════════
# 1.  ORNSTEIN-UHLENBECK PROCESS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class OUResult:
    theta: float       # mean-reversion speed
    mu: float          # long-run mean
    sigma: float       # volatility
    paths: np.ndarray  # shape (n_paths, n_steps)
    half_life_days: float


def fit_ou(prices: np.ndarray) -> OUResult:
    """Calibrate OU parameters from observed prices using OLS."""
    log_p = np.log(prices)
    x, y  = log_p[:-1], log_p[1:]
    # OLS: y = a + b*x
    A = np.vstack([np.ones(len(x)), x]).T
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    dt      = 1 / 252
    theta   = -np.log(b) / dt if b > 0 else 0.01
    mu      = a / (1 - b)
    resid   = y - (a + b * x)
    sigma   = float(np.std(resid) / np.sqrt(dt))
    hl      = np.log(2) / theta * 252
    return OUResult(theta=round(theta, 4), mu=round(mu, 4),
                    sigma=round(sigma, 4), paths=np.array([]),
                    half_life_days=round(hl, 1))


def simulate_ou(result: OUResult, s0: float, n_paths: int = 200,
                n_steps: int = 60, dt: float = 1/252) -> np.ndarray:
    """Simulate OU paths (in log-price space, returned as price)."""
    rng   = np.random.default_rng(42)
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = np.log(s0)
    for t in range(n_steps):
        dW = rng.standard_normal(n_paths) * np.sqrt(dt)
        paths[:, t+1] = (paths[:, t]
                         + result.theta * (result.mu - paths[:, t]) * dt
                         + result.sigma * dW)
    return np.exp(paths)


# ══════════════════════════════════════════════════════════════════════════════
# 2.  HIDDEN MARKOV CHAIN — 2-regime detection
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class MarkovResult:
    regime_labels: np.ndarray   # 0 = low-vol, 1 = high-vol
    regime_mu: list[float]
    regime_sigma: list[float]
    transition_matrix: np.ndarray  # 2×2
    current_regime: int
    regime_name: str


def fit_markov(prices: np.ndarray, n_iter: int = 50) -> MarkovResult:
    """
    Baum-Welch-style 2-state HMM calibrated on log-returns.
    Simplified EM for self-contained use (no hmmlearn dependency).
    """
    returns = np.diff(np.log(prices))
    n       = len(returns)

    # Init: split by median absolute deviation
    mad    = np.median(np.abs(returns - np.median(returns)))
    labels = (np.abs(returns - np.median(returns)) > mad).astype(int)

    for _ in range(n_iter):
        mu_   = [returns[labels == k].mean() if (labels == k).any() else 0.0
                 for k in range(2)]
        sig_  = [returns[labels == k].std()  if (labels == k).any() else 0.01
                 for k in range(2)]
        # E-step: assign by likelihood
        ll = np.stack([norm.logpdf(returns, mu_[k], max(sig_[k], 1e-6))
                       for k in range(2)], axis=1)
        labels = np.argmax(ll, axis=1)

    # Transition matrix
    T = np.ones((2, 2))   # Laplace smoothing
    for i in range(n - 1):
        T[labels[i], labels[i+1]] += 1
    T = T / T.sum(axis=1, keepdims=True)

    mu_    = [float(returns[labels == k].mean()) if (labels == k).any() else 0.0
              for k in range(2)]
    sig_   = [float(returns[labels == k].std())  if (labels == k).any() else 0.01
              for k in range(2)]
    cur    = int(labels[-1])
    names  = ["BULL 📈", "BEAR / HIGH-VOL 📉"]

    return MarkovResult(
        regime_labels=labels, regime_mu=mu_, regime_sigma=sig_,
        transition_matrix=T, current_regime=cur, regime_name=names[cur]
    )


# ══════════════════════════════════════════════════════════════════════════════
# 3.  MONTE CARLO — Black-Scholes European option pricing
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class MCResult:
    option_type: str      # "call" | "put"
    S: float; K: float; T: float; r: float; sigma: float
    mc_price: float
    bs_price: float       # analytical Black-Scholes
    delta: float; gamma: float; vega: float; theta_greek: float
    std_error: float
    n_simulations: int
    pnl_distribution: np.ndarray   # final payoffs


def bs_analytical(S, K, T, r, sigma, option_type="call") -> tuple[float, dict]:
    if T <= 0:
        intrinsic = max(S - K, 0) if option_type == "call" else max(K - S, 0)
        return intrinsic, {}
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = float(norm.cdf(d1))
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = float(norm.cdf(d1) - 1)
    gamma = float(norm.pdf(d1) / (S * sigma * np.sqrt(T)))
    vega  = float(S * norm.pdf(d1) * np.sqrt(T) / 100)
    theta = float(-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                  - r * K * np.exp(-r * T) * norm.cdf(d2 if option_type=="call" else -d2)) / 365
    return float(price), {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def monte_carlo_option(S: float, K: float, T: float, r: float, sigma: float,
                       option_type: str = "call",
                       n_sim: int = 50_000) -> MCResult:
    rng   = np.random.default_rng(0)
    Z     = rng.standard_normal(n_sim)
    ST    = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    if option_type == "call":
        payoffs = np.maximum(ST - K, 0)
    else:
        payoffs = np.maximum(K - ST, 0)
    disc_payoffs = np.exp(-r * T) * payoffs
    mc_price     = float(disc_payoffs.mean())
    std_err      = float(disc_payoffs.std() / np.sqrt(n_sim))

    bs_price, greeks = bs_analytical(S, K, T, r, sigma, option_type)
    return MCResult(
        option_type=option_type, S=S, K=K, T=T, r=r, sigma=sigma,
        mc_price=round(mc_price, 4), bs_price=round(bs_price, 4),
        delta=round(greeks.get("delta", 0), 4),
        gamma=round(greeks.get("gamma", 6), 6),
        vega=round(greeks.get("vega", 4), 4),
        theta_greek=round(greeks.get("theta", 4), 4),
        std_error=round(std_err, 4),
        n_simulations=n_sim,
        pnl_distribution=disc_payoffs,
    )
