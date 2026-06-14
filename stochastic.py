# ⬡ QuantTerminal

**Bloomberg-style quantitative finance terminal** running entirely in your Python terminal.

Live market data · Stochastic models · ASCII analytics

---

## Features

| Module | Description |
|---|---|
| **Market Overview** | Live prices for equities, crypto, and interest rates with sparklines |
| **Price Chart** | Full ASCII OHLC chart for any ticker, any period |
| **Ornstein-Uhlenbeck** | Calibrates mean-reversion speed (θ), long-run mean (μ), volatility (σ) and simulates forward paths |
| **Markov Regime Detection** | 2-state Hidden Markov Chain to identify Bull/Bear regimes and transition probabilities |
| **Monte Carlo Pricing** | Black-Scholes Monte Carlo with Delta, Gamma, Vega, Theta and P&L histogram |

---

## Installation

```bash
git clone https://github.com/<your-username>/quant-terminal.git
cd quant-terminal
pip install -r requirements.txt
python main.py
```

Python ≥ 3.10 required.

---

## Usage

Launch and navigate with keyboard commands:

```
▶ COMMAND: 1   → Market Overview
▶ COMMAND: 2   → Price Chart (enter ticker interactively)
▶ COMMAND: 3   → Ornstein-Uhlenbeck
▶ COMMAND: 4   → Markov Regime Detection
▶ COMMAND: 5   → Monte Carlo Option Pricing
▶ COMMAND: Q   → Quit
```

Data is fetched live from Yahoo Finance via `yfinance`. If an API call fails, the terminal falls back to synthetic stub data so the models always run.

---

## Project Structure

```
quant-terminal/
├── main.py               # Entry point
├── requirements.txt
├── data/
│   └── fetcher.py        # yfinance wrappers + stubs
├── models/
│   └── stochastic.py     # OU, Markov, Monte Carlo
├── utils/
│   └── charts.py         # ASCII sparklines, price charts, histograms
├── core/
│   └── views.py          # Screen renderers
└── ui/
    └── terminal.py       # Interactive menu loop (Rich)
```

---

## Dependencies

- [`rich`](https://github.com/Textualize/rich) — terminal rendering
- [`yfinance`](https://github.com/ranaroussi/yfinance) — market data
- `numpy`, `scipy`, `pandas` — numerical computation

---

## Mathematical Models

### Ornstein-Uhlenbeck
```
dX_t = θ(μ − X_t)dt + σ dW_t
```
Calibrated via OLS on log-prices. Half-life = ln(2)/θ.

### 2-State Hidden Markov Chain
EM algorithm (simplified Baum-Welch) on log-returns. States: Low-vol (Bull) / High-vol (Bear).

### Monte Carlo Black-Scholes
```
S_T = S_0 · exp((r − ½σ²)T + σ√T · Z),  Z ~ N(0,1)
```
Price = E[e^{-rT} · Payoff], Greeks via analytical Black-Scholes.

---

## License

MIT
