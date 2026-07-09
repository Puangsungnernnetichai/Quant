# Honest Backtest

A backtesting engine and validation pipeline built to answer one question honestly:
**does any of these six trading strategies actually beat Buy & Hold on BTC/USDT — or is the apparent edge just noise?**

It is not a strategy that makes money. It is a tool designed to catch the specific ways
retail backtests lie to their authors, applied to itself, with the result reported
regardless of whether it's flattering.

## The problem

Most backtests that "beat the market" are wrong in one of four common ways:

1. **Look-ahead bias** — the signal on bar `t` is (accidentally) executed at the price
   of bar `t`, instead of `t+1`. Trivially profitable, and trivially fake.
2. **Unrealistic costs** — zero or near-zero commission/slippage assumptions make
   high-turnover strategies look viable when they aren't.
3. **Parameter tuning against the test set** — if you peek at out-of-sample results
   while choosing parameters, the test set silently becomes a training set.
4. **Uncorrected multiple testing** — test 6 strategies, report the best one's Sharpe
   ratio as if it were the only one you tried. It wasn't.

This project's engine ([honest_backtest.py](honest_backtest.py)) is built specifically to make all
four of these mistakes structurally difficult, and its validation pipeline is built
to actively hunt for the failure signatures they leave behind.

## Methodology

| Stage | What it does |
|---|---|
| **Backtester** | Vectorised, `position.shift(1)` enforces execution one bar after the signal; 0.04% commission + 0.05% slippage charged on every position change |
| **Strategies** | Buy&Hold (benchmark), MA Cross, Donchian Breakout, RSI Mean-Reversion, Bollinger Mean-Reversion, and a simplified "SMC" liquidity-sweep + FVG concept |
| **Train/Test split** | 60/40, parameters chosen on TRAIN only, TEST touched once |
| **Walk-forward** | 30 rolling windows (365-day train → 90-day test, sliding 90 days), parameters re-optimized on each TRAIN window via grid search, all 30 TEST segments stitched into one continuous out-of-sample curve |
| **Statistical validation** | Monte Carlo permutation test (1,000 shuffles), Bonferroni correction for testing 6 strategies, Deflated Sharpe Ratio (Bailey & López de Prado, 2014), cost-sensitivity sweep, split-sensitivity sweep |

Data: real BTC/USDT daily OHLCV pulled live from Binance via `ccxt`, 2018-01-01 to
2026-07-09 (3,112 bars). No synthetic data is used in any reported result — if the
Binance connection fails, the script stops and reports the error instead of
silently falling back to synthetic prices.

## Results

### Single train/test split (TEST set)

| Strategy | CAGR | Sharpe | MaxDD | Trades |
|---|---|---|---|---|
| **Buy&Hold** | **0.363** | **0.894** | -0.530 | 1 |
| MA_Cross | 0.173 | 0.649 | -0.403 | 18 |
| Bollinger_MR | 0.129 | 0.614 | -0.382 | 44 |
| Donchian_BO | 0.088 | 0.424 | -0.421 | 14 |
| RSI_MeanRev | 0.078 | 0.391 | -0.469 | 29 |
| SMC_Lite | 0.000 | 0.000 | 0.000 | 0 |

No strategy beats Buy & Hold. Donchian_BO and MA_Cross also trade fewer than 30
times, which is too few to trust the Sharpe estimate on its own.

### Walk-forward (30 windows, stitched out-of-sample)

| Strategy | CAGR | Sharpe | MaxDD | Win/Loss windows |
|---|---|---|---|---|
| **Buy&Hold** | **0.553** | **1.025** | -0.774 | 19 / 11 |
| Donchian_BO | 0.168 | 0.639 | -0.403 | 10 / 20 |
| MA_Cross | 0.074 | 0.431 | -0.401 | 6 / 24 |
| Bollinger_MR | -0.046 | 0.010 | -0.534 | 13 / 17 |
| RSI_MeanRev | -0.091 | -0.167 | -0.548 | 4 / 26 |
| SMC_Lite | 0.000 | 0.000 | 0.000 | 0 / 30 |

Still no strategy beats Buy & Hold. More importantly: **the "best" parameters for
every tunable strategy used its entire search grid across just 30 re-optimizations**
(e.g. MA_Cross used all 9 of its 9 possible parameter combinations). There is no
stable "true" parameter — it moves depending on which 365-day window it was fit on,
which is itself evidence that the in-sample fit is finding noise, not signal.

### Statistical validation (best candidate: MA_Cross, highest non-benchmark TEST Sharpe)

| Test | Result | Verdict |
|---|---|---|
| Permutation test (1,000 shuffles) | real Sharpe 0.649 vs. permuted mean 0.609 ± 0.357 → **p = 0.446** | not significant |
| Bonferroni correction (N=6 strategies) | p × 6 = **1.000** | not significant |
| Deflated Sharpe Ratio | raw daily Sharpe 0.034, expected max under null 0.021 → **DSR = 0.683** | below the 0.95 threshold |
| Cost sensitivity (0.09% → 0.15% → 0.25%) | Sharpe 0.649 → 0.639 → 0.623 | doesn't fail on cost, but irrelevant given the above |
| Split sensitivity (split = 0.5 / 0.6 / 0.7) | Sharpe **0.720 / 0.649 / -0.083** | **sign flips** — classic fit-noise signature |

**Verdict: not enough evidence of an edge.** The one strategy that looked best on a
single train/test split fails a permutation test, fails multiple-testing correction,
fails the Deflated Sharpe Ratio threshold, and flips sign when the split point moves
by 10 percentage points. Every check points the same direction.

## What I learned

The interesting result of this project isn't a number — it's that **"no edge found"
survived four independent attempts to falsify it**, and that matters more than a
single backtest with a good-looking Sharpe ratio ever would. Specifically:

- A backtest that only reports one train/test split can't distinguish a real edge
  from a lucky split. Walk-forward and split-sensitivity exist to expose that.
- Testing multiple strategies and reporting the best one is a form of
  p-hacking unless it's corrected for (Bonferroni, Deflated Sharpe Ratio). The
  "best" Sharpe here (0.649) looked reasonable in isolation and evaporated once
  the search was accounted for.
- Parameter instability (using an entire grid across 30 windows) is a visible,
  checkable symptom of overfitting — you don't need to wait for live trading to
  find out a parameter was curve-fit.
- Reporting a negative result honestly, with the same rigor as a positive one,
  is the actual point of building a "backtest" at all. A tool that only ever
  finds edges isn't validating anything — it's just confirming what you wanted
  to see.

## Limitations / future work

- **Single asset.** Everything here was run on BTC/USDT only. A genuine next step
  would be cross-asset validation (ETH/USDT, other majors) — if a strategy's
  in-sample "edge" doesn't reappear on a second, independent asset, that's further
  confirmation it was noise. This was not run in the current version and the
  results above should not be read as if it had been.
- Strategies are intentionally simple (single-indicator rules); no portfolio-level
  or multi-timeframe logic is tested.
- The "SMC" strategy is a deliberately simplified proxy for a liquidity-sweep + FVG
  idea, not a faithful implementation of any specific trading methodology.

## Running it

```bash
py -m pip install ccxt pandas numpy matplotlib
py honest_backtest.py
```

Requires a live connection to Binance's public API (no API key needed). If the
connection fails, the script raises an error rather than substituting synthetic
data.

## Repo structure

```
honest_backtest.py   # data loading, strategies, backtester, walk-forward, statistical validation
CLAUDE.md             # the rules this project is not allowed to break (no look-ahead,
                       #  no cost-shaving, no test-set peeking, no hiding losing strategies)
```
