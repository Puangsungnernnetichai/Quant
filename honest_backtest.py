"""
honest_backtest.py
==================
A backtesting framework built to be HONEST, not pretty.
Its job is to catch fake edges, not manufacture nice equity curves.

Design principles (why each matters):
  - No look-ahead: signals on bar t are executed on bar t+1 (positions shifted).
    Skipping this is the #1 way retail backtests lie.
  - Realistic costs: commission + slippage applied on every position CHANGE.
    Most "profitable" HF strategies die here.
  - Benchmark: always compared vs Buy & Hold. Beating cash is easy; beating
    the asset itself is the real bar.
  - Train/Test split: parameters are only ever chosen on TRAIN; TEST is untouched
    out-of-sample truth.
  - Multiple-testing awareness: printed warning that picking the best of N
    strategies inflates its apparent Sharpe.

Data:
  - Real use  : install ccxt locally -> fetch Binance OHLCV (free, 2017+).
  - This demo : synthetic GBM data so you can verify the engine runs correctly.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass

RNG = np.random.default_rng(42)

# ----------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------
def load_binance_ohlcv(symbol="BTC/USDT", timeframe="1d", since="2018-01-01"):
    """
    Real data loader. Run LOCALLY (needs internet + `pip install ccxt`).
    Container here can't reach Binance, so this is here for you to use.
    """
    import ccxt, time
    ex = ccxt.binance()
    since_ms = ex.parse8601(f"{since}T00:00:00Z")
    rows = []
    while True:
        batch = ex.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=1000)
        if not batch:
            break
        rows += batch
        since_ms = batch[-1][0] + 1
        if len(batch) < 1000:
            break
        time.sleep(ex.rateLimit / 1000)
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms")
    return df.set_index("ts")


def synthetic_ohlcv(n=2000, mu=0.0004, sigma=0.03, start=20000.0):
    """Geometric Brownian Motion OHLCV to sanity-check the engine offline."""
    rets = RNG.normal(mu, sigma, n)
    close = start * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(RNG.normal(0, sigma / 2, n)))
    low = close * (1 - np.abs(RNG.normal(0, sigma / 2, n)))
    open_ = np.concatenate([[start], close[:-1]])
    vol = RNG.uniform(1e3, 1e4, n)
    idx = pd.date_range("2018-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


# ----------------------------------------------------------------------
# 2. STRATEGIES  ->  each returns a target position series in {-1,0,1}
#    Signals are computed on info available UP TO AND INCLUDING bar t.
#    The backtester shifts them by 1, so no look-ahead here.
# ----------------------------------------------------------------------
def s_buy_hold(df):
    return pd.Series(1, index=df.index)

def s_ma_cross(df, fast=20, slow=100):
    f = df["close"].rolling(fast).mean()
    s = df["close"].rolling(slow).mean()
    return (f > s).astype(int)  # long-only trend

def s_donchian(df, n=55):
    hi = df["high"].rolling(n).max().shift(1)
    lo = df["low"].rolling(n).min().shift(1)
    pos = pd.Series(np.nan, index=df.index)
    pos[df["close"] > hi] = 1
    pos[df["close"] < lo] = 0
    return pos.ffill().fillna(0)

def s_rsi_meanrev(df, n=14, lo=30, hi=70):
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    pos = pd.Series(np.nan, index=df.index)
    pos[rsi < lo] = 1     # oversold -> long
    pos[rsi > hi] = 0     # exit when not oversold
    return pos.ffill().fillna(0)

def s_bollinger_meanrev(df, n=20, k=2.0):
    ma = df["close"].rolling(n).mean()
    sd = df["close"].rolling(n).std()
    pos = pd.Series(np.nan, index=df.index)
    pos[df["close"] < ma - k * sd] = 1
    pos[df["close"] > ma] = 0
    return pos.ffill().fillna(0)

def s_smc_lite(df, sweep_n=20, fvg_gap=0.0):
    """
    Deliberately SIMPLIFIED 'SMC' idea, stated honestly:
      - Liquidity sweep: price takes out prior 'sweep_n' low then closes back above it
      - Bullish FVG confirmation: current low > high two bars ago (a gap up)
    This is NOT the full ICT ritual. It is a testable proxy so we can ask the
    real question: does the concept survive out-of-sample + costs?
    """
    prior_low = df["low"].rolling(sweep_n).min().shift(1)
    swept = (df["low"] < prior_low) & (df["close"] > prior_low)
    bull_fvg = df["low"] > df["high"].shift(2) * (1 + fvg_gap)
    entry = swept & bull_fvg
    pos = pd.Series(np.nan, index=df.index)
    pos[entry] = 1
    # exit after 10 bars via a simple time stop
    pos = pos.ffill(limit=10).fillna(0)
    return pos


STRATEGIES = {
    "Buy&Hold":        s_buy_hold,
    "MA_Cross":        s_ma_cross,
    "Donchian_BO":     s_donchian,
    "RSI_MeanRev":     s_rsi_meanrev,
    "Bollinger_MR":    s_bollinger_meanrev,
    "SMC_Lite":        s_smc_lite,
}


# ----------------------------------------------------------------------
# 3. BACKTESTER (vectorised, no look-ahead, realistic costs)
# ----------------------------------------------------------------------
@dataclass
class Costs:
    commission: float = 0.0004   # 0.04% taker per side (Binance futures-ish)
    slippage:   float = 0.0005   # 0.05% assumed slippage per position change
    ann_factor: int   = 365      # crypto trades every day

def backtest(df, position, costs=Costs()):
    px_ret = df["close"].pct_change().fillna(0)
    # CRITICAL: act on yesterday's signal -> shift(1) kills look-ahead
    pos = position.shift(1).fillna(0)
    gross = pos * px_ret
    # cost charged whenever position size changes
    turn = pos.diff().abs().fillna(pos.abs())
    cost = turn * (costs.commission + costs.slippage)
    net = gross - cost
    equity = (1 + net).cumprod()
    return pd.DataFrame({"pos": pos, "net_ret": net, "equity": equity,
                         "turnover": turn})

def metrics(bt, costs=Costs()):
    r = bt["net_ret"]
    eq = bt["equity"]
    n = len(r)
    if n == 0 or eq.iloc[-1] <= 0:
        return {}
    cagr = eq.iloc[-1] ** (costs.ann_factor / n) - 1
    vol = r.std() * np.sqrt(costs.ann_factor)
    sharpe = (r.mean() * costs.ann_factor) / (r.std() * np.sqrt(costs.ann_factor)) if r.std() > 0 else 0
    downside = r[r < 0].std() * np.sqrt(costs.ann_factor)
    sortino = (r.mean() * costs.ann_factor) / downside if downside > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    trades = int((bt["turnover"] > 0).sum())
    wins = (r[bt["pos"] != 0] > 0).mean() if (bt["pos"] != 0).any() else 0
    gp = r[r > 0].sum(); gl = -r[r < 0].sum()
    pf = gp / gl if gl > 0 else np.inf
    exposure = (bt["pos"] != 0).mean()
    return {"CAGR": cagr, "Sharpe": sharpe, "Sortino": sortino,
            "MaxDD": dd, "PF": pf, "WinRate": wins,
            "Trades": trades, "Exposure": exposure}


# ----------------------------------------------------------------------
# 4. TRAIN / TEST EVALUATION
# ----------------------------------------------------------------------
def evaluate_all(df, split=0.6):
    cut = int(len(df) * split)
    train, test = df.iloc[:cut], df.iloc[cut:]
    rows = []
    for name, fn in STRATEGIES.items():
        for label, d in (("TRAIN", train), ("TEST", test)):
            pos = fn(d)
            m = metrics(backtest(d, pos), )
            m.update({"Strategy": name, "Set": label})
            rows.append(m)
    res = pd.DataFrame(rows).set_index(["Strategy", "Set"])
    return res[["CAGR", "Sharpe", "Sortino", "MaxDD", "PF", "WinRate",
                "Trades", "Exposure"]]


if __name__ == "__main__":
    print("=" * 70)
    print("HONEST BACKTEST — synthetic data demo (verifies engine correctness)")
    print("Replace synthetic_ohlcv() with load_binance_ohlcv() locally.")
    print("=" * 70)
    df = synthetic_ohlcv(n=2500)
    res = evaluate_all(df)
    pd.set_option("display.width", 120, "display.float_format", lambda x: f"{x:,.3f}")
    print(res)
    print("\nNOTE: synthetic GBM has NO real edge by construction.")
    print("Any strategy 'beating' Buy&Hold on TEST here is pure noise —")
    print("which is exactly the false-positive trap this tool is built to expose.")
    print("\nMultiple-testing warning: we tested",
          len(STRATEGIES), "strategies. The best TEST Sharpe is upward-biased;")
    print("discount it, and demand the edge repeat on a 2nd asset before trusting it.")
