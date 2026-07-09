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
from statistics import NormalDist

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


# ----------------------------------------------------------------------
# 5. WALK-FORWARD VALIDATION (rolling train/test re-optimization)
#    - Parameters are chosen ONLY on the train segment (grid search,
#      picks the highest train Sharpe). The test segment is never used
#      for selection, only for measurement, so this respects the
#      "TEST is out-of-sample truth" rule at every single window.
#    - All test segments are stitched into one continuous OOS equity
#      curve and compared against Buy&Hold treated the same way.
#    - Boundary caveat: since each window is backtested as an isolated
#      slice, pos.shift(1) has no "yesterday" at the start of a window,
#      so the FIRST bar of every test window is forced flat. With
#      test_days=90 that's ~1 lost day per 90 (~1%), applied identically
#      to every strategy including Buy&Hold, so it doesn't bias the
#      strategies relative to each other -- but it does mean the
#      absolute numbers here are not directly comparable to evaluate_all().
# ----------------------------------------------------------------------
PARAM_GRIDS = {
    "Buy&Hold":     [{}],
    "MA_Cross":     [{"fast": f, "slow": s} for f in (10, 20, 30) for s in (50, 100, 150) if f < s],
    "Donchian_BO":  [{"n": n} for n in (20, 35, 55, 80)],
    "RSI_MeanRev":  [{"n": n, "lo": lo, "hi": hi} for n in (10, 14, 21) for lo, hi in ((20, 80), (25, 75), (30, 70))],
    "Bollinger_MR": [{"n": n, "k": k} for n in (10, 20, 30) for k in (1.5, 2.0, 2.5)],
    "SMC_Lite":     [{"sweep_n": sn, "fvg_gap": fg} for sn in (10, 20, 30, 40) for fg in (0.0, 0.001, 0.002)],
}

def _best_train_params(fn, train, grid):
    """Grid search on TRAIN only, ranked by TRAIN Sharpe. Never sees TEST."""
    best_params, best_sharpe = grid[0], -np.inf
    for params in grid:
        m = metrics(backtest(train, fn(train, **params)))
        sharpe = m.get("Sharpe", -np.inf) if m else -np.inf
        if sharpe > best_sharpe:
            best_sharpe, best_params = sharpe, params
    return best_params

def walk_forward(df, train_days=365, test_days=90):
    n = len(df)
    windows = []
    start = 0
    while start + train_days + test_days <= n:
        windows.append((df.iloc[start:start + train_days],
                         df.iloc[start + train_days:start + train_days + test_days]))
        start += test_days
    if not windows:
        raise ValueError("Not enough data for a single walk-forward window "
                          f"(need {train_days + test_days} bars, have {n})")

    out = {}
    for name, fn in STRATEGIES.items():
        grid = PARAM_GRIDS[name]
        records, oos_frames = [], []
        for train, test in windows:
            params = _best_train_params(fn, train, grid) if len(grid) > 1 else grid[0]
            bt_test = backtest(test, fn(test, **params))
            records.append({
                "test_start": test.index[0], "test_end": test.index[-1],
                "params": params,
                "test_ret": bt_test["net_ret"].sum(),
                "trades": int((bt_test["turnover"] > 0).sum()),
            })
            oos_frames.append(bt_test)
        combined = pd.concat(oos_frames)[["pos", "net_ret", "turnover"]]
        combined["equity"] = (1 + combined["net_ret"]).cumprod()
        out[name] = {"windows": records, "combined": combined, "metrics": metrics(combined)}
    return out


def print_walk_forward_report(wf):
    n_windows = len(next(iter(wf.values()))["windows"])
    print("\n" + "=" * 70)
    print(f"WALK-FORWARD  ({n_windows} windows: params tuned on TRAIN only, ")
    print("measured on the following TEST, all TEST segments stitched into one OOS curve)")
    print("=" * 70)

    rows = []
    for name, res in wf.items():
        m = res["metrics"]
        rows.append({"Strategy": name, **{k: m.get(k) for k in
                     ["CAGR", "Sharpe", "MaxDD", "PF", "WinRate", "Trades"]}})
    summary = pd.DataFrame(rows).set_index("Strategy")
    pd.set_option("display.width", 160, "display.float_format", lambda x: f"{x:,.3f}")
    print("\n-- Combined out-of-sample metrics (stitched across all windows) --")
    print(summary)

    print("\n-- Parameter stability across windows --")
    from collections import Counter
    for name, res in wf.items():
        grid = PARAM_GRIDS[name]
        if len(grid) == 1:
            print(f"{name}: no tunable parameters")
            continue
        chosen = [tuple(w["params"].values()) for w in res["windows"]]
        counts = Counter(chosen)
        distinct, grid_size = len(counts), len(grid)
        mode_params, mode_n = counts.most_common(1)[0]
        mode_share = mode_n / len(chosen)
        coverage = distinct / grid_size
        flag = "UNSTABLE -> overfitting signature" if coverage > 0.5 or mode_share < 0.4 else "relatively stable"
        print(f"{name}: {distinct}/{grid_size} of the FULL grid selected at least once "
              f"across {len(chosen)} windows -> {flag}")
        print(f"  most frequent: {mode_params} won {mode_n}/{len(chosen)} windows ({mode_share:.0%})")
        print(f"  sequence: {chosen}")

    print("\n-- Win/loss windows (sign of each window's OOS test-segment return) --")
    for name, res in wf.items():
        rets = [w["test_ret"] for w in res["windows"]]
        wins = sum(1 for r in rets if r > 0)
        losses = len(rets) - wins
        print(f"{name}: {wins} win / {losses} loss  (of {len(rets)} windows)")


# ----------------------------------------------------------------------
# 6. STATISTICAL VALIDATION
#    Is the best TEST result distinguishable from chance, once we account
#    for having searched across 6 strategies? Four independent checks:
#      (a) Monte Carlo permutation test on TEST returns
#      (b) Bonferroni correction + Deflated Sharpe Ratio (Bailey & Lopez
#          de Prado, 2014) for the multiple-strategy search
#      (c) cost sensitivity (does the edge survive realistic cost creep?)
#      (d) split sensitivity (does the ranking survive nearby split points?)
# ----------------------------------------------------------------------
def pick_best_strategy(res, exclude=("Buy&Hold",)):
    """Highest TEST Sharpe among strategies actually competing for an edge
    (Buy&Hold is the benchmark, not a candidate being data-mined)."""
    test_rows = res.xs("TEST", level="Set").drop(index=list(exclude), errors="ignore")
    return test_rows["Sharpe"].idxmax()

def _synthesize_ohlc(rets, start_close, index, ref_df):
    """Rebuild an OHLC frame from a (possibly shuffled) return series.
    High/low wicks are reattached using the REAL data's average relative
    wick size, purely so strategies that read high/low (Donchian, SMC_Lite)
    remain computable -- this is an approximation, not real wick data."""
    close = np.empty(len(index))
    close[0] = start_close
    close[1:] = start_close * np.cumprod(1 + rets)
    up_wick = max((ref_df["high"] / ref_df["close"] - 1).mean(), 0.0)
    down_wick = max((1 - ref_df["low"] / ref_df["close"]).mean(), 0.0)
    open_ = np.concatenate([[start_close], close[:-1]])
    return pd.DataFrame({"open": open_, "high": close * (1 + up_wick),
                          "low": close * (1 - down_wick), "close": close}, index=index)

def permutation_test(df, strategy_name, n_perm=1000, split=0.6, seed=123):
    cut = int(len(df) * split)
    test = df.iloc[cut:]
    fn = STRATEGIES[strategy_name]

    real_bt = backtest(test, fn(test))
    real_sharpe = metrics(real_bt).get("Sharpe", 0.0)

    rets = test["close"].pct_change().dropna().to_numpy()
    rng = np.random.default_rng(seed)
    perm_sharpes = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = rng.permutation(rets)
        synth = _synthesize_ohlc(shuffled, test["close"].iloc[0], test.index, test)
        m = metrics(backtest(synth, fn(synth)))
        perm_sharpes[i] = m.get("Sharpe", 0.0) if m else 0.0

    p_value = float((perm_sharpes >= real_sharpe).mean())
    return {"strategy": strategy_name, "real_sharpe": real_sharpe,
            "perm_mean": perm_sharpes.mean(), "perm_std": perm_sharpes.std(),
            "p_value": p_value, "n_perm": n_perm}

def deflated_sharpe(df, target, split=0.6):
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.
    Corrects the target strategy's Sharpe for having been picked as the
    best of len(STRATEGIES) trials on the same TEST data."""
    cut = int(len(df) * split)
    test = df.iloc[cut:]

    daily_sharpes, target_ret = {}, None
    for name, fn in STRATEGIES.items():
        r = backtest(test, fn(test))["net_ret"]
        daily_sharpes[name] = r.mean() / r.std() if r.std() > 0 else 0.0
        if name == target:
            target_ret = r

    sharpes = np.array(list(daily_sharpes.values()))
    N = len(sharpes)
    V = sharpes.var(ddof=1)
    euler_gamma = 0.5772156649015329
    nd = NormalDist()
    sr0 = np.sqrt(V) * ((1 - euler_gamma) * nd.inv_cdf(1 - 1 / N)
                        + euler_gamma * nd.inv_cdf(1 - 1 / (N * np.e)))

    sr_hat = daily_sharpes[target]
    T = len(target_ret)
    mu, sd = target_ret.mean(), target_ret.std()
    z = (target_ret - mu) / sd if sd > 0 else target_ret * 0
    skew, kurt = (z ** 3).mean(), (z ** 4).mean()
    denom = np.sqrt(max(1 - skew * sr_hat + ((kurt - 1) / 4) * sr_hat ** 2, 1e-12))
    dsr_stat = (sr_hat - sr0) * np.sqrt(T - 1) / denom
    dsr = nd.cdf(dsr_stat)
    return {"target": target, "N": N, "sr0_daily": sr0, "sr_hat_daily": sr_hat,
            "T": T, "skew": skew, "kurt": kurt, "dsr": dsr}

def cost_sensitivity(df, split=0.6, cost_levels=(0.0009, 0.0015, 0.0025)):
    cut = int(len(df) * split)
    test = df.iloc[cut:]
    rows = []
    for name, fn in STRATEGIES.items():
        if name == "Buy&Hold":
            continue  # one trade total, cost is structurally negligible
        pos = fn(test)
        for total_cost in cost_levels:
            m = metrics(backtest(test, pos, Costs(commission=total_cost, slippage=0.0)))
            rows.append({"Strategy": name, "TotalCost": total_cost,
                         "Sharpe": m.get("Sharpe", 0.0), "CAGR": m.get("CAGR", 0.0)})
    return pd.DataFrame(rows)

def split_sensitivity(df, splits=(0.5, 0.6, 0.7)):
    rows = []
    for split in splits:
        cut = int(len(df) * split)
        test = df.iloc[cut:]
        for name, fn in STRATEGIES.items():
            m = metrics(backtest(test, fn(test)))
            rows.append({"Split": split, "Strategy": name,
                         "Sharpe": m.get("Sharpe", 0.0), "CAGR": m.get("CAGR", 0.0),
                         "Trades": m.get("Trades", 0)})
    return pd.DataFrame(rows)

def run_statistical_validation(df, res, split=0.6, n_perm=1000):
    best = pick_best_strategy(res)
    print("\n" + "=" * 70)
    print(f"STATISTICAL VALIDATION  (candidate: {best}, chosen as highest TEST "
          f"Sharpe among non-benchmark strategies)")
    print("=" * 70)

    perm = permutation_test(df, best, n_perm=n_perm, split=split)
    N = len(STRATEGIES)
    p_bonf = min(1.0, perm["p_value"] * N)
    print(f"\n-- 1. Monte Carlo permutation test ({n_perm} shuffles of TEST returns) --")
    print(f"Real {best} TEST Sharpe: {perm['real_sharpe']:.3f}")
    print(f"Permuted Sharpe: mean={perm['perm_mean']:.3f}  std={perm['perm_std']:.3f}")
    print(f"p-value (P[permuted Sharpe >= real]): {perm['p_value']:.4f}")
    print("-> " + ("NO evidence of edge (p > 0.05)" if perm["p_value"] > 0.05
                    else "real Sharpe exceeds 95% of permuted noise"))

    print(f"\n-- 2. Multiple-testing correction (N={N} strategies tested) --")
    print(f"Bonferroni-adjusted p-value: {p_bonf:.4f}")
    print("-> " + ("still NOT significant after correction" if p_bonf > 0.05
                    else "significant even after correction"))

    dsr = deflated_sharpe(df, best, split=split)
    print(f"\nDeflated Sharpe Ratio (Bailey & Lopez de Prado 2014):")
    print(f"  raw daily Sharpe={dsr['sr_hat_daily']:.4f}  "
          f"expected max under null (SR0)={dsr['sr0_daily']:.4f}  T={dsr['T']}")
    print(f"  DSR (P[true Sharpe > 0 after deflation]) = {dsr['dsr']:.4f}")
    print("-> " + ("DSR < 0.95: not distinguishable from the best-of-N-trials null"
                    if dsr["dsr"] < 0.95 else "DSR >= 0.95: survives deflation"))

    print(f"\n-- 3. Cost sensitivity (total cost per position change) --")
    cost_df = cost_sensitivity(df, split=split)
    print(cost_df.pivot(index="Strategy", columns="TotalCost", values="Sharpe")
                 .rename(columns=lambda c: f"{c:.2%}"))
    best_costs = cost_df[cost_df["Strategy"] == best].set_index("TotalCost")["Sharpe"]
    dies_at_015 = best_costs.get(0.0015, 0.0) <= 0
    print(f"-> {best} Sharpe at 0.09%/0.15%/0.25%: "
          f"{best_costs.get(0.0009,0):.3f} / {best_costs.get(0.0015,0):.3f} / {best_costs.get(0.0025,0):.3f}")
    print("-> " + (f"{best} edge dies at 0.15% cost -> not tradeable at realistic costs"
                    if dies_at_015 else f"{best} edge survives 0.15% cost"))

    print(f"\n-- 4. Split sensitivity (TEST Sharpe at split = 0.5 / 0.6 / 0.7) --")
    split_df = split_sensitivity(df)
    pivot = split_df.pivot(index="Strategy", columns="Split", values="Sharpe")
    print(pivot)
    best_row = pivot.loc[best]
    flips = (best_row > 0).nunique() > 1
    print(f"-> {best} sign {'FLIPS' if flips else 'does not flip'} across splits "
          f"({', '.join(f'{s}:{v:.3f}' for s, v in best_row.items())})")
    print("-> " + ("flips sign -> fit noise, not signal" if flips else
                    "sign is consistent across nearby splits"))

    verdict_ok = (perm["p_value"] <= 0.05 and p_bonf <= 0.05
                  and dsr["dsr"] >= 0.95 and not dies_at_015 and not flips)
    print("\n" + "-" * 70)
    print("VERDICT:", "STATISTICALLY SIGNIFICANT EDGE" if verdict_ok
                       else "NOT ENOUGH EVIDENCE OF AN EDGE")
    print("-" * 70)
    return {"best": best, "permutation": perm, "bonferroni_p": p_bonf,
            "dsr": dsr, "cost_sensitivity": cost_df, "split_sensitivity": split_df,
            "verdict_ok": verdict_ok}


if __name__ == "__main__":
    print("=" * 70)
    print("HONEST BACKTEST — real Binance data (BTC/USDT, 1d)")
    print("=" * 70)
    df = load_binance_ohlcv("BTC/USDT", "1d", "2018-01-01")
    assert len(df) > 2000
    print(f"Bars: {len(df)}  |  Date range: {df.index[0]} -> {df.index[-1]}")
    res = evaluate_all(df)
    pd.set_option("display.width", 120, "display.float_format", lambda x: f"{x:,.3f}")
    print(res)
    print("\nMultiple-testing warning: we tested",
          len(STRATEGIES), "strategies. The best TEST Sharpe is upward-biased;")
    print("discount it, and demand the edge repeat on a 2nd asset before trusting it.")

    wf = walk_forward(df, train_days=365, test_days=90)
    print_walk_forward_report(wf)

    run_statistical_validation(df, res)
