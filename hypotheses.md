# hypotheses.md — Pre-Registration

**Registered:** 2026-07-09, before running any backtest under this protocol.
**Purpose:** lock every choice below — strategies, parameters, objective function,
pass/fail criteria — so that none of it can be adjusted after results are seen.
Per [PROTOCOL.md](PROTOCOL.md): "ถ้าเปลี่ยนเกณฑ์หลังเห็นข้อมูล = โกงตัวเอง."

No backtest has been run for this round as of this commit. This file is committed
to git *before* execution specifically so the commit timestamp/hash can prove that.

---

## 1. Strategies under test

All 6 come from [honest_backtest.py](honest_backtest.py) `STRATEGIES`, unmodified:

| # | Strategy | Role |
|---|---|---|
| 1 | `Buy&Hold` | Benchmark only — not a hypothesis being searched, no parameters |
| 2 | `MA_Cross` | Candidate |
| 3 | `Donchian_BO` | Candidate |
| 4 | `RSI_MeanRev` | Candidate |
| 5 | `Bollinger_MR` | Candidate |
| 6 | `SMC_Lite` | Candidate |

## 2. Parameter grid (≤ 3 values per parameter)

| Strategy | Parameter | Values tried | Combos |
|---|---|---|---|
| MA_Cross | `fast` | 10, 20, 30 | |
| MA_Cross | `slow` | 50, 100, 150 | **9** |
| Donchian_BO | `n` | 20, 55, 80 | **3** |
| RSI_MeanRev | `n` | 10, 14, 21 | |
| RSI_MeanRev | `(lo, hi)` threshold pair | (20,80), (25,75), (30,70) | **9** |
| Bollinger_MR | `n` | 10, 20, 30 | |
| Bollinger_MR | `k` | 1.5, 2.0, 2.5 | **9** |
| SMC_Lite | `sweep_n` | 10, 20, 40 | |
| SMC_Lite | `fvg_gap` | 0.0, 0.001, 0.002 | **9** |
| Buy&Hold | — (no parameters) | — | **0** (benchmark, not searched) |

`(lo, hi)` is treated as one joint parameter (not two independent ones) specifically
to keep RSI_MeanRev's combination count from exceeding the per-parameter cap in
spirit — trying `lo` and `hi` fully independently would be 3×3=9 on top of `n`'s 3,
i.e. 27 for this strategy alone, which would blow the 50-combination budget by
itself. Pairing them is a deliberate scope cut, decided now, not after seeing results.

**Total combinations across all strategies: 9 + 3 + 9 + 9 + 9 = 39 ≤ 50.** No cut
needed.

## 3. Objective function

**Calmar ratio = CAGR / |MaxDD|**, computed on out-of-sample data only (walk-forward
stitched OOS curve, per `honest_backtest.py`'s `metrics()` output fields `CAGR` and
`MaxDD`).

Chosen over Sharpe or Sortino per PROTOCOL.md's reasoning: no steady salary right
now, so drawdown magnitude matters more than volatility-adjusted return. This is
the single objective — not "profit AND low drawdown" evaluated separately, since
those two goals trade off against each other and picking whichever framing looks
better after the fact is exactly the kind of post-hoc criterion-shopping this
document exists to prevent.

## 4. Pass criteria (from PROTOCOL.md, verbatim, unmodified)

A strategy is **PASS** only if it satisfies **all seven**:

1. [ ] Calmar (out-of-sample) > Calmar of Buy&Hold (same period)
2. [ ] Trades ≥ 50
3. [ ] Permutation-test p-value < 0.05 **after** Bonferroni correction
4. [ ] Still profitable at 0.15% total cost per position change
5. [ ] Walk-forward: profitable in ≥ 60% of windows
6. [ ] Passes on ≥ 2 other assets, using the **same** parameters (no re-tuning)
7. [ ] MaxDD < 35%

**Failing any single item = FAIL overall.** No partial credit, no re-negotiating a
criterion after seeing which one a strategy happened to fail.

## 5. What happens next

Backtests for this round run only after this file is committed. Results get
appended to a separate results file — this file itself does not get edited to
match whatever comes out of the run. If a genuine mistake is found in the
methodology above (not the results), the correction gets a new dated entry here
rather than a silent edit, so the pre-registration stays auditable.
