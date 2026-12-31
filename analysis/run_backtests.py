"""Run the baseline market makers over every overnight session and summarize.

Grid: strategy (fixed, inventory) x order/cancel latency (0.1, 1, 5 ms), top-20 stocks,
10 nights (Dec 6-17, 2026). Quoting 9:05 pm - 3:50 am ET, then flatten at the best price.
Writes results/backtest_summary.csv (one row per stock-night-config) and prints totals.

    python3 analysis/run_backtests.py
"""

import subprocess
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
BIN = ROOT / "build" / "backtest"
OUT = ROOT / "results" / "backtest_summary.csv"
STRATEGIES = ("fixed", "inventory")
LATENCIES_MS = (0.1, 1.0, 5.0)


def main() -> None:
    tickers = ",".join(pd.read_csv(ROOT / "data" / "universe" / "overnight_ranking.csv").ticker.head(20))
    nights = sorted(PROC.glob("xnas_mbo_top100_night_*.mbo"))
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    for mbo, strat, lat in product(nights, STRATEGIES, LATENCIES_MS):
        print(f"{mbo.stem[-10:]}  {strat:9s}  latency {lat} ms", flush=True)
        subprocess.run([str(BIN), str(mbo), "--symbols", str(mbo.with_suffix(".symbols.csv")),
                        "--tickers", tickers, "--strategy", strat, "--latency-ms", str(lat),
                        "--cancel-latency-ms", str(lat), "--summary-out", str(OUT), "--tag", f"lat{lat}"],
                       check=True)

    d = pd.read_csv(OUT)
    d["night"] = d.file.str.extract(r"night_(\d{4}-\d{2}-\d{2})")
    d["latency_ms"] = d.tag.str.replace("lat", "").astype(float)
    print("\nTOTALS over 20 stocks x 10 nights ($)")
    g = d.groupby(["strategy", "latency_ms"])
    tab = g[["maker_shares", "spread_capture", "markout_60s", "rebates", "fees", "pnl", "pnl_no_rebate"]].sum()
    print(tab.round(0).to_string())

    print("\nPer-night P&L (sum over stocks): is the mean different from zero? (t-test across 10 nights)")
    for (s, lat), x in g:
        nightly = x.groupby("night")[["pnl", "pnl_no_rebate"]].sum()
        t1 = stats.ttest_1samp(nightly.pnl, 0)
        t2 = stats.ttest_1samp(nightly.pnl_no_rebate, 0)
        print(f"  {s:9s} {lat:>4} ms: mean ${nightly.pnl.mean():8.0f}/night (p={t1.pvalue:.3f}), "
              f"no rebate ${nightly.pnl_no_rebate.mean():8.0f} (p={t2.pvalue:.3f}), "
              f"nights profitable {(nightly.pnl > 0).sum()}/10")

    # Realism check: simulated fills as a share of real visible Nasdaq volume in the window.
    import glob
    vols = []
    for f in sorted(glob.glob(str(PROC / "trades" / "xnas_mbo_top100_night_*.trades.csv"))):
        t = pd.read_csv(f, usecols=["ts_ns", "size"])
        et = pd.to_datetime(t.ts_ns, utc=True).dt.tz_convert("America/New_York")
        mm = et.dt.hour * 60 + et.dt.minute
        vols.append(t[(mm >= 21 * 60 + 5) | (mm < 3 * 60 + 50)]["size"].sum())
    if vols:
        real = sum(vols)
        print("\nSimulated fills as a share of real Nasdaq volume (top 20, quoting window):")
        print((tab.maker_shares / real).map("{:.1%}".format).to_string())
        reasons = g[["shares_level", "shares_through"]].sum()
        print("fills by reason (shares):")
        print(reasons.to_string())

    print("\nPer share traded (cents): spread capture vs. 60s markout vs. rebate")
    per = tab.assign(capture_c=100 * tab.spread_capture / tab.maker_shares,
                     markout60_c=100 * tab.markout_60s / tab.maker_shares,
                     rebate_c=100 * tab.rebates / tab.maker_shares)
    print(per[["capture_c", "markout60_c", "rebate_c"]].round(3).to_string())


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    main()
