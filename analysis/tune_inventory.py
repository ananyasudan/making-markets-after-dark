"""Tune the inventory-aware (Avellaneda-Stoikov) strategy without fooling ourselves.

  * Training nights: Dec 6-10 (first 5). Test nights: Dec 13-17 (last 5), used ONCE.
  * Grid: gamma x k x {may improve the best price, never improve}, latency 1 ms.
  * Selection rule (fixed in advance): highest mean nightly P&L on the training nights.
  * Then the chosen setting and the fixed-quote baseline run on the test nights and are
    compared night by night.

    python3 analysis/tune_inventory.py
"""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
BIN = ROOT / "build" / "backtest"
WORK = PROC / "tuning"
RESULTS = ROOT / "results"
GAMMAS = (0.02, 0.05, 0.1, 0.2, 0.5)
KS = (50.0, 150.0, 500.0)
IMPROVE = (True, False)
LATENCY_MS = 1.0
WORKERS = 6


def nights():
    all_n = sorted(PROC.glob("xnas_mbo_top100_night_*.mbo"))
    return all_n[:5], all_n[5:]


def run(mbo: Path, tickers: str, cfg: dict) -> Path:
    tag = cfg["tag"]
    out = WORK / f"{mbo.stem[-10:]}_{tag}.csv"
    if out.exists():
        return out
    cmd = [str(BIN), str(mbo), "--symbols", str(mbo.with_suffix(".symbols.csv")), "--tickers", tickers,
           "--strategy", cfg["strategy"], "--latency-ms", str(LATENCY_MS), "--cancel-latency-ms",
           str(LATENCY_MS), "--summary-out", str(out), "--tag", tag]
    if cfg["strategy"] == "inventory":
        cmd += ["--gamma", str(cfg["gamma"]), "--k", str(cfg["k"])]
        if not cfg["improve"]:
            cmd.append("--no-improve")
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def run_all(files, tickers, cfgs) -> pd.DataFrame:
    jobs = [(f, c) for f in files for c in cfgs]
    with ThreadPoolExecutor(WORKERS) as ex:
        paths = list(ex.map(lambda j: run(j[0], tickers, j[1]), jobs))
    d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    d["night"] = d.file.str.extract(r"night_(\d{4}-\d{2}-\d{2})")
    return d


def nightly(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby(["tag", "night"])[["pnl", "pnl_no_rebate", "maker_shares", "markout_60s"]].sum().reset_index()


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    tickers = ",".join(pd.read_csv(ROOT / "data" / "universe" / "overnight_ranking.csv").ticker.head(20))
    train, test = nights()
    print("train nights:", [p.stem[-10:] for p in train])
    print("test nights: ", [p.stem[-10:] for p in test])

    grid = [{"strategy": "inventory", "gamma": g, "k": k, "improve": imp,
             "tag": f"inv_g{g}_k{int(k)}_{'imp' if imp else 'noimp'}"} for g, k, imp in product(GAMMAS, KS, IMPROVE)]
    fixed = {"strategy": "fixed", "tag": "fixed"}

    print(f"\nTRAINING: {len(grid)} settings x {len(train)} nights ...", flush=True)
    tr = nightly(run_all(train, tickers, grid + [fixed]))
    summary = tr.groupby("tag").agg(mean_pnl=("pnl", "mean"), sd_pnl=("pnl", "std"),
                                    mean_no_rebate=("pnl_no_rebate", "mean"), shares=("maker_shares", "sum"),
                                    markout60=("markout_60s", "sum"))
    summary["markout60_c_per_share"] = 100 * summary.markout60 / summary.shares
    summary = summary.sort_values("mean_pnl", ascending=False)
    summary.to_csv(RESULTS / "tuning_train_summary.csv")
    print(summary[["mean_pnl", "sd_pnl", "mean_no_rebate", "shares", "markout60_c_per_share"]].round(1)
          .head(10).to_string())
    print("...\nfixed baseline on training nights:",
          summary.loc["fixed", ["mean_pnl", "sd_pnl"]].round(0).to_dict())
    print("improve vs no-improve (median of mean P&L across gamma/k):",
          summary.drop("fixed").assign(v=lambda x: x.index.str.endswith("_imp"))
          .groupby("v").mean_pnl.median().rename({True: "improve", False: "no-improve"}).round(0).to_dict())

    best_tag = summary.drop("fixed").index[0]
    best = next(c for c in grid if c["tag"] == best_tag)
    print(f"\nSELECTED on training nights: {best_tag}")

    print("\nTEST (used once): selected setting vs. fixed baseline ...", flush=True)
    te = nightly(run_all(test, tickers, [best, fixed]))
    w = te.pivot(index="night", columns="tag", values="pnl")
    w_nr = te.pivot(index="night", columns="tag", values="pnl_no_rebate")
    print(w.round(0).to_string())
    diff = w[best_tag] - w["fixed"]
    for name, col in [("selected", best_tag), ("fixed", "fixed")]:
        t = stats.ttest_1samp(w[col], 0)
        print(f"{name:>9}: mean ${w[col].mean():8.0f}/night (p vs 0 = {t.pvalue:.2f}); "
              f"without rebate ${w_nr[col].mean():8.0f}; profitable nights {(w[col] > 0).sum()}/5")
    print(f"selected minus fixed: mean ${diff.mean():.0f}/night, paired t-test p={stats.ttest_1samp(diff, 0).pvalue:.2f} "
          f"(only 5 nights: low power)")
    te.to_csv(RESULTS / "tuning_test_nightly.csv", index=False)


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    main()
