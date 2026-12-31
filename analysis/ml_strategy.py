"""Does the toxic-flow prediction make a market maker money?

Same split as the strategy tuning: TRAIN = Dec 6-10, TEST = Dec 13-17 (used once).
  1. Train the logistic toxicity model on the training nights; export it for C++.
  2. Parity check: the C++ score (computed live by the same feature code the backtester
     uses) must match sklearn's on every trade of a test night.
  3. On training nights, backtest each base strategy with the ML filter at several risk
     cut-offs (quantiles of the training scores), with and without "never pull the side
     that reduces inventory". Pre-registered rule: pick the highest mean training P&L.
  4. Test nights: base strategies vs. base + ML filter, same risk limits, fees and latency.

    python3 analysis/ml_strategy.py
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toxicity_model import FEATURES, logit, prepare  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
FEAT = PROC / "features"
WORK = PROC / "ml_backtests"
RESULTS = ROOT / "results"
MODEL = RESULTS / "toxicity_logit.txt"
BT = ROOT / "build" / "backtest"
FT = ROOT / "build" / "features"
QUANTILES = (0.5, 0.6, 0.7, 0.8, 0.9)
WORKERS = 6
LATENCY_MS = 1.0
BASES = {  # set "inventory" to the choice made by analysis/tune_inventory.py
    "fixed": ["--strategy", "fixed"],
    "inventory": ["--strategy", "inventory", "--gamma", "0.1", "--k", "150"],  # defaults: replace with your tuned setting
}


def export(pipe, path: Path) -> None:
    imp, sc, lr = pipe[0], pipe[1], pipe[-1]
    with open(path, "w") as f:
        num = lambda x: format(float(x), ".17g")  # plain decimal, full precision
        f.write(f"intercept {num(lr.intercept_[0])}\n")
        for i, name in enumerate(FEATURES):
            f.write(f"{name} {num(imp.statistics_[i])} {num(sc.mean_[i])} {num(sc.scale_[i])} {num(lr.coef_[0][i])}\n")


def run_bt(mbo: Path, tickers: str, cfg: dict) -> Path:
    out = WORK / f"{mbo.stem[-10:]}_{cfg['tag']}.csv"
    if out.exists():
        return out
    cmd = [str(BT), str(mbo), "--symbols", str(mbo.with_suffix(".symbols.csv")), "--tickers", tickers,
           "--latency-ms", str(LATENCY_MS), "--cancel-latency-ms", str(LATENCY_MS),
           "--summary-out", str(out), "--tag", cfg["tag"], *BASES[cfg["base"]]]
    if cfg.get("threshold") is not None:
        cmd += ["--model", str(MODEL), "--risk-threshold", repr(cfg["threshold"])]
        if cfg["keep_reducing"]:
            cmd.append("--keep-reducing")
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def run_grid(files, tickers, cfgs) -> pd.DataFrame:
    jobs = [(f, c) for f in files for c in cfgs]
    with ThreadPoolExecutor(WORKERS) as ex:
        paths = list(ex.map(lambda j: run_bt(j[0], tickers, j[1]), jobs))
    d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    d["night"] = d.file.str.extract(r"night_(\d{4}-\d{2}-\d{2})")
    return d


def nightly(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby(["tag", "night"])[["pnl", "pnl_no_rebate", "maker_shares", "spread_capture",
                                        "markout_60s", "rebates", "fees"]].sum().reset_index()


def main() -> None:
    pd.set_option("display.width", 170)
    RESULTS.mkdir(exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    tickers = ",".join(pd.read_csv(ROOT / "data" / "universe" / "overnight_ranking.csv").ticker.head(20))
    mbos = sorted(PROC.glob("xnas_mbo_top100_night_*.mbo"))
    train_mbo, test_mbo = mbos[:5], mbos[5:]
    train_names = [m.stem[-10:] for m in train_mbo]

    # 1. Train and export.
    train = pd.concat([prepare(FEAT / f"night_{n}.csv", "night") for n in train_names])
    model = logit().fit(train[FEATURES], train.toxic)
    export(model, MODEL)
    print(f"model trained on {len(train):,} trades ({', '.join(train_names)}) -> {MODEL.relative_to(ROOT)}")

    # 2. Parity check on the last test night.
    chk = PROC / "features" / "parity_check.csv"
    m = test_mbo[-1]
    subprocess.run([str(FT), str(m), "--symbols", str(m.with_suffix(".symbols.csv")), "--tickers", tickers,
                    "--model", str(MODEL), "--out", str(chk)], check=True, capture_output=True)
    pc = prepare(chk, "night")
    py = model.predict_proba(pc[FEATURES])[:, 1]
    gap = np.abs(py - pc.risk_cpp.to_numpy())
    print(f"parity (C++ vs Python) on {len(pc):,} trades of {m.stem[-10:]}: max |diff| {gap.max():.2e}, "
          f"mean {gap.mean():.2e}")
    if not np.isfinite(gap).all() or gap.max() > 1e-6:
        raise SystemExit("C++ and Python scores disagree: fix before trusting any backtest")

    # 3. Thresholds from training scores; grid on training nights.
    scores = model.predict_proba(train[FEATURES])[:, 1]
    thr = {q: float(np.quantile(scores, q)) for q in QUANTILES}
    print("risk cut-offs (quantiles of training scores):", {q: round(v, 4) for q, v in thr.items()})
    cfgs = []
    for base in BASES:
        cfgs.append({"base": base, "tag": base, "threshold": None})
        for q, t in thr.items():
            for keep in (False, True):
                cfgs.append({"base": base, "threshold": t, "keep_reducing": keep,
                             "tag": f"{base}_ml_q{q}_{'keep' if keep else 'pull'}"})
    for p in WORK.glob("*_ml_*.csv"):  # ML runs depend on the model file: never reuse them
        p.unlink()
    print(f"\nTRAINING: {len(cfgs)} configurations x {len(train_mbo)} nights ...", flush=True)
    tr = nightly(run_grid(train_mbo, tickers, cfgs))
    summ = tr.groupby("tag").agg(mean_pnl=("pnl", "mean"), sd=("pnl", "std"), shares=("maker_shares", "sum"),
                                 mk60=("markout_60s", "sum"), capture=("spread_capture", "sum"))
    summ["mk60_c"] = 100 * summ.mk60 / summ.shares
    summ["capture_c"] = 100 * summ.capture / summ.shares
    summ.to_csv(RESULTS / "ml_strategy_train.csv")
    print(summ[["mean_pnl", "sd", "shares", "capture_c", "mk60_c"]].sort_values("mean_pnl", ascending=False)
          .round(2).to_string())

    selected = {}
    for base in BASES:
        cand = summ[summ.index.str.startswith(f"{base}_ml_")]
        selected[base] = cand.mean_pnl.idxmax()
    print("\nSELECTED on training nights:", selected)

    # 4. Test, once.
    test_cfgs = [c for c in cfgs if c["tag"] in set(BASES) | set(selected.values())]
    print(f"\nTEST: {[c['tag'] for c in test_cfgs]} on {[m.stem[-10:] for m in test_mbo]} ...", flush=True)
    te = nightly(run_grid(test_mbo, tickers, test_cfgs))
    te.to_csv(RESULTS / "ml_strategy_test.csv", index=False)
    w = te.pivot(index="night", columns="tag", values="pnl")
    print(w.round(0).to_string())
    agg = te.groupby("tag")[["pnl", "pnl_no_rebate", "maker_shares", "spread_capture", "markout_60s"]].sum()
    out = pd.DataFrame({
        "mean_pnl_per_night": agg.pnl / len(test_mbo),
        "no_rebate_per_night": agg.pnl_no_rebate / len(test_mbo),
        "profitable_nights": (w > 0).sum(),
        "shares": agg.maker_shares,
        "capture_c_per_share": 100 * agg.spread_capture / agg.maker_shares,
        "markout60_c_per_share": 100 * agg.markout_60s / agg.maker_shares,
        "pnl_c_per_share": 100 * agg.pnl / agg.maker_shares,
    })
    print("\n" + out.round(2).to_string())
    for base, ml in selected.items():
        diff = w[ml] - w[base]
        t = stats.ttest_1samp(diff, 0)
        print(f"  {ml} minus {base}: {diff.mean():+.0f} $/night, better on {(diff > 0).sum()}/{len(diff)} nights, "
              f"paired t p={t.pvalue:.2f}")


if __name__ == "__main__":
    main()
