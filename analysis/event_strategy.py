"""Event-aware market making: step back around scheduled events and futures jumps.

Same split as every strategy test: TRAIN Dec 6-10, TEST Dec 13-17 (used once).
  1. Events: re-select which scheduled events to pause for using TRAINING nights only
     (beat round-time placebos, p < 0.05), so the test nights never influence the choice.
  2. On training nights, for each base strategy (fixed quotes; tuned inventory-aware):
       scheduled pauses: before {0, 30 s} x after {60, 180, 300 s}
       futures pauses:   jump >= {4, 6, 8} bps in 10 s x pause {10, 30, 60 s}
     Pick the best of each by mean training P&L, then also try both together.
     Pre-registered rule: the final choice is whichever of {scheduled, futures, both} has the
     best training P&L; all three are still reported on the test nights.
  3. Test nights: base vs. event-aware, same limits, fees and 1 ms latency; futures seen
     4 ms after CME's timestamp.

    python3 analysis/event_strategy.py
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scheduled_events import EVENTS, load_grid, log_ratio, to_session  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
WORK = PROC / "event_backtests"
FUT = PROC / "futures"
RESULTS = ROOT / "results"
BT = ROOT / "build" / "backtest"
WORKERS = 6
BASES = {
    "fixed": ["--strategy", "fixed"],
    "inventory": ["--strategy", "inventory", "--gamma", "0.1", "--k", "150"],  # defaults: replace with your tuned setting
}


def select_events(train_nights: list[str]) -> list[str]:
    d = load_grid()
    d = d[d.night.isin(train_nights)]
    event_t = {to_session(t) for t, _ in EVENTS}
    placebo_t = [t for t in np.arange(30, 6 * 60 + 45, 30) if all(abs(t - e) >= 15 for e in event_t)]
    placebo = pd.concat([log_ratio(d, t) for t in placebo_t])
    chosen = []
    for hhmm, name in EVENTS:
        lr = log_ratio(d, to_session(hhmm))
        p = stats.mannwhitneyu(lr, placebo, alternative="greater").pvalue
        excess = np.expm1(lr.mean() - placebo.mean())
        print(f"  {hhmm} {name:48s} excess {excess:+.0%}  p={p:.1e}  {'<- pause' if p < 0.05 else ''}")
        if p < 0.05:
            chosen.append(hhmm)
    return chosen


def run(mbo: Path, tickers: str, base: str, extra: list[str], tag: str) -> Path:
    out = WORK / f"{mbo.stem[-10:]}_{base}_{tag}.csv"
    if out.exists():
        return out
    night = mbo.stem[-10:]
    cmd = [str(BT), str(mbo), "--symbols", str(mbo.with_suffix(".symbols.csv")), "--tickers", tickers,
           "--latency-ms", "1", "--cancel-latency-ms", "1", "--summary-out", str(out), "--tag", tag,
           *BASES[base], *[a.replace("{FUT}", str(FUT / f"nq_night_{night}.csv")) for a in extra]]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def run_grid(mbos, tickers, configs) -> pd.DataFrame:
    jobs = [(m, b, extra, tag) for m in mbos for (b, tag, extra) in configs]
    with ThreadPoolExecutor(WORKERS) as ex:
        paths = list(ex.map(lambda j: run(j[0], tickers, j[1], j[2], j[3]), jobs))
    d = pd.concat([pd.read_csv(p).assign(base=j[1]) for p, j in zip(paths, jobs)], ignore_index=True)
    d["night"] = d.file.str.extract(r"night_(\d{4}-\d{2}-\d{2})")
    return d


def nightly(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(["base", "tag", "night"])
    out = g[["pnl", "pnl_no_rebate", "maker_shares", "spread_capture", "markout_60s"]].sum()
    out[["pauses_scheduled", "pauses_futures", "paused_seconds"]] = g[
        ["pauses_scheduled", "pauses_futures", "paused_seconds"]].first()
    return out.reset_index()


def main() -> None:
    pd.set_option("display.width", 180)
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    tickers = ",".join(pd.read_csv(ROOT / "data" / "universe" / "overnight_ranking.csv").ticker.head(20))
    mbos = sorted(PROC.glob("xnas_mbo_top100_night_*.mbo"))
    train, test = mbos[:5], mbos[5:]
    train_names = [m.stem[-10:] for m in train]

    print("1. Scheduled events, re-selected on TRAINING nights only:")
    events = select_events(train_names)
    ev_arg = ",".join(events)
    print(f"   pausing around: {ev_arg}")

    sched = {f"sched_pre{pre}_post{post}": ["--pause-events", ev_arg, "--pause-pre-s", str(pre),
                                            "--pause-post-s", str(post)]
             for pre, post in product((0, 30), (60, 180, 300))}
    futs = {f"fut_{thr}bps_{pause}s": ["--futures", "{FUT}", "--fut-jump-bps", str(thr), "--fut-window-s", "10",
                                       "--fut-pause-s", str(pause), "--fut-delay-ms", "4"]
            for thr, pause in product((4, 6, 8), (10, 30, 60))}
    configs = [(b, "base", []) for b in BASES]
    configs += [(b, t, a) for b in BASES for t, a in {**sched, **futs}.items()]
    print(f"\n2. TRAINING: {len(configs)} configurations x {len(train)} nights ...", flush=True)
    tr = nightly(run_grid(train, tickers, configs))
    summ = tr.groupby(["base", "tag"]).agg(mean_pnl=("pnl", "mean"), shares=("maker_shares", "sum"),
                                           paused_min=("paused_seconds", lambda x: x.mean() / 60),
                                           fut_pauses=("pauses_futures", "mean")).reset_index()

    chosen = {}
    combos = []
    for b in BASES:
        sb = summ[summ.base == b].set_index("tag")
        best_s = sb[sb.index.str.startswith("sched")].mean_pnl.idxmax()
        best_f = sb[sb.index.str.startswith("fut")].mean_pnl.idxmax()
        chosen[b] = {"base": "base", "scheduled": best_s, "futures": best_f, "both": f"both__{best_s}__{best_f}"}
        combos.append((b, chosen[b]["both"], sched[best_s] + futs[best_f]))
        print(f"\n   {b}: training P&L per night (top 6 of {len(sb)}), base = ${sb.loc['base', 'mean_pnl']:.0f}")
        print(sb.sort_values("mean_pnl", ascending=False).head(6).round(1).to_string())
    trc = nightly(run_grid(train, tickers, combos))
    tr = pd.concat([tr, trc])
    tr.to_csv(RESULTS / "event_strategy_train.csv", index=False)
    final = {}
    for b in BASES:
        means = {k: tr[(tr.base == b) & (tr.tag == v)].pnl.mean() for k, v in chosen[b].items() if k != "base"}
        final[b] = max(means, key=means.get)
        print(f"   {b}: training mean P&L  " + ", ".join(f"{k} ${v:.0f}" for k, v in means.items())
              + f"  -> selected: {final[b]}")

    print("\n3. TEST (used once):", [m.stem[-10:] for m in test], flush=True)
    test_cfgs = []
    for b in BASES:
        test_cfgs.append((b, "base", []))
        test_cfgs.append((b, chosen[b]["scheduled"], sched[chosen[b]["scheduled"]]))
        test_cfgs.append((b, chosen[b]["futures"], futs[chosen[b]["futures"]]))
        test_cfgs.append((b, chosen[b]["both"], sched[chosen[b]["scheduled"]] + futs[chosen[b]["futures"]]))
    te = nightly(run_grid(test, tickers, test_cfgs))
    te.to_csv(RESULTS / "event_strategy_test.csv", index=False)
    for b in BASES:
        x = te[te.base == b]
        w = x.pivot(index="night", columns="tag", values="pnl")
        print(f"\n   {b}: P&L per test night")
        print(w.round(0).to_string())
        for kind in ("scheduled", "futures", "both"):
            tag = chosen[b][kind]
            diff = w[tag] - w["base"]
            t = stats.ttest_1samp(diff, 0)
            xx = x[x.tag == tag]
            mark = "  <- pre-registered choice" if kind == final[b] else ""
            print(f"   {kind:9s} {tag:40s}: {diff.mean():+7.0f} $/night vs base, better {(diff > 0).sum()}/5, "
                  f"p={t.pvalue:.2f}; shares {xx.maker_shares.sum() / x[x.tag == 'base'].maker_shares.sum():.0%} "
                  f"of base; paused {xx.paused_seconds.mean() / 60:.0f} min/night{mark}")
        base_tot = x[x.tag == "base"]
        print(f"   base: mean ${w['base'].mean():.0f}/night")


if __name__ == "__main__":
    main()
