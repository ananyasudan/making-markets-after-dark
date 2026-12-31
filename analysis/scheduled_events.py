"""Do scheduled foreign-market events move US stocks overnight?

The Nasdaq night session (9 pm - 4 am ET) runs during the Asian trading day and the
European open. Their schedule is fixed, so it needs no extra data. Times below are for
December (US Eastern = UTC-5; no daylight saving in Asia; Central Europe = UTC+1), taken
from the exchanges' published hours; verify them if reusing this for other months.

Method (event study on the 5-second grid, 20 stocks x 10 nights):
  * realized volatility (sum of squared 5 s mid log-returns) in the 5 minutes AFTER each
    event vs. the 5 minutes BEFORE it, as a log ratio per stock-night;
  * placebo: the same ratio at round times (:00 and :30) with no listed event. Many
    algorithms run on the clock, so an event must beat other round times, not just random
    minutes, to count;
  * also the toxic-trade rate (from the trade dataset) after vs. before.

    python3 analysis/scheduled_events.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
GRID = ROOT / "data" / "processed" / "direction"
TRADES = ROOT / "data" / "processed" / "features"
RESULTS = ROOT / "results"
WINDOW_MIN = 5

# (ET clock time, event). December hours.
EVENTS = [
    ("21:30", "Tokyo lunch break starts (11:30 JST)"),
    ("22:30", "Tokyo reopens; Shanghai lunch starts"),
    ("22:45", "India (NSE) opens (09:15 IST)"),
    ("23:00", "Hong Kong lunch starts (12:00 HKT)"),
    ("00:00", "Shanghai and Hong Kong reopen"),
    ("00:30", "Taiwan (TWSE) closes (13:30)"),
    ("01:30", "Tokyo and Korea close (15:30)"),
    ("02:00", "Shanghai closes (15:00)"),
    ("03:00", "Hong Kong closes; London and Frankfurt open"),
]


def minutes(hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    return h * 60 + m


def night_minute(et) -> np.ndarray:
    """Minutes since 21:00 ET (night session clock), so the night is one continuous axis."""
    m = et.dt.hour * 60 + et.dt.minute + et.dt.second / 60
    return np.where(m >= 21 * 60, m - 21 * 60, m + 3 * 60)


def to_session(hhmm: str) -> float:
    m = minutes(hhmm)
    return m - 21 * 60 if m >= 21 * 60 else m + 3 * 60


def load_grid() -> pd.DataFrame:
    parts = []
    for f in sorted(GRID.glob("night_*.csv")):
        d = pd.read_csv(f, usecols=["ts_ns", "ticker", "mid"])
        d["night"] = f.stem.split("_")[-1]
        parts.append(d)
    d = pd.concat(parts)
    d = d[d.mid.notna()].sort_values(["night", "ticker", "ts_ns"])
    d["r2"] = d.groupby(["night", "ticker"]).mid.transform(lambda x: np.log(x).diff() ** 2)
    et = pd.to_datetime(d.ts_ns, utc=True).dt.tz_convert("America/New_York")
    d["tmin"] = night_minute(et)
    return d.dropna(subset=["r2"])


def log_ratio(d: pd.DataFrame, t: float) -> pd.Series:
    """Per stock-night log(RV after / RV before) around session minute t."""
    before = d[(d.tmin >= t - WINDOW_MIN) & (d.tmin < t)].groupby(["night", "ticker"]).r2.sum()
    after = d[(d.tmin >= t) & (d.tmin < t + WINDOW_MIN)].groupby(["night", "ticker"]).r2.sum()
    both = pd.concat([before, after], axis=1, keys=["b", "a"]).dropna()
    both = both[(both.b > 0) & (both.a > 0)]
    return np.log(both.a / both.b)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 170)
    d = load_grid()
    event_times = {to_session(t) for t, _ in EVENTS}
    # Placebos: round times (:00, :30) with no event within 15 minutes.
    placebo_t = [t for t in np.arange(30, 6 * 60 + 45, 30)
                 if all(abs(t - e) >= 15 for e in event_times) and t + WINDOW_MIN <= 6 * 60 + 50]
    placebo = pd.concat([log_ratio(d, t) for t in placebo_t])
    names = [f"{(21 * 60 + int(t)) // 60 % 24:02d}:{int(t) % 60:02d}" for t in placebo_t]
    print(f"placebo = round times with no event {names}: mean vol change {np.expm1(placebo.mean()):+.0%}")

    rows = []
    for hhmm, name in EVENTS:
        lr = log_ratio(d, to_session(hhmm))
        # Is the event's ratio bigger than the placebo distribution? (Mann-Whitney), and
        # per night: average over stocks, then paired across nights vs placebo average.
        mw = stats.mannwhitneyu(lr, placebo, alternative="two-sided")
        by_night = lr.groupby(level="night").mean()
        rows.append({"time_et": hhmm, "event": name, "n": len(lr), "vol_change": np.expm1(lr.mean()),
                     "excess_vs_placebo": np.expm1(lr.mean() - placebo.mean()),
                     "nights_up": int((by_night > placebo.mean()).sum()), "nights": len(by_night),
                     "p_vs_placebo": mw.pvalue})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "scheduled_events.csv", index=False)
    print("\nVolatility in the 5 min after vs. before each event (median stock-night), relative to placebo:")
    out = res.copy()
    out["vol_change"] = out.vol_change.map("{:+.0%}".format)
    out["excess_vs_placebo"] = out.excess_vs_placebo.map("{:+.0%}".format)
    out["p_vs_placebo"] = out.p_vs_placebo.map("{:.1e}".format)
    print(out.to_string(index=False))

    # Which stocks react most to the biggest event?
    top = res.loc[res.excess_vs_placebo.idxmax()]
    lr = log_ratio(d, to_session(top.time_et))
    print(f"\nBy stock at {top.time_et} ET ({top.event}): volatility change after vs before")
    print(np.expm1(lr.groupby(level="ticker").mean()).sort_values(ascending=False).map("{:+.0%}".format)
          .to_string())

    # Toxic-trade rate around events (trade dataset, label = market maker lost after 10 s).
    parts = []
    for f in sorted(TRADES.glob("night_*.csv")):
        t = pd.read_csv(f, usecols=["ts_ns", "dir", "mid", "mid_10s", "spread_bps"])
        parts.append(t)
    t = pd.concat(parts).dropna()
    t["toxic"] = (t.spread_bps / 2 - t.dir * (t.mid_10s - t.mid) / t.mid * 1e4 < 0).astype(int)
    t["tmin"] = night_minute(pd.to_datetime(t.ts_ns, utc=True).dt.tz_convert("America/New_York"))
    print("\nToxic-trade rate, 5 min before -> after each event (all 20 stocks, 10 nights):")
    for hhmm, name in EVENTS:
        e = to_session(hhmm)
        b = t[(t.tmin >= e - WINDOW_MIN) & (t.tmin < e)].toxic
        a = t[(t.tmin >= e) & (t.tmin < e + WINDOW_MIN)].toxic
        if len(a) and len(b):
            z = stats.chi2_contingency([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]).pvalue
            print(f"  {hhmm}  {b.mean():.1%} ({len(b):>5}) -> {a.mean():.1%} ({len(a):>5})  p={z:.3f}  {name}")


if __name__ == "__main__":
    main()
