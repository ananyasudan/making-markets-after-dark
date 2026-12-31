"""Draw assets/demo.png: a market maker trading a made-up session (no market data needed).

    python3 examples/plot_demo.py
"""

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "build" / "python"), str(ROOT / "python")]
import omm  # noqa: E402
from synthetic import SESSION_START_NS, write_session  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#5a6472", "#e6e6e6"
WINDOW = (13, 17)  # minutes shown


def minutes(ns: pd.Series) -> pd.Series:
    return (ns - SESSION_START_NS) / 60e9


mbo, symbols = write_session(ROOT / "data" / "synthetic", seed=7, minutes=60)
bbo_csv = mbo.with_name("bbo.csv")
subprocess.run([str(ROOT / "build" / "replay"), str(mbo), "--symbols", str(symbols), "--bbo-out", str(bbo_csv),
                "--interval-ms", "1000"], check=True, capture_output=True)
bbo = pd.read_csv(bbo_csv)
bbo["t"], bbo["mid"] = minutes(bbo.ts_ns), (bbo.bid_px + bbo.ask_px) / 2

res = omm.backtest(str(mbo), str(symbols), ["DEMO"], start_utc="02:01", end_utc="02:55", with_fills=True)
fills = pd.DataFrame(res["fills"])
fills["t"] = minutes(fills.ts_ns)
fills["position"] = (fills.qty * fills.side.map({"B": 1, "S": -1})).cumsum()

plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.edgecolor": GRID, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, height_ratios=[2.2, 1])
view = bbo[bbo.t.between(*WINDOW)]
top.plot(view.t, view.mid, color="#8b95a1", lw=1.6, label="Mid price", zorder=1)
for side, color, marker, label in (("B", BLUE, "^", "We bought"), ("S", ORANGE, "v", "We sold")):
    f = fills[(fills.side == side) & fills.t.between(*WINDOW)]
    top.scatter(f.t, f.price, s=62, color=color, marker=marker, edgecolor="white", linewidth=1.2, label=label, zorder=2)
top.set_ylabel("Price ($)")
top.yaxis.set_major_formatter("{x:.2f}")
top.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1.0), borderaxespad=0.2)
bottom.step(fills.t, fills.position, where="post", color=INK, lw=1.6)
bottom.axhline(0, color="#9aa5b1", lw=1)
bottom.set(ylabel="Shares held", xlabel="Minutes into the session", xlim=WINDOW, xticks=range(WINDOW[0], WINDOW[1] + 1), ylim=(-620, 620), yticks=[-500, 0, 500])
for ax in (top, bottom):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("A simulated market maker on randomly generated data", x=0.012, ha="left", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(ROOT / "assets" / "demo.png", dpi=150, facecolor="white")
print("wrote assets/demo.png")
