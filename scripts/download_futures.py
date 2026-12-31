"""Download overnight CME index futures (tbbo: every trade with the best bid/ask) from Databento.

Nasdaq-100 (NQ) and S&P 500 (ES) futures, for the night session
(02:00-09:00 UTC = 9 pm - 4 am ET in winter) of the given nights. Futures react first to
unscheduled overnight news; their jumps mark when news arrived.
Shows the cost and asks for 'yes' before buying anything.

    python3 scripts/download_futures.py
    python3 scripts/download_futures.py --nights 2027-01-04,2027-01-05   # later top-ups

Contract choice: ".v.0" follows the contract with the most volume, so the series rolls before
expiry instead of staying on an expiring contract.
"""

import argparse
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import databento as db

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "futures"
DEFAULT_NIGHTS = "2026-12-06,2026-12-07,2026-12-08,2026-12-09,2026-12-10,2026-12-13,2026-12-14,2026-12-15,2026-12-16,2026-12-17"
SYMBOLS = ["NQ.v.0", "ES.v.0"]
SCHEMA = "tbbo"


def get_key() -> str:
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        path = Path.home() / ".databento_key"
        if path.exists():
            key = path.read_text().strip()
    if not key:
        sys.exit("No API key: set DATABENTO_API_KEY or create ~/.databento_key")
    return key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", default=DEFAULT_NIGHTS)
    args = ap.parse_args()
    client = db.Historical(get_key())
    jobs = []
    for n in args.nights.split(","):
        utc_day = (date.fromisoformat(n) + timedelta(days=1)).isoformat()  # night of D = UTC day D+1
        kw = dict(dataset="GLBX.MDP3", symbols=SYMBOLS, stype_in="continuous", schema=SCHEMA,
                  start=f"{utc_day}T02:00", end=f"{utc_day}T09:00")
        out = OUT / f"glbx_{SCHEMA}_v0_night_{n}.dbn.zst"
        if out.exists():
            continue
        jobs.append((n, kw, out, client.metadata.get_cost(**kw)))
    if not jobs:
        print("All requested nights are already downloaded.")
        return
    total = sum(j[3] for j in jobs)
    print(f"{len(jobs)} nights of {SCHEMA} for {', '.join(SYMBOLS)}: total ${total:.2f}")
    if input("Type 'yes' to buy and download: ").strip().lower() != "yes":
        print("Cancelled; nothing purchased.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for n, kw, out, cost in jobs:
        part = out.with_suffix(out.suffix + ".part")
        client.timeseries.get_range(**kw, path=str(part))
        part.rename(out)  # only complete files get the final name
        print(f"  {n}: ${cost:.2f} -> {out.relative_to(ROOT)}")
    print("Done.")


if __name__ == "__main__":
    main()
