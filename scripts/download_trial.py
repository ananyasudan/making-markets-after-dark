"""Download the week-1 trial dataset from Databento.

Step 1 (prices everything, asks once, then buys):
    python3 scripts/download_trial.py                 # daytime comparison: top 5
    python3 scripts/download_trial.py --day-top 20    # daytime comparison: top 20
Step 2 (later, fetches the large batch jobs once Databento has prepared them):
    python3 scripts/download_trial.py --fetch

Small requests download directly. Large ones (over ~2 GB) go through Databento's batch
service, which prepares files on their side; run --fetch to download them when ready.

Everything is saved under data/raw/ (gitignored: the data is licensed and must not be
committed). Files that already exist are skipped, so re-running never pays twice.
"""

import argparse
import datetime as dt
import json
import os
import sys
import warnings
from pathlib import Path

import databento as db
import pandas as pd

warnings.filterwarnings("ignore", message=".*synthetic snapshot.*")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
JOBS_FILE = RAW / "batch_jobs.json"
RANKING = ROOT / "data" / "universe" / "overnight_ranking.csv"

FIRST_NIGHT, LAST_NIGHT = dt.date(2026, 12, 6), dt.date(2026, 12, 17)  # Nasdaq overnight launch -> last full night
DAY_SESSIONS = ["2026-12-15", "2026-12-16"]  # full days for the day-vs-night ML comparison


def get_key() -> str:
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        path = Path.home() / ".databento_key"
        if path.exists():
            key = path.read_text().strip()
    if not key:
        sys.exit("No API key: set DATABENTO_API_KEY or create ~/.databento_key")
    return key


def nights(first: dt.date, last: dt.date):
    """Nasdaq night sessions, Sun-Thu nights: 9pm-4am ET = 02:00-09:00 UTC (winter)."""
    d = first
    while d <= last:
        if d.weekday() in (6, 0, 1, 2, 3):
            nxt = d + dt.timedelta(days=1)
            yield d, f"{nxt}T02:00:00Z", f"{nxt}T09:00:00Z"
        d += dt.timedelta(days=1)


def build_requests(top100: list, day_syms: list) -> list:
    """Each request: dict(name, dataset, schema, symbols, start, end, file, mode)."""
    reqs = []
    for night, start, end in nights(FIRST_NIGHT, LAST_NIGHT):
        reqs.append(dict(name=f"Nasdaq top-100 order book, night of {night}", dataset="XNAS.ITCH",
                         schema="mbo", symbols=top100, start=start, end=end,
                         file=f"xnas_mbo_top100_night_{night}.dbn.zst", mode="direct"))
        reqs.append(dict(name=f"Nasdaq all-stock trades+bid/ask, night of {night}", dataset="XNAS.ITCH",
                         schema="tbbo", symbols="ALL_SYMBOLS", start=start, end=end,
                         file=f"xnas_tbbo_all_night_{night}.dbn.zst", mode="direct"))
    for day in DAY_SESSIONS:
        nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).date()
        n = len(day_syms)
        reqs.append(dict(name=f"Nasdaq top-{n} order book, full day {day}", dataset="XNAS.ITCH",
                         schema="mbo", symbols=day_syms, start=day, end=str(nxt),
                         file=f"xnas_mbo_top{n}_day_{day}.dbn.zst", mode="direct"))
    reqs.append(dict(name="Blue Ocean all-stock bid/ask each minute, Aug 2025 - Dec 2026",
                     dataset="OCEA.MEMOIR", schema="bbo-1m", symbols="ALL_SYMBOLS",
                     start="2025-08-24", end="2026-12-19", file="ocea_bbo1m_all", mode="batch"))
    reqs.append(dict(name="Nasdaq all-stock bid/ask each minute, Dec 7-18 (day + night)",
                     dataset="XNAS.ITCH", schema="bbo-1m", symbols="ALL_SYMBOLS",
                     start="2026-12-07", end="2026-12-19", file="xnas_bbo1m_all", mode="batch"))
    return reqs


def load_jobs() -> dict:
    return json.loads(JOBS_FILE.read_text()) if JOBS_FILE.exists() else {}


def already_have(req: dict, jobs: dict) -> bool:
    if req["mode"] == "direct":
        return (RAW / req["file"]).exists()
    return req["file"] in jobs  # batch job already submitted


def buy(client, day_top: int) -> None:
    ranking = pd.read_csv(RANKING)
    top100 = ranking["ticker"].head(100).tolist()
    day_syms = ranking["ticker"].head(day_top).tolist()
    jobs = load_jobs()
    reqs = [r for r in build_requests(top100, day_syms) if not already_have(r, jobs)]
    if not reqs:
        print("Everything is already downloaded or submitted. Run with --fetch for batch jobs.")
        return

    print("Pricing (free)...\n")
    total = total_gb = 0.0
    for r in reqs:
        q = dict(dataset=r["dataset"], schema=r["schema"], symbols=r["symbols"], start=r["start"], end=r["end"])
        r["cost"] = client.metadata.get_cost(**q)
        r["gb"] = client.metadata.get_billable_size(**q) / 1e9
        total += r["cost"]
        total_gb += r["gb"]
    groups = {}
    for r in reqs:
        key = r["name"].split(", night of")[0].split(", full day")[0]
        groups.setdefault(key, [0, 0.0, 0.0])
        groups[key][0] += 1
        groups[key][1] += r["cost"]
        groups[key][2] += r["gb"]
    print(f"  {'Item':<66} {'files':>5}  {'GB*':>7}  {'cost':>8}")
    for key, (n, cost, gb) in groups.items():
        print(f"  {key:<66} {n:>5}  {gb:>7.2f}  ${cost:>7.2f}")
    print(f"\n  TOTAL: {total_gb:.1f} GB*, ${total:.2f}")
    print("  * billed (uncompressed) size; files on disk are compressed, roughly 1/4-1/3 of this")

    if input("\nBuy all of the above? This spends credit/money. Type 'yes' to confirm: ").strip().lower() != "yes":
        print("Cancelled. Nothing was bought.")
        return

    RAW.mkdir(parents=True, exist_ok=True)
    for r in reqs:
        if r["mode"] == "direct":
            print(f"Downloading: {r['name']} (${r['cost']:.2f})")
            # Write to a .part file and rename only when complete, so an interrupted
            # download is retried next run instead of being mistaken for a finished file.
            part = RAW / (r["file"] + ".part")
            client.timeseries.get_range(dataset=r["dataset"], schema=r["schema"], symbols=r["symbols"],
                                        start=r["start"], end=r["end"], path=part)
            part.rename(RAW / r["file"])
        else:
            print(f"Submitting batch job: {r['name']} (${r['cost']:.2f})")
            job = client.batch.submit_job(dataset=r["dataset"], schema=r["schema"], symbols=r["symbols"],
                                          start=r["start"], end=r["end"], encoding="dbn",
                                          compression="zstd", split_duration="month")
            jobs[r["file"]] = job["id"]
            JOBS_FILE.write_text(json.dumps(jobs, indent=2))
    print("\nDone. Batch jobs take a while to prepare; run with --fetch later to download them.")


def fetch(client) -> None:
    jobs = load_jobs()
    if not jobs:
        print("No batch jobs submitted yet.")
        return
    states = {j["id"]: j["state"] for j in client.batch.list_jobs(states="queued,processing,done,expired")}
    for name, job_id in jobs.items():
        out = RAW / name
        state = states.get(job_id, "unknown")
        if out.exists() and any(out.rglob("*.dbn.zst")):
            print(f"{name}: already downloaded")
        elif state == "done":
            print(f"{name}: downloading...")
            client.batch.download(job_id=job_id, output_dir=out)
            print(f"{name}: saved to {out}")
        else:
            print(f"{name}: {state} (try again later)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="download finished batch jobs")
    parser.add_argument("--day-top", type=int, default=5,
                        help="how many top stocks get full-day order books for the day-vs-night comparison")
    args = parser.parse_args()
    client = db.Historical(get_key())
    fetch(client) if args.fetch else buy(client, args.day_top)


if __name__ == "__main__":
    main()
