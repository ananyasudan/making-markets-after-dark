"""Convert, replay and validate every order-book file; print one summary table.

For each MBO file in data/raw/: convert to .mbo (if not done), replay it through the C++
engine (sampling best bid/ask every minute), and compare with Databento's bbo-1m data.

    python3 python/validate_all.py
"""

import glob
import re
import subprocess
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

from convert_mbo import convert

ROOT = Path(__file__).resolve().parent.parent
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
REPLAY = ROOT / "build" / "replay"
REF_GLOB = str(RAW / "xnas_bbo1m_all" / "*" / "*.bbo-1m.dbn.zst")


def run_replay(mbo: Path, symbols: Path, bbo_csv: Path) -> dict:
    out = subprocess.run([str(REPLAY), str(mbo), "--symbols", str(symbols), "--bbo-out", str(bbo_csv)],
                         capture_output=True, text=True, check=True).stdout
    grab = lambda pat: int(re.search(pat, out).group(1))
    return {
        "messages": grab(r"messages:\s+(\d+)"),
        "msgs_per_sec_M": float(re.search(r"\(([\d.]+) million messages/s\)", out).group(1)),
        "unknown": grab(r"unknown order ids:\s+(\d+)"),
        "dup_adds": grab(r"duplicate adds:\s+(\d+)"),
        "oversized": grab(r"oversized cancels:\s+(\d+)"),
        "crossed": grab(r"crossed/locked after an event:\s+(\d+)"),
    }


def load_reference(instrument_ids: set) -> pd.DataFrame:
    """Databento bbo-1m rows for the given instruments, read in chunks to save memory."""
    store = db.DBNStore.from_file(glob.glob(REF_GLOB)[0])
    ids = np.array(sorted(instrument_ids), dtype=np.uint32)
    parts = []
    for a in store.to_ndarray(count=5_000_000):
        a = a[np.isin(a["instrument_id"], ids)]
        parts.append(pd.DataFrame({
            "ts_ns": a["ts_recv"].astype(np.int64), "instrument_id": a["instrument_id"],
            "ref_bid_px": a["bid_px_00"], "ref_ask_px": a["ask_px_00"],
            "ref_bid_sz": a["bid_sz_00"], "ref_ask_sz": a["ask_sz_00"],
        }))
    ref = pd.concat(parts, ignore_index=True)
    undef = np.iinfo(np.int64).max
    for side in ("bid", "ask"):
        px = ref[f"ref_{side}_px"]
        ref[f"ref_{side}_px"] = np.where(px == undef, np.nan, px / 1e9)
    return ref


def compare(bbo_csv: Path, ref: pd.DataFrame) -> dict:
    mine = pd.read_csv(bbo_csv)
    m = mine.merge(ref, on=["ts_ns", "instrument_id"], how="inner")

    def ok(side):
        px, rpx = m[f"{side}_px"], m[f"ref_{side}_px"]
        sz, rsz = m[f"{side}_sz"], m[f"ref_{side}_sz"]
        empty = px.isna() & (rpx.isna() | (rsz == 0))
        px_ok = empty | np.isclose(px, rpx, atol=1e-6)
        return px_ok, empty | (np.isclose(px, rpx, atol=1e-6) & (sz == rsz))

    bpx, bfull = ok("bid")
    apx, afull = ok("ask")
    return {"samples": len(m), "price_match": (bpx & apx).mean(), "full_match": (bfull & afull).mean()}


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW.glob("xnas_mbo_*.dbn.zst"))
    rows, csvs = [], []
    for src in files:
        stem = src.name.removesuffix(".dbn.zst")
        mbo, sym = PROC / f"{stem}.mbo", PROC / f"{stem}.symbols.csv"
        if not mbo.exists():
            convert(src)
        bbo_csv = PROC / f"replay_bbo_{stem}.csv"
        print(f"replaying {stem} ...", flush=True)
        r = run_replay(mbo, sym, bbo_csv)
        r["file"] = stem.replace("xnas_mbo_", "")
        rows.append(r)
        csvs.append(bbo_csv)

    print("\nloading Databento reference bid/ask ...", flush=True)
    ids = set()
    for c in csvs:
        ids |= set(pd.read_csv(c, usecols=["instrument_id"])["instrument_id"].unique())
    ref = load_reference(ids)
    for r, c in zip(rows, csvs):
        r.update(compare(c, ref))

    df = pd.DataFrame(rows).set_index("file")
    df["price_match"] = df["price_match"].map("{:.3%}".format)
    df["full_match"] = df["full_match"].map("{:.3%}".format)
    pd.set_option("display.width", 200)
    print("\n" + df[["messages", "msgs_per_sec_M", "unknown", "dup_adds", "oversized", "crossed",
                     "samples", "price_match", "full_match"]].to_string())


if __name__ == "__main__":
    main()
