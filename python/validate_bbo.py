"""Validate the C++ order book against Databento's independently produced bid/ask data.

The replay tool samples each book's best bid/ask once a minute; Databento's bbo-1m schema
samples the same thing from their own book. If our reconstruction is right, they match.
Small differences are expected right at minute boundaries, because we sample on the
exchange timestamp (ts_event) while Databento samples on its receive timestamp (ts_recv).

Usage:
    python3 python/validate_bbo.py data/processed/replay_bbo_2026-12-17.csv
"""

import argparse
import glob
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REF_GLOB = str(ROOT / "data" / "raw" / "xnas_bbo1m_all" / "*" / "*.bbo-1m.dbn.zst")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("replay_csv", type=Path)
    args = p.parse_args()

    mine = pd.read_csv(args.replay_csv)
    ref = db.DBNStore.from_file(glob.glob(REF_GLOB)[0]).to_df(map_symbols=False).reset_index()
    ref["ts_ns"] = ref["ts_recv"].astype("int64")
    ref = ref[ref["ts_ns"].between(mine["ts_ns"].min(), mine["ts_ns"].max())]
    ref = ref[ref["instrument_id"].isin(mine["instrument_id"].unique())]

    m = mine.merge(ref[["ts_ns", "instrument_id", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]],
                   on=["ts_ns", "instrument_id"], how="inner")

    def side_match(px, ref_px, sz, ref_sz):
        both_empty = px.isna() & (ref_px.isna() | (ref_sz == 0))
        same = np.isclose(px, ref_px, atol=1e-6) & (sz == ref_sz)
        return both_empty | same

    m["bid_ok"] = side_match(m.bid_px, m.bid_px_00, m.bid_sz, m.bid_sz_00)
    m["ask_ok"] = side_match(m.ask_px, m.ask_px_00, m.ask_sz, m.ask_sz_00)
    m["px_ok"] = (np.isclose(m.bid_px, m.bid_px_00, atol=1e-6) | (m.bid_px.isna() & m.bid_px_00.isna())) & \
                 (np.isclose(m.ask_px, m.ask_px_00, atol=1e-6) | (m.ask_px.isna() & m.ask_px_00.isna()))

    print(f"samples compared:            {len(m):,} ({m.instrument_id.nunique()} instruments, "
          f"{m.ts_ns.nunique()} minutes)")
    print(f"best bid AND ask prices match: {m.px_ok.mean():.3%}")
    print(f"prices AND sizes match:        {(m.bid_ok & m.ask_ok).mean():.3%}")
    bad = m[~(m.bid_ok & m.ask_ok)]
    if len(bad):
        print("\nworst instruments (mismatch rate):")
        print(bad.groupby("ticker").size().div(m.groupby("ticker").size()).dropna()
                 .sort_values(ascending=False).head(5).map("{:.2%}".format).to_string())
        print("\nexamples:")
        print(bad.head(5)[["ts_ns", "ticker", "bid_px", "bid_px_00", "bid_sz", "bid_sz_00",
                           "ask_px", "ask_px_00", "ask_sz", "ask_sz_00"]].to_string(index=False))


if __name__ == "__main__":
    main()
