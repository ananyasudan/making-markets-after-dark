"""Convert CME futures tbbo files to a small CSV the C++ backtester reads: ts_ns,mid.

One file per night: data/processed/futures/nq_night_<date>.csv, Nasdaq-100 (NQ) only,
rows only where the mid changes. Uses the volume-leading file (glbx_tbbo_v0_*) when present,
else the front-month file.

    python3 python/convert_futures.py
"""

from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "futures"
OUT = ROOT / "data" / "processed" / "futures"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nights = sorted({p.name.split("_night_")[1][:10] for p in RAW.glob("glbx_tbbo*_night_*.dbn.zst")})
    for n in nights:
        f = RAW / f"glbx_tbbo_v0_night_{n}.dbn.zst"
        if not f.exists():
            f = RAW / f"glbx_tbbo_night_{n}.dbn.zst"
        d = db.DBNStore.from_file(f).to_df(pretty_ts=False)  # integer UTC nanoseconds
        d = d[d.symbol.str.startswith("NQ")]
        mid = ((d.bid_px_00 + d.ask_px_00) / 2).to_numpy()
        ts = d.ts_event.to_numpy().astype("int64")
        order = np.argsort(ts, kind="stable")
        ts, mid = ts[order], mid[order]
        ok = np.isfinite(mid) & (mid > 0)
        ts, mid = ts[ok], mid[ok]
        keep = np.r_[True, mid[1:] != mid[:-1]]
        out = OUT / f"nq_night_{n}.csv"
        pd.DataFrame({"ts_ns": ts[keep], "mid": mid[keep]}).to_csv(out, index=False, float_format="%.4f")
        print(f"{n}: {keep.sum():,} mid changes from {f.name}")


if __name__ == "__main__":
    main()
