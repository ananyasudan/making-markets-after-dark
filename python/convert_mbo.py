"""Convert Databento MBO (.dbn.zst) files into the project's flat binary format for C++.

Why a separate format: the C++ engine stays independent of any data vendor. Only this file
knows about Databento; switching providers means rewriting this converter, nothing else.

File layout (little-endian):
    8 bytes   magic  b"OMMMBO1\\0"
    8 bytes   uint64 record count
    N x 40    records (see cpp/include/omm/mbo_record.hpp, which must match MBO_DTYPE)

A <name>.symbols.csv (instrument_id,ticker) is written next to each output file.

Usage:
    python3 python/convert_mbo.py data/raw/xnas_mbo_top100_night_2026-12-17.dbn.zst
    python3 python/convert_mbo.py data/raw/xnas_mbo_top100_night_*.dbn.zst   # many files
Output goes to data/processed/.
"""

import argparse
import csv
from pathlib import Path

import databento as db
import numpy as np

MAGIC = b"OMMMBO1\0"
MBO_DTYPE = np.dtype([
    ("ts_event", "<u8"),       # exchange timestamp, ns since epoch (UTC)
    ("order_id", "<u8"),
    ("price", "<i8"),          # fixed point, 1e-9 dollars
    ("size", "<u4"),
    ("instrument_id", "<u4"),
    ("action", "u1"),          # 'A' add, 'C' cancel, 'M' modify, 'R' clear, 'T' trade, 'F' fill
    ("side", "u1"),            # 'B' bid, 'A' ask, 'N' none
    ("flags", "u1"),           # Databento flags (0x80 = last record of an event)
    ("_pad", "V5"),
])
assert MBO_DTYPE.itemsize == 40

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "processed"


def symbol_map(store: db.DBNStore) -> dict:
    """instrument_id -> ticker, from the file's symbology metadata."""
    out = {}
    for ticker, spans in store.metadata.mappings.items():
        for span in spans:
            out[int(span["symbol"])] = ticker
    return out


CHUNK = 2_000_000  # records per chunk: keeps memory use low even for 12 GB full-day files


def convert(src: Path) -> Path:
    store = db.DBNStore.from_file(src)
    if str(store.metadata.schema) not in ("mbo", "Schema.MBO"):
        raise ValueError(f"{src.name}: expected MBO data, got {store.metadata.schema}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = src.name.removesuffix(".dbn.zst")
    dst = OUT_DIR / f"{stem}.mbo"
    part = dst.with_suffix(".mbo.part")
    total = 0
    with open(part, "wb") as f:
        f.write(MAGIC)
        f.write(np.uint64(0).tobytes())  # placeholder, filled in at the end
        for raw in store.to_ndarray(count=CHUNK):
            out = np.zeros(len(raw), dtype=MBO_DTYPE)
            for field in ("ts_event", "order_id", "price", "size", "instrument_id", "flags"):
                out[field] = raw[field]
            out["action"] = raw["action"].view("u1")
            out["side"] = raw["side"].view("u1")
            out.tofile(f)
            total += len(out)
        f.seek(len(MAGIC))
        f.write(np.uint64(total).tobytes())
    part.rename(dst)

    with open(OUT_DIR / f"{stem}.symbols.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["instrument_id", "ticker"])
        for iid, ticker in sorted(symbol_map(store).items()):
            w.writerow([iid, ticker])

    print(f"{src.name}: {total:,} records -> {dst.relative_to(ROOT)}")
    return dst


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    args = p.parse_args()
    for f in args.files:
        convert(f)


if __name__ == "__main__":
    main()
