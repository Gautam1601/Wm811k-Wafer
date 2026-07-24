#!/usr/bin/env python3
"""Generate a synthetic, schema-identical stand-in for LSWMD.pkl.

Use this only to smoke-test the pipeline when you don't yet have the real
WM811K dataset downloaded. See README §2 for how to get the real data, and
README §8 for what "validated against synthetic data" does and does not mean.

Usage:
    python scripts/generate_synthetic_wm811k.py --out data/raw/LSWMD.pkl --n-wafers 1500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.synthetic_data import generate_synthetic_wm811k  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw/LSWMD.pkl", help="Output pickle path")
    parser.add_argument("--n-wafers", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate_synthetic_wm811k(n_wafers=args.n_wafers, seed=args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out_path)

    print(f"Wrote {len(df)} synthetic wafers to {out_path}")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
