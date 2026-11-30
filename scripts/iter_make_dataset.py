"""Generate the synthetic ITER REDF training set (see src/iter_ml_data.py).

Writes data/processed/iter_ml/{train,val,test}.npz (git-ignored; regenerate with this script).
EXPERIMENTAL: synthetic ITER configuration.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.iter_ml_data import FAMILIES, ForwardModel, GeneratorConfig, generate, save_dataset

OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "iter_ml"
SPLITS = {"train": (40_000, 1), "val": (4_000, 2), "test": (4_000, 3)}


def main() -> None:
    t0 = time.time()
    fm = ForwardModel()
    cfg = GeneratorConfig()
    print(f"forward model ready ({time.time() - t0:.0f}s); config {cfg}")
    for split, (n, seed) in SPLITS.items():
        data = generate(fm, n, seed, cfg)
        save_dataset(data, OUT / f"{split}.npz")
        fam = {f: int((data['family'] == f).sum()) for f in FAMILIES}
        print(f"{split}: {n} samples {fam} -> {OUT / f'{split}.npz'}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
