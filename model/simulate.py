"""Step 2. Simulate the beams of the parametric study.

    python model/simulate.py            # 16,384 beams to learn from and 2,048 to test: about 15 min with two cores
    python model/simulate.py --check 64 # repeats 64 beams of each set and compares them with the saved file

The work is saved in blocks in model/.cache, so an interrupted run goes on where it stopped.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from frpmodel.study import RANGES, SEED_TEST, SEED_TRAIN, sample, simulate_all

SETS = {"train": (16384, SEED_TRAIN), "test": (2048, SEED_TEST)}
FILE, BLOCK = HERE / "results/simulations.csv", 1024
OUTPUTS = ["strain", "M", "strip", "strain_crushing", "M_crushing", "M_yield"]


def run():
    code = b"".join((HERE / "frpmodel" / f).read_bytes() for f in ("bond.py", "beam.py", "study.py"))
    cache = HERE / ".cache" / hashlib.sha256(code).hexdigest()[:12]          # another folder if the model changes
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for name, (n, seed) in SETS.items():
        params = sample(n, seed)
        for i in range(0, n, BLOCK):
            f = cache / f"{name}_{i:05d}.csv"
            if not f.exists():
                simulate_all(params[i:i + BLOCK]).to_csv(f, index=False, float_format="%.10g")
                print(f"{name}: {i + BLOCK} of {n}", flush=True)
            parts.append(pd.read_csv(f).assign(set=name))
    t = pd.concat(parts, ignore_index=True)
    t.insert(0, "id", np.arange(1, len(t) + 1))
    t[["id", "set", *RANGES, *OUTPUTS]].to_csv(FILE, index=False, float_format="%.6g")
    print("saved", FILE.name, len(t))


def check(n):
    saved = pd.read_csv(FILE)
    worst = 0.0
    for name, (total, seed) in SETS.items():
        rows = np.random.default_rng(0).choice(total, n, replace=False)
        again = simulate_all(sample(total, seed).iloc[rows])
        old = saved[saved.set == name].iloc[rows].reset_index(drop=True)
        for c in [*RANGES, *OUTPUTS]:
            worst = max(worst, float(np.max(np.abs(again[c] - old[c]) / np.maximum(np.abs(old[c]), 1e-9))))
    print(f"{2 * n} beams repeated. Largest relative difference with the saved file: {worst:.1e}")
    return worst


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--check", type=int, default=0)
    n = a.parse_args().check
    if n:
        sys.exit(check(n) > 1e-4)
    run()
