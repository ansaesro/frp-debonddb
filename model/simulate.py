"""Step 2. Simulate the beams of the parametric study.

    python model/simulate.py            # 8,192 beams to learn from and 2,048 to test: about 1 h 45 min with two cores
    python model/simulate.py --block 0  # only one of the 10 blocks of 1,024 beams, to share the work among computers
    python model/simulate.py --check 64 # repeats 64 beams of each set and compares them with the saved file

The work is saved in blocks in model/.cache, so an interrupted run goes on where it stopped.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from frpmodel.study import RANGES, SEED_TEST, SEED_TRAIN, failure, sample, simulate_all

SETS = {"train": (8192, SEED_TRAIN), "test": (2048, SEED_TEST)}
FILE, BLOCK = HERE / "results/simulations.csv", 1024
OUTPUTS = ["strain", "M", "concrete", "sudden", "strain_crushing", "M_crushing", "M_rupture"]
BLOCKS = [(name, i) for name, (n, _) in SETS.items() for i in range(0, n, BLOCK)]


def cache():
    """Folder of the finished blocks. It has another name if the code of the model changes."""
    code = b"".join((HERE / "frpmodel" / f).read_bytes().replace(b"\r\n", b"\n") for f in ("bond.py", "beam.py", "whole_beam.py", "study.py"))
    folder = HERE / ".cache" / hashlib.sha256(code).hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def run_block(k):
    name, i = BLOCKS[k]
    f = cache() / f"{name}_{i:05d}.csv"
    if not f.exists():
        simulate_all(sample(*SETS[name])[i:i + BLOCK]).to_csv(f, index=False, float_format="%.10g")
        print(f"block {k + 1} of {len(BLOCKS)} finished", flush=True)
    return pd.read_csv(f).assign(set=name)


def run():
    t = pd.concat([run_block(k) for k in range(len(BLOCKS))], ignore_index=True)
    t.insert(0, "id", np.arange(1, len(t) + 1))
    t[["id", "set", *RANGES, *OUTPUTS]].to_csv(FILE, index=False, float_format="%.6g")
    print("saved", FILE.name, len(t))


def check(n):
    """Difference between saved and repeated beams, in %: moment and strain at failure.

    The program decides the length of every step along the way. In another computer the last decimals are different and can
    change that decision, and with it the load a little.
    """
    saved, d = pd.read_csv(FILE), []
    for name, (total, seed) in SETS.items():
        rows = np.random.default_rng(0).choice(total, n, replace=False)
        params, old = sample(total, seed).iloc[rows], saved[saved.set == name].iloc[rows].reset_index(drop=True)
        assert np.allclose(params[list(RANGES)], old[list(RANGES)], rtol=1e-5)
        a, b = failure(old), failure(simulate_all(params))
        d.append(100 * np.abs(b[["M", "strain"]] / a[["M", "strain"]] - 1))
    d = pd.concat(d)
    equal = 100 * (d.M < 0.01).mean()
    print(f"{2 * n} beams repeated. Moment at failure: {equal:.0f} % of the beams within 0.01 %, 95 % of them within {np.percentile(d.M, 95):.2g} %, largest difference {d.M.max():.2g} %")
    return equal < 60 or np.percentile(d.M, 95) > 2


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--check", type=int, default=0)
    a.add_argument("--block", type=int, default=-1)
    a = a.parse_args()
    if a.check:
        sys.exit(int(check(a.check)))
    run_block(a.block) if a.block >= 0 else run()
