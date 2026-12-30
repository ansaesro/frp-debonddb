"""Repeats the whole numerical study from the database: checks, simulations, training, analysis and tests.

    python model/run_all.py            # about 25 min with two cores
    python model/run_all.py --compare  # only compares the files in model/results with the ones saved in the repository

At the end it says how much every result differs from the one saved in the last commit.
"""
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def compare():
    """Largest relative difference of every result with the version saved in the last commit."""
    print("--- comparison with the saved results", flush=True)
    for f in sorted(p for p in (HERE / "results").iterdir() if p.suffix in (".csv", ".json")):
        saved = subprocess.run(["git", "show", f"HEAD:./results/{f.name}"], cwd=HERE, capture_output=True)
        if saved.returncode:
            print(f"{f.name:22s} is not in the last commit")
        elif saved.stdout.replace(b"\r\n", b"\n") == f.read_bytes().replace(b"\r\n", b"\n"):
            print(f"{f.name:22s} identical")
        elif f.suffix == ".csv":
            a, b = pd.read_csv(io.BytesIO(saved.stdout)), pd.read_csv(f)
            if a.shape != b.shape or list(a) != list(b):
                print(f"{f.name:22s} has other rows or columns")
                continue
            d = {c: float(np.nanmax(np.abs(b[c] - a[c]) / np.maximum(np.abs(a[c]), 1e-9))) for c in a if a[c].dtype.kind == "f"}
            worst = max(d, key=d.get) if d else ""
            print(f"{f.name:22s} largest difference: {100 * d[worst]:.2g} % in {worst}" if d else f"{f.name:22s} different text")
        else:
            print(f"{f.name:22s} different")


def main():
    for step in ("check_model.py", "simulate.py", "train.py", "analyse.py"):
        print(f"--- {step}", flush=True)
        subprocess.run([sys.executable, str(HERE / step)], check=True)
    print("--- tests", flush=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q", str(HERE / "tests")], check=True)


if __name__ == "__main__":
    if "--compare" not in sys.argv:
        main()
    compare()
