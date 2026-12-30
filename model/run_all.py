"""Repeats the whole numerical study from the database: checks, simulations, training, analysis and tests.

    python model/run_all.py            # about 3 h with two cores, most of it for the simulations
    python model/run_all.py --compare  # only compares the files in model/results with the ones saved in the repository

At the end it says how much every result differs from the one saved in the last commit.
"""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def numbers(x):
    """All the numbers inside a JSON value, in order."""
    if isinstance(x, dict):
        return [n for v in x.values() for n in numbers(v)]
    return [n for v in x for n in numbers(v)] if isinstance(x, list) else [x] if isinstance(x, float) else []


def compare():
    """Largest difference of every result with the version saved in the last commit, compared with the largest value of its column."""
    print("--- comparison with the saved results", flush=True)
    for f in sorted(p for p in (HERE / "results").iterdir() if p.suffix in (".csv", ".json")):
        saved = subprocess.run(["git", "show", f"HEAD:./results/{f.name}"], cwd=HERE, capture_output=True)
        if saved.returncode:
            print(f"{f.name:22s} is not in the last commit")
        elif saved.stdout.replace(b"\r\n", b"\n") == f.read_bytes().replace(b"\r\n", b"\n"):
            print(f"{f.name:22s} identical")
        elif f.suffix == ".json":
            a, b = (np.array(numbers(json.loads(t))) for t in (saved.stdout, f.read_bytes()))
            print(f"{f.name:22s} largest difference: {np.abs(b - a).max():.1g}, with numbers up to {np.abs(a).max():.3g}" if len(a) == len(b) else f"{f.name:22s} has another size")
        else:
            a, b = pd.read_csv(io.BytesIO(saved.stdout)), pd.read_csv(f)
            if a.shape != b.shape or list(a) != list(b):
                print(f"{f.name:22s} has other rows or columns")
                continue
            d = {c: float(np.nanmax(np.abs(b[c] - a[c])) / max(np.nanmax(np.abs(a[c])), 1e-9)) for c in a if a[c].dtype.kind == "f" and a[c].notna().any()}
            worst = max(d, key=d.get) if d else ""
            print(f"{f.name:22s} largest difference: {100 * d[worst]:.2g} % of the largest value of {worst}" if d else f"{f.name:22s} different text")


def main():
    for step in ("check_model.py", "simulate.py", "train.py", "analyse.py", "fem/explicit.py"):
        print(f"--- {step}", flush=True)
        subprocess.run([sys.executable, str(HERE / step)], check=True)
    print("--- tests", flush=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q", str(HERE / "tests")], check=True)


if __name__ == "__main__":
    if "--compare" not in sys.argv:
        main()
    compare()
