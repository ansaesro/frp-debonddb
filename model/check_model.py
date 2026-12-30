"""Step 1. Before simulating: what the tests say about the inputs of the beam model, and whether it responds as they do.

    python model/check_model.py  # about 1.5 min

Writes results/calibration.json (bond energy and crack spacing, measured against calculated) and results/response.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from frpmodel.calibration import energy_factor, spacing_factor
from frpmodel.validation import database_table, slope_within

RESULTS = HERE / "results"
PARAMETERS = {"a_d": "shear span / effective depth", "h_mm": "beam depth", "K": "laminate stiffness", "bf_b": "laminate width / beam width",
              "fc_cyl_MPa": "concrete strength", "rho": "steel ratio"}
MODELS = {"fib": "fib Bulletin 90 method", "strip": "strip between two cracks", "whole": "whole beam"}


def main():
    RESULTS.mkdir(exist_ok=True)
    c = dict(energy_factor=energy_factor(), spacing_factor=spacing_factor())
    (RESULTS / "calibration.json").write_text(json.dumps(json.loads(json.dumps(c), parse_float=lambda x: float(f"{float(x):.6g}")), indent=1) + "\n", encoding="utf8")
    t = database_table(tuple(MODELS))
    r = pd.DataFrame([dict(parameter=name, model=text, **slope_within(t, column, k)) for column, name in PARAMETERS.items() for k, text in MODELS.items()])
    r.to_csv(RESULTS / "response.csv", index=False, float_format="%.3g")
    print(f"bond energy of the joints / general law: {c['energy_factor']['mean']:.2f}   crack spacing, measured / calculated: {c['spacing_factor']['factor']:.2f}")
    print(r.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
