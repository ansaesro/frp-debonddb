"""Prototype of the next beam model: the whole beam with all its cracks, against the strip model used in the study.

    python model/compare_beam_models.py      # about 2 min with two cores

Writes results/whole_beam.csv. The study still uses the strip model of frpmodel/beam.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from frpmodel.database import amade_beams, beam_from_row, ic_beams, load_distribution_beams, matthys_beams, rupture_strain
from frpmodel.validation import predict, ratio
from frpmodel.whole_beam import predict_whole


def cases():
    """Group, name, beam, moment of the test (kN m), measured laminate strain (per mille) and rupture strain."""
    out = []
    A, beams = amade_beams()
    out += [("AMADE", n, v, A.P_kN[n] * v["a"] / 2000, A.strain_permille[n], 0.017) for n, v in beams.items()]
    T, beams = matthys_beams()
    out += [("Matthys", n, v, T.P_kN[n] * v["a"] / 1000, np.nan, 0.017) for n, v in beams.items()]
    F, beams = load_distribution_beams()
    out += [("Fu", n, v, F.M_kNm[n], F.strain_permille[n], 0.017) for n, v in beams.items()]
    for r in ic_beams().itertuples():
        out.append(("database, load confirmed" if r.confirmed else "database, the rest", r.record_id, beam_from_row(r), r.M_u_kNm, np.nan, rupture_strain(r)))
    return out


def compare(group, name, v, M_test, strain_test, rupture):
    s, w = predict(v, "study", rupture), predict_whole(v, rupture)
    return dict(group=group, beam=name, M_test=M_test, strain_test=strain_test, M_strip=s["M"], strain_strip=s["strain_max"], mode_strip=s["mode"],
                M_whole=w["M"], strain_whole=w["strain"], mode_whole=w["mode"])


def main():
    t = pd.DataFrame(Parallel(-1, batch_size=2)(delayed(compare)(*c) for c in cases()))
    t.to_csv(HERE / "results/whole_beam.csv", index=False, float_format="%.5g")
    base = t.group.str.startswith("database")
    print(f"{'test / model, mean and scatter':34s}{'strip model':>16s}{'whole beam':>16s}")
    for name, k in [(g, t.group == g) for g in t.group.unique()] + [("database, all", base)]:
        a, b = (ratio(t.M_test[k], t[c][k]) for c in ("M_strip", "M_whole"))
        print(f"{name + f' ({k.sum()})':34s}{a[0]:8.2f} {a[1]:4.0f} % {b[0]:8.2f} {b[1]:4.0f} %")


if __name__ == "__main__":
    main()
