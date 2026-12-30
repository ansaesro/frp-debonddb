"""Tests used to check the model: the FRP-DebondDB beams and two small tables with beams that need more detail."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NEEDED = ["b_mm", "h_mm", "d_mm", "shear_span_mm", "As_mm2", "fy_MPa", "fc_cyl_MPa", "tf_mm", "bf_mm", "Ef_GPa", "M_u_kNm"]
BAD_FLAGS = ("FRP_BEYOND_RUPTURE|GEOMETRY_IMPOSSIBLE|STEEL_MODULUS_OUT_OF_RANGE|SOURCE_INTERNAL_CONFLICT|"
             "SOURCE_ROW_SHIFT|SHEAR_SPAN_PLACEHOLDER")


def tensile_strength(fcm):
    """Mean tensile strength from the mean cylinder strength (Eurocode 2)."""
    return 0.3 * max(fcm - 8, 6) ** (2 / 3)


def ic_beams():
    """Beams with externally bonded FRP, without anchorage, that failed by intermediate crack debonding."""
    v = pd.read_csv(ROOT / "data/processed/beams.csv", low_memory=False)
    v = v[v.is_canonical & ~v.is_control & (v.technique == "EBR") & (v.anchorage == "none") & (v.failure_class == "IC")
          & v[NEEDED].notna().all(axis=1) & ~v["flags"].fillna("").str.contains(BAD_FLAGS)].reset_index(drop=True)
    v["confirmed"] = v.load_basis_grade == "A"          # the source says whether the load is the total or half of it
    return v


def beam_from_row(r):
    """Model input for a row of the database. Two, three or four equal bars are assumed: the sources do not give them."""
    nb = 2 if r.As_mm2 < 450 else 3 if r.As_mm2 < 950 else 4
    return dict(b=r.b_mm, h=r.h_mm, d=r.d_mm, a=r.shear_span_mm, As=r.As_mm2, nb=nb, phi=np.sqrt(4 * r.As_mm2 / np.pi / nb),
                Asc=np.nan_to_num(r.Asc_mm2), dc=max(r.h_mm - r.d_mm, 20), fy=r.fy_MPa,
                Es=1000 * (r.Es_GPa if 180 <= r.Es_GPa <= 220 else 200), fcm=r.fc_cyl_MPa, fctm=tensile_strength(r.fc_cyl_MPa),
                Ef=1000 * r.Ef_GPa, tf=r.tf_mm, bf=min(r.bf_mm, r.b_mm))


def rupture_strain(r, default=0.017):
    """Laminate rupture strain of a row, never above the default."""
    return min(r.ffu_MPa / (1000 * r.Ef_GPa), default) if r.ffu_MPa > 0 else default


def amade_beams():
    """The four beams of the AMADE group (Codina et al. 2023 and 2025)."""
    t = pd.read_csv(ROOT / "model/data/amade_beams.csv")
    keys = ["b", "h", "d", "a", "nb", "phi", "Asc", "dc", "fy", "Es", "fcm", "fctm", "Ef", "tf", "bf"]
    beams = {r.beam: {**{k: getattr(r, k) for k in keys}, "As": r.nb * np.pi * r.phi**2 / 4} for r in t.itertuples()}
    return t.set_index("beam"), beams


def load_distribution_beams():
    """The five full-scale beams of Fu (2016) with two, four and eight loads."""
    t = pd.read_csv(ROOT / "model/data/load_distribution_beams.csv")
    keys = ["b", "h", "d", "nb", "phi", "Asc", "dc", "fy", "Es", "fcm", "Ef", "tf", "bf"]
    beams = {}
    for r in t.itertuples():
        loads = [float(x) for x in str(r.loads_mm).split(";")]
        beams[r.beam] = {**{k: getattr(r, k) for k in keys}, "As": r.nb * np.pi * r.phi**2 / 4, "a": loads[-1],
                         "load": loads if len(loads) > 1 else "point", "fctm": tensile_strength(r.fcm)}
    return t.set_index("beam"), beams


def matthys_beams():
    """Three beams of Matthys (2000) that Chen, Teng and Chen (2011) calculated with finite elements."""
    t = pd.read_csv(ROOT / "model/data/matthys_beams.csv")
    keys = ["b", "h", "d", "a", "nb", "phi", "Asc", "dc", "fy", "Es", "fcm", "Ef", "tf", "bf"]
    beams = {r.beam: {**{k: getattr(r, k) for k in keys}, "As": r.nb * np.pi * r.phi**2 / 4, "fctm": tensile_strength(r.fcm)} for r in t.itertuples()}
    return t.set_index("beam"), beams


def reference_joints():
    """The reference joints of the database: bonded on a flat surface, unexposed, debonded and traceable."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import subsets
    sys.path.pop(0)
    J, _ = subsets.load_joints(ROOT / "data/processed")
    return subsets.reference_joints(J).reset_index(drop=True)
