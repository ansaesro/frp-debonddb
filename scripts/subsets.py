"""Subsets of joints used in the analysis."""
import pandas as pd

INPUTS = ["bc_mm", "fc_cyl_MPa", "Ef_GPa", "tf_mm", "bf_mm", "Lb_mm"]
# flags that rule a joint out of the reference set
BAD = ("NO_PRIMARY_REFERENCE|STRESS_ABOVE|STRAIN_ABOVE|THICKNESS_CONFLICT|PARAMETER_CONFLICT|SWAPPED|ANCHORED|FATIGUE|PROPERTIES_MISSING|INSTALLATION_FAILURE|FAR_FROM_MODEL|SOURCE_INTERNAL_CONFLICT")
STEPS = [("Unique tests", lambda d: d.is_canonical), ("Load on the bonded face known", lambda d: d.P_u_kN.notna()), ("All six inputs known", lambda d: d[INPUTS].notna().all(axis=1)),
         ("Bonded on a flat surface", lambda d: d.technique == "EBR"), ("Monotonic shear", lambda d: d.loading_type == "monotonic"), ("No exposure", lambda d: d.exposure == "none"),
         ("Failure by debonding", lambda d: ~d.failure_class.isin(["FRP rupture", "mixed"])), ("Original study identified and no major flag", lambda d: ~d["flags"].fillna("").str.contains(BAD) & (d.source_id != "YIN18"))]


def reference_joints(J, log=None):
    """Unique joints that can be compared with one another: bonded on a flat surface, monotonic shear, unexposed, debonded, traceable and consistent.

    Rows of one study that repeat geometry, materials and load are kept once. YIN18 studies surfaces of extreme roughness."""
    d = J
    for name, f in STEPS:
        d = d[f(d)]
        if log is not None:
            log.append((name, len(d)))
    d = d[~d.duplicated(["study_id", *INPUTS, "P_u_kN"])]
    if log is not None:
        log.append(("Repeated rows inside a study removed", len(d)))
    return d.copy()


def study_labels(S):
    """Author and year of every study, with a letter when two studies share them. ``S`` is studies.csv indexed by study_id."""
    t = (S.first_author + " " + S.year.astype(str)).str.strip()
    k = t.groupby(t).cumcount()
    return t.where(~t.duplicated(keep=False) | (S.year.astype(str) == ""), t + k.map(lambda i: chr(97 + i)))


def load_joints(out):
    J = pd.read_csv(out / "joints.csv", low_memory=False, keep_default_na=False, na_values=[""])
    S = pd.read_csv(out / "studies.csv", keep_default_na=False).set_index("study_id")
    J["flags"] = J["flags"].fillna("")
    J["notes"] = J["notes"].fillna("")
    J["cluster"] = J.study_id.map(S.cluster)
    J["short"] = J.study_id.map(study_labels(S))
    J["year"] = pd.to_numeric(J.study_id.map(S.year), errors="coerce")
    return J, S
