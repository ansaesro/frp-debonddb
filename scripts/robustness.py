#!/usr/bin/env python3
"""Does the cross-validation result depend on the model? Seven learners, alone and on the residual of Chen & Teng (2001).

    python scripts/robustness.py      writes tables/table12_model_robustness.csv
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT, ROOT
from models import chen_teng_2001

warnings.filterwarnings("ignore")
J = pd.read_csv(OUT / "joints.csv", low_memory=False)
J["cluster"] = J.study_id.map(pd.read_csv(OUT / "studies.csv").set_index("study_id").cluster)
H = J[J.source_id == "HUA20"]  # the 855-test set on its own, with its internal repeats removed
U = H[~(H.duplicate_group.notna() & H.duplicated("duplicate_group"))]
x = np.log(U[["bc_mm", "fc_cyl_MPa", "Ef_GPa", "tf_mm", "bf_mm", "Lb_mm"]].values)
t = U.P_u_kN.values
y, g = np.log(t), U.cluster.values
ct = np.log(chen_teng_2001(U.fc_cyl_MPa, U.Ef_GPa, U.tf_mm, U.bf_mm, U.bc_mm, U.Lb_mm)[0])
M = {
    "Gradient boosting": GradientBoostingRegressor(n_estimators=400, learning_rate=.05, max_depth=4, subsample=.8, random_state=0),
    "Gradient boosting, regularised": GradientBoostingRegressor(n_estimators=150, learning_rate=.05, max_depth=2, min_samples_leaf=25, subsample=.6, random_state=0),
    "Histogram boosting, monotonic": HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=25, monotonic_cst=[1] * 6, random_state=0),
    "Random forest, 15 tests per leaf": RandomForestRegressor(400, min_samples_leaf=15, max_features=.5, n_jobs=-1, random_state=0),
    "Extremely randomised trees": ExtraTreesRegressor(400, n_jobs=-1, random_state=0),
    "Gaussian process": make_pipeline(StandardScaler(), GaussianProcessRegressor(ConstantKernel(1.) * RBF([1.] * 6) + WhiteKernel(.02), normalize_y=True, random_state=0)),
    "Power law": make_pipeline(StandardScaler(), Ridge(1.)),
}
score = lambda p: round(r2_score(t, np.exp(p)), 3)
rows = []
for n, m in M.items():
    rows.append(dict(model=n, random_split=score(cross_val_predict(m, x, y, cv=KFold(10, shuffle=True, random_state=0))), studies_held_out=score(cross_val_predict(m, x, y, cv=GroupKFold(10), groups=g)),
                     on_mechanical_residual_studies_held_out=score(ct + cross_val_predict(m, x, y - ct, cv=GroupKFold(10), groups=g))))
q = np.zeros(len(t))
for tr, te in GroupKFold(10).split(x, y, g):
    q[te] = ct[te] + np.mean(y[tr] - ct[tr])
rows.append(dict(model="Chen & Teng 2001, one factor", random_split=None, studies_held_out=score(q), on_mechanical_residual_studies_held_out=None))
r = pd.DataFrame(rows)
r.to_csv(ROOT / "tables" / "table12_model_robustness.csv", index=False)
print(r.to_string(index=False))
