"""Error types on the ten EQs with the lowest BA under each with-context condition (2026-11-13).

Supports one clause in Section 6.4: on the EQs with the lowest BA, most errors were unsupported
answers. BA per EQ is computed over the answers of the ten LLMs for the 14 devices (140 answers),
against the matched ground truth. Existing answers only.

Run from this folder: python e4b_lowest_ba_eq_error_types_src.py
Output: code_new/derived_data/revision_2026nov/e4/e4b_lowest_ba_eq_error_types.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from iotqa import common as rc

warnings.filterwarnings("ignore")
df = rc.load_cases()
out = []
for c in rc.WITH_CONTEXT:
    gtc = rc.gt_col(rc.matched_ref(c))
    rows = []
    for q, g in df.groupby("q_idx"):
        gt = np.concatenate([g[gtc].to_numpy()] * len(rc.MODELS))
        pr = np.concatenate([g[rc.pred_col(c, m)].to_numpy() for m in rc.MODELS])
        et = rc.error_type(gt, pr)
        rows.append(dict(condition=c, q_idx=q, ba=rc.balanced_accuracy(gt, pr),
                         n_devices_gt_unknown=int((g[gtc] == rc.UNK).sum()), n_errors=int((et != "correct").sum()),
                         n_unsupported=int(np.isin(et, ["unsupported_yes", "unsupported_no"]).sum()),
                         n_missed=int((et == "missed").sum()), n_opposite=int((et == "opposite").sum())))
    t = pd.DataFrame(rows).sort_values("ba").head(10)
    print(c, "unsupported share of errors on the 10 lowest-BA EQs: %.1f%%" % (100 * t.n_unsupported.sum() / t.n_errors.sum()))
    out.append(t)
pd.concat(out).round(4).to_csv(rc.DERIVED_ROOT / "error_types" / "e4b_lowest_ba_eq_error_types.csv", index=False)
