"""Yes/No answers of all ten LLMs on the 848 cases that neither document answers (S_unavail).

Supplements the empty-context control (E1) with the existing answers of the main evaluation
(no new queries). For each LLM and context condition: share of "Yes"/"No" answers, and the share
of "No" among them. Tests: Wilcoxon signed-rank across the ten LLMs, and an exact McNemar test per
LLM (Holm-corrected) for Manual versus Policy and Combined versus Policy.

Run from this folder: python e1_unsupported_answers_all_llms_src.py
Outputs: code_new/derived_data/revision_2026nov/e1/analysis_all_llms/
"""
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

from iotqa import common as rc

warnings.filterwarnings("ignore")
OUT = rc.DERIVED_ROOT / "empty_context" / "analysis_all_llms"
OUT.mkdir(parents=True, exist_ok=True)

df = rc.load_cases()
mask = df["gt_combined"] == rc.UNK
assert int(mask.sum()) == 848
YN = [rc.YES, rc.NO]

rows = []
for m in rc.MODELS:
    r = {"model": m}
    for c in rc.CONDITIONS:
        p = df.loc[mask, rc.pred_col(c, m)]
        yn = p.isin(YN)
        r[f"yes_no_pct_{c}"] = 100 * yn.mean()
        r[f"no_share_pct_{c}"] = 100 * (p[yn] == rc.NO).mean()
    rows.append(r)
shares = pd.DataFrame(rows).set_index("model")
shares.round(2).to_csv(OUT / "e1_yes_no_share_s_unavail_all_llms.csv")

tests = []
for a, b in [("manual", "policy"), ("combined", "policy"), ("combined", "manual"),
             ("policy", "nocontext"), ("manual", "nocontext"), ("combined", "nocontext")]:
    x, y = shares[f"yes_no_pct_{a}"], shares[f"yes_no_pct_{b}"]
    per_llm_p = []
    for m in rc.MODELS:
        ya = df.loc[mask, rc.pred_col(a, m)].isin(YN)
        yb = df.loc[mask, rc.pred_col(b, m)].isin(YN)
        per_llm_p.append(rc.mcnemar_exact(ya, yb)["p"])
    holm = rc.holm(per_llm_p)
    tests.append({"comparison": f"{a} - {b}", "median_a": x.median(), "median_b": y.median(),
                  "n_llms_a_higher": int((x > y).sum()), "wilcoxon_p": wilcoxon(x, y).pvalue,
                  "n_llms_mcnemar_holm_sig": int((holm < 0.05).sum())})
tests = pd.DataFrame(tests)
tests.round(4).to_csv(OUT / "e1_yes_no_share_s_unavail_all_llms_tests.csv", index=False)

summary = {"n_cases": int(mask.sum()), "medians": shares.median().round(1).to_dict(),
           "min": shares.min().round(1).to_dict(), "max": shares.max().round(1).to_dict()}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
pd.set_option("display.width", 220)
print(shares.round(1).to_string())
print(json.dumps(summary["medians"], indent=1))
print(tests.round(4).to_string())
