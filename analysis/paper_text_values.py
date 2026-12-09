"""Numbers in the paper's text: recompute each one and compare it with the value printed in the paper.

Tables are compared by compare_with_paper.py and paper_tables.py; this script covers numbers that
appear only in the text (Sections 4 to 7). Some values are read from the outputs of earlier scripts
(document_selection, common_reference, annotator_disagreement, expert_check), so run this script
after them (reproduce.sh does). Writes outputs/paper_text/checks.csv.
"""
import itertools
import json

import numpy as np
import pandas as pd

from iotqa import analyses as an
from iotqa import audit
from iotqa import common as rc
from iotqa import legacy

OUT = rc.out_dir("paper_text")
df = rc.load_cases()
checks = []


def check(section, quantity, paper, value, decimals, tol=None):
    """Compare a recomputed value, rounded to the paper's precision, with the printed value.
    ``tol``: allowed absolute difference for values the paper states as approximate ("about")."""
    rep = round(float(value), decimals)
    ok = abs(rep - float(paper)) < 10 ** (-decimals) / 2 + 1e-12
    if tol is not None:
        ok = abs(float(value) - float(paper)) <= tol
    checks.append(dict(section=section, quantity=quantity, paper=paper, reproduced=rep,
                       unrounded=float(value), status="pass" if ok else "MISMATCH"))


def pct(mask) -> float:
    return 100 * float(np.mean(mask))


# ---------------------------------------------------------------- Section 4.6: ground-truth dataset
S = "4.6.1"
for ref, paper in (("combined", 52.7), ("policy", 62.4), ("manual", 81.6)):
    check(S, f"share of Unknown labels, {ref} ground truth (%)", paper, pct(df[rc.gt_col(ref)] == rc.UNK), 1)
unk = df.groupby("device")["gt_combined"].apply(lambda s: pct(s == rc.UNK))
check(S, "lowest per-device share of Unknown, Combined (%; Google Nest Cam, Arlo Pro 5S)", 39.1, unk.min(), 1)
check(S, "highest per-device share of Unknown, Combined (%; Eve Cam)", 63.5, unk.max(), 1)

S = "4.6.4"
single = {k: pd.concat([df[f"{k}_manual"], df[f"{k}_policy"]], ignore_index=True)
          for k in ("f1_a1", "f1_a2", "ann3_a1", "ann3_a2", "gt")}
check(S, "Field1 agreement of the two annotators, single-document cases (%)", 80.12,
      pct(single["f1_a1"] == single["f1_a2"]), 2)
check(S, "Cohen's kappa on Field1", 0.47, rc.cohen_kappa(single["f1_a1"], single["f1_a2"]), 2)
check(S, "three-way label agreement before adjudication (%)", 77.14, pct(single["ann3_a1"] == single["ann3_a2"]), 2)
check(S, "Cohen's kappa on three-way labels", 0.45, rc.cohen_kappa(single["ann3_a1"], single["ann3_a2"]), 2)
check(S, "share of Unknown, single-document ground truth (%)", 72.0, pct(single["gt"] == rc.UNK), 1)
check(S, "share of No, single-document ground truth (%)", 3.1, pct(single["gt"] == rc.NO), 1)

S = "4.6.5"
agreed = pd.concat([df["agreed_f1f2_manual"], df["agreed_f1f2_policy"]], ignore_index=True)
check(S, "cases where the two annotators gave the same Field1 and Field2 (%)", 76.5, pct(agreed), 1)
check(S, "cases adjudicated by the AE", 758, (~agreed).sum(), 0)
check(S, "cases adjudicated by the AE (%)", 23.5, pct(~agreed), 1)
check(S, "adjudicated cases, manual", 295, (~df["agreed_f1f2_manual"]).sum(), 0)
check(S, "adjudicated cases, policy", 463, (~df["agreed_f1f2_policy"]).sum(), 0)
check(S, "cases where the two annotators agreed", 2462, agreed.sum(), 0)
ex = pd.read_csv(rc.OUTPUT_DIR / "expert_check" / "e3v3_agreement_with_gt.csv").set_index("group")
check(S, "expert label equals ground truth, adjudicated half (of 50)", 46, ex.loc["adjudicated", "agree"], 0)
check(S, "Cohen's kappa, expert vs ground truth, adjudicated half", 0.85, ex.loc["adjudicated", "kappa"], 2)
check(S, "expert label equals ground truth, agreed half (of 50)", 49, ex.loc["agreed", "agree"], 0)
check(S, "Cohen's kappa, expert vs ground truth, agreed half", 0.95, ex.loc["agreed", "kappa"], 2)
dis = pd.read_csv(rc.OUTPUT_DIR / "expert_check" / "e3v3_disagreements.csv", keep_default_na=False)
check(S, "cases where the expert label differs from the ground truth", 5, len(dis), 0)
check(S, "of these, expert answered Unknown", 5, (dis["Expert"] == "Unknown").sum(), 0)

# ---------------------------------------------------------------- Section 6
S = "6.1"
three = pd.concat([df[rc.gt_col(r)] for r in ("policy", "manual", "combined")], ignore_index=True)
check(S, "share of Unknown over the three ground truths (%)", 65.6, pct(three == rc.UNK), 1)
check(S, "share of No over the three ground truths (%)", 3.8, pct(three == rc.NO), 1)

S = "6.2"
ba = legacy.all_ba().set_index("device")
policy_mean = ba[[legacy.wc_col("policy", m) for m in rc.MODELS]].mean(axis=1)
check(S, "lowest per-device mean BA under Policy (Amazon Echo Dot)", 0.540, policy_mean.min(), 3)
check(S, "highest per-device mean BA under Policy (Apple HomePod)", 0.859, policy_mean.max(), 3)
e6 = json.loads((rc.OUTPUT_DIR / "common_reference" / "e6_summary.json").read_text())
check(S, "device-question pairs with the same Policy and Combined ground truth", 1448, e6["e6a"]["n_cases"], 0)
check(S, "median BA, Policy, on those pairs", 0.753, e6["e6a"]["median_policy"], 3)
check(S, "median BA, Combined, on those pairs", 0.652, e6["e6a"]["median_combined"], 3)
check(S, "pairs that only the Manual could answer (Policy ground truth Unknown, Combined Yes or No)", 157, e6["e6b"]["n_cases"], 0)

S = "6.3"
items = []
for doc in rc.DOCS:
    sub = df[(df[f"f2_a1_{doc}"] == 1) & (df[f"f2_a2_{doc}"] == 1)]
    items.append(pd.DataFrame({m: (sub[rc.pred_col(doc, m)] == sub[rc.gt_col(doc)]).to_numpy() for m in rc.MODELS}))
corr = pd.concat(items, ignore_index=True)
check(S, "information-available single-document cases", 539, len(corr), 0)
p = [rc.mcnemar_exact(corr[a].to_numpy(), corr[b].to_numpy())["p"] for a, b in itertools.combinations(rc.MODELS, 2)]
check(S, "LLM pairs (McNemar)", 45, len(p), 0)
check(S, "LLM pairs significantly different after FDR-BH (p < 0.05)", 22, int((np.asarray(rc.bh(p)) < 0.05).sum()), 0)
unavail_both = ((df.f2_a1_manual == 0) & (df.f2_a2_manual == 0) & (df.f2_a1_policy == 0) & (df.f2_a2_policy == 0))
n_better = 0
for m in rc.MODELS:
    wc = [rc.balanced_accuracy(g[rc.gt_col(doc)], g[rc.pred_col(doc, m)])
          for doc in rc.DOCS
          for _, g in df[(df[f"f2_a1_{doc}"] == 0) & (df[f"f2_a2_{doc}"] == 0)].groupby("device")]
    nc = [rc.balanced_accuracy(g["gt_combined"], g[rc.pred_col("nocontext", m)]) for _, g in df[unavail_both].groupby("device")]
    n_better += np.median(wc) > np.median(nc)
check(S, "Finding 3: LLMs whose information-unavailable cases with a document beat No Context (median over devices)",
      9, n_better, 0)

S = "6.4"
nc_cat = an.category_scores(df, "nocontext", legacy_round=False, models=rc.MODELS_BY_BRAND)
d = an.category_scores(df, "policy", legacy_round=False, models=rc.MODELS_BY_BRAND) - nc_cat
check(S, "median BA(Policy) - BA(No Context), Data Collection Frequency", -0.014,
      d.loc["Data Collection Frequency", rc.MODELS_BY_BRAND].median(), 3)

S = "6.5"
check(S, "information-available cases (Combined ground truth Yes or No)", 762, (df.gt_combined != rc.UNK).sum(), 0)
check(S, "information-available cases (%)", 47.3, pct(df.gt_combined != rc.UNK), 1)
check(S, "information-unavailable cases", 848, (df.gt_combined == rc.UNK).sum(), 0)
check(S, "information-unavailable cases (%)", 52.7, pct(df.gt_combined == rc.UNK), 1)
g = pd.read_csv(rc.OUTPUT_DIR / "document_selection" / "e7_gain_summary.csv")
g = g[g.reference == "matched"].set_index(["panel", "method"])
for (panel, method, n, gain) in (("a", "lodo", 9, 4.3), ("a", "all_device", 10, 8.6), ("b", "lodo", 9, 5.1),
                                 ("b", "all_device", 10, 7.5), ("a", "loqo_cat", 2, -2.1), ("b", "loqo_cat", 9, 4.2)):
    check(S, f"LLMs improved, panel {panel}, {method}", n, g.loc[(panel, method), "n_llms_improved"], 0)
    check(S, f"mean gain, panel {panel}, {method} (percentage points)", gain, g.loc[(panel, method), "mean_gain_pp"], 1)
e7 = {r["method"]: r for r in json.loads((rc.OUTPUT_DIR / "document_selection" / "e7_summary.json").read_text())["human_corrected"]}
check(S, "LLM-human gap, information available, leave-one-device-out (%)", 8.5, e7["lodo"]["gap_a_published_style"], 1)
check(S, "LLM-human gap, information available, all-device (%)", 4.4, e7["all_device"]["gap_a_published_style"], 1)
check(S, "LLM-human gap, information unavailable, leave-one-device-out (%)", 12.5, e7["lodo"]["gap_b_corrected"], 1)
check(S, "LLM-human gap, information unavailable, all-device (%)", 10.1, e7["all_device"]["gap_b_corrected"], 1)

# ---------------------------------------------------------------- Section 7
S = "7.1"
for doc, paper_agreed, paper_disagreed in (("manual", 0.699, 0.513), ("policy", 0.810, 0.595)):
    for agreed_f1, paper in ((True, paper_agreed), (False, paper_disagreed)):
        sub = df[df[f"agreed_f1_{doc}"] == agreed_f1]
        med = np.median([rc.balanced_accuracy(sub[rc.gt_col(doc)], sub[rc.pred_col(doc, m)]) for m in rc.MODELS])
        check(S, f"median BA over the ten LLMs, {doc}, annotators {'agreed' if agreed_f1 else 'disagreed'} on Field1",
              paper, med, 3)
le = pd.read_csv(rc.OUTPUT_DIR / "expert_check" / "e3v3_llm_errors_vs_expert.csv")
allrow = le[le.model.str.startswith("All") & (le.group == "all")].iloc[0]
check(S, "LLM errors on the 100 expert-check cases", 305, allrow["errors_vs_final"], 0)
check(S, "errors where the expert agrees with the LLM", 21, allrow["expert_agrees_with_llm"], 0)
check(S, "errors where the expert agrees with the LLM (%)", 6.9, 100 * allrow["share"], 1)

S = "7.2"
check(S, "GPT-5 answers No, Manual (%)", 23.5, pct(df[rc.pred_col("manual", "gpt5")] == rc.NO), 1)
check(S, "ground truth No, Manual (%)", 2.9, pct(df["gt_manual"] == rc.NO), 1)

S = "7.3"
a = audit.load_prompt1()
d2 = audit.load_dual()
stable = 1 - a.groupby("pool")["answer_changed"].mean()
check(S, "answer unchanged in the audit, all 4,830 cases per model (%)", 90, 100 * (1 - a["answer_changed"].mean()), 0, tol=0.6)
check(S, "answer unchanged, both models originally correct (%)", 95, 100 * stable["both_correct"], 0)
check(S, "answer unchanged, both models originally wrong (%)", 88, 100 * stable["both_wrong"], 0)
check(S, "answer unchanged, only one model originally correct (%; mean of the two pools' rates)", 74,
      100 * stable[["gpt5_only_correct", "mini_only_correct"]].mean(), 1, tol=0.6)  # paper: "about"
for model, inc, cor in (("gpt-5", 1096, 802), ("gpt-5-mini", 771, 658)):
    x = a[a.model == model]
    check(S, f"{model}: mean reasoning tokens, incorrect audit answers", inc, x[~x.audit_correct].reasoning_tokens.mean(), 0)
    check(S, f"{model}: mean reasoning tokens, correct audit answers", cor, x[x.audit_correct].reasoning_tokens.mean(), 0)
check(S, "cases where at least one model failed (Prompts 2 and 3)", 1764, d2["case_id"].nunique(), 0)
fail = d2[d2.original_pred_label != d2.gt_label]
check(S, "(model, case) failure pairs", 2736, len(fail), 0)
neither = fail[fail.doc_evidence_status == "neither"]
check(S, "failure pairs with no document evidence for Yes or No", 109, len(neither), 0)
check(S, "failure pairs with no document evidence for Yes or No (%)", 4.0, 100 * len(neither) / len(fail), 1)
check(S, "of these, original answer Unknown", 76, (neither.original_pred_label == "Unknown").sum(), 0)
check(S, "of these, original answer Yes or No", 33, (neither.original_pred_label != "Unknown").sum(), 0)
check(S, "of these, original answer Yes or No (% of all failure pairs)", 1.2,
      100 * (neither.original_pred_label != "Unknown").sum() / len(fail), 1)

res = pd.DataFrame(checks)
rc.save_table(res, OUT / "checks.csv", index=False)
print(res.to_string())
print(f"\n{int((res.status == 'pass').sum())} of {len(res)} values equal the paper.")
