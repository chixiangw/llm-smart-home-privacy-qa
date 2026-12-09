# %% [markdown]
# # Empty-context control (Section 6.3 and Table 10)
#
# No API calls. Inputs: data/empty_context/empty_context_responses.csv (the stored replies of six
# LLMs) and the LLM answers of the four original conditions. Outputs: outputs/empty_context/ and
# outputs/latex/revision_empty_context_answers.tex (Table 10).
#
# Conditions (names in the paper)
# - Empty Context + Device Name (run condition `empty_context_adding_device`): the with-context template
#   unchanged, a Device line added, and an empty context field.
# - Empty Context (run condition `empty_context_no_device`): the with-context template with an empty
#   context field and no device name.
# - No Context, Policy, Manual, Combined: the original answers (late 2025).
#
# Rules: the reply parser and the majority rule of the with-context query script; sensitivity analyses
# with a strict parser and the No Context majority rule. Primary subset: Combined ground truth "Unknown"
# (848 cases); each model is compared with itself (exact McNemar test, Holm correction within model);
# effect = accuracy difference with a 95% device-bootstrap interval.
#
# The paper does not report the accuracy of the empty-context conditions. It reports (1) the share of
# "Unknown", "Yes" or "No", and no valid answer on all cases, (2) for "Yes" and "No" answers, whether they
# equal the LLM's No Context answer, and (3) on the primary subset, the share of "Yes" or "No" answers
# (unsupported answers), which equals 1 - accuracy.
# %%
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from iotqa import common as rc
from iotqa.common import display
from iotqa import aggregate as L

RAW = rc.DATA_DIR / "empty_context" / "empty_context_responses.csv"
OUT = rc.out_dir("empty_context") / "analysis"
TABS = rc.LATEX_DIR
TABS.mkdir(parents=True, exist_ok=True)
man = rc.Manifest("analysis/empty_context.py", OUT,
                  seeds={"device_bootstrap": rc.BOOT_SEED, "n_boot": rc.N_BOOT})
man.add_input(rc.MAIN_CSV)
PO, NODEV = "empty_context_adding_device", "empty_context_no_device"
MODELS = ["gpt4omini", "gpt5", "gpt5mini", "gemini25flash", "llama318b", "llama3211b"]
RETIRED = ["claude3haiku", "gemini2flash", "deepseekv3", "llama4maverick"]
CODE = {"Yes": rc.YES, "No": rc.NO, "Unknown": rc.UNK}

# %% [markdown]
# ## Phase 5. Load, check, and aggregate the stored responses

# %%
man.add_input(RAW)
API_NAME = {"gpt4omini": "gpt-4o-mini", "gpt5": "gpt-5", "gpt5mini": "gpt-5-mini",
            "gemini25flash": "gemini-2.5-flash", "llama318b": "llama_31_8b",
            "llama3211b": "llama_32_11b_vision"}
RUN_NAME = {"empty_context": NODEV, "empty_context_with_device": PO}
R = pd.read_csv(RAW, keep_default_na=False, na_values=[""])
R = R.rename(columns={"model": "csv_model_key", "eq_id": "question_index", "response": "raw_text",
                      "label": "p_orig", "label_strict": "p_strict"})
R["model"] = R["csv_model_key"].map(API_NAME)
R["condition"] = R["condition"].map(RUN_NAME)
R["device"] = R["device_id"].map(rc.device_names())
KEY = ["condition", "model", "device", "question_index", "repeat"]
n_raw = len(R)
n_err = int(R.error.notna().sum())
R = R[R.error.isna()].drop_duplicates(KEY, keep="last")
per_case = R.groupby(["condition", "model", "device", "question_index"]).size()
checks = {
    "stored_lines": n_raw,
    "error_lines": n_err,
    "responses_after_dedupe": len(R),
    "cases_per_condition_model": R.groupby(["condition", "model"]).apply(
        lambda g: g[["device", "question_index"]].drop_duplicates().shape[0], include_groups=False).to_dict(),
    "cases_with_fewer_than_3_responses": per_case[per_case < 3].reset_index().to_dict("records"),
    "returned_models": R.groupby("model").returned_model.unique().apply(list).to_dict(),
    "first_utc": R.groupby(["condition", "model"]).timestamp_utc.min().to_dict(),
    "last_utc": R.groupby(["condition", "model"]).timestamp_utc.max().to_dict(),
}
checks = {k: ({" | ".join(map(str, kk)) if isinstance(kk, tuple) else kk: vv for kk, vv in v.items()}
              if isinstance(v, dict) else v) for k, v in checks.items()}
assert all(v == 1610 for v in checks["cases_per_condition_model"].values())
print(json.dumps({k: v for k, v in checks.items() if k not in ("first_utc", "last_utc")}, indent=1, default=str))

# %%
g = R.groupby(["condition", "model"])
parse = pd.DataFrame({
    "responses": g.size(),
    "others_p_orig": g.apply(lambda x: int((x.p_orig == "Others").sum()), include_groups=False),
    "others_p_strict": g.apply(lambda x: int((x.p_strict == "Others").sum()), include_groups=False),
    "p_orig_ne_p_strict": g.apply(lambda x: int((x.p_orig != x.p_strict).sum()), include_groups=False),
})
parse["disagree_pct"] = 100 * parse.p_orig_ne_p_strict / parse.responses
parse["over_1pct_rule"] = parse.disagree_pct > 1
rc.save_table(parse, OUT / "e1_parsing_checks.csv", man)
parse

# %%
# One row per condition, model, and case: label counts per parser and the majority labels.
name2key = {v: k for k, v in rc.device_names().items()}
rows = []
for (cond, m, dev, qi), x in R.groupby(["condition", "csv_model_key", "device", "question_index"]):
    row = {"condition": cond, "model": m, "device_key": name2key[dev], "q_idx": int(qi), "n_responses": len(x)}
    for p in ("p_orig", "p_strict"):
        c = x[p].value_counts()
        y, n, u, o = (int(c.get(k, 0)) for k in ("Yes", "No", "Unknown", "Others"))
        row.update({f"{p}_yes": y, f"{p}_no": n, f"{p}_unknown": u, f"{p}_others": o,
                    f"{p}_rwc": CODE[L.majority_with_context(y, n, u)], f"{p}_rnc": CODE[L.majority_no_context(y, n, u)]})
    rows.append(row)
ANS = pd.DataFrame(rows)
df = rc.load_cases()
meta = df[["device", "q_idx", "category", "eq", "gt_policy", "gt_manual", "gt_combined"]].rename(columns={"device": "device_key"})
ANS = ANS.merge(meta, on=["device_key", "q_idx"], how="left", validate="many_to_one")
assert ANS.category.notna().all() and len(ANS) == 1610 * 12
rc.save_table(ANS, OUT / "e1_answers.csv", man, index=False)

def po_pred(model, cond=PO, col="p_orig_rwc"):
    a = ANS[(ANS.condition == cond) & (ANS.model == model)].set_index(["device_key", "q_idx"])[col]
    return a.reindex(df.set_index(["device", "q_idx"]).index).to_numpy()

for m in MODELS:
    assert not np.isnan(po_pred(m)).any()
print("sensitivity: cases that change, PO, P-orig/R-wc vs P-strict/R-wc and vs P-orig/R-nc")
print({m: (int((po_pred(m) != po_pred(m, col="p_strict_rwc")).sum()), int((po_pred(m) != po_pred(m, col="p_orig_rnc")).sum()))
       for m in MODELS})

# %% [markdown]
# ## Phase 6. Primary analysis on S_unavail (848 cases; Combined GT "Unknown")

# %%
S = rc.subsets(df)
U = S["S_unavail"].to_numpy()
print("S_unavail:", U.sum(), "| Policy GT Unknown on S_unavail:", (df.gt_policy[U] == rc.UNK).mean(),
      "| Manual GT Unknown on S_unavail:", (df.gt_manual[U] == rc.UNK).mean())

def correct_on(mask, model, po_col="p_orig_rwc"):
    """Case-level correctness per condition on `mask`; each condition scored against its own GT."""
    c = {"nocontext": df[rc.pred_col("nocontext", model)].to_numpy()[mask] == df.gt_combined.to_numpy()[mask],
         "prompt_only": po_pred(model, col=po_col)[mask] == df.gt_combined.to_numpy()[mask]}
    for cond in ("policy", "manual", "combined"):
        c[cond] = df[rc.pred_col(cond, model)].to_numpy()[mask] == df[rc.gt_col(cond)].to_numpy()[mask]
    return c

TESTS = [("PO - NC", "prompt_only", "nocontext"), ("Policy - PO", "policy", "prompt_only"),
         ("Manual - PO", "manual", "prompt_only"), ("Combined - PO", "combined", "prompt_only")]
sub_df = df[U].reset_index(drop=True)
boot = rc.device_bootstrap_indices(sub_df)

def primary(po_col="p_orig_rwc"):
    acc, tests = [], []
    for m in MODELS:
        c = correct_on(U, m, po_col)
        acc.append({"model": m, **{k: v.mean() for k, v in c.items()}})
        ps = [rc.mcnemar_exact(c[a], c[b])["p"] for _, a, b in TESTS]
        adj = rc.holm(ps)
        for (name, a, b), p, pa in zip(TESTS, ps, adj):
            d = c[a].astype(float) - c[b].astype(float)
            bs = np.array([d[i].mean() for i in boot])
            tests.append({"model": m, "comparison": name, "diff": d.mean(), "ci_low": np.percentile(bs, 2.5),
                          "ci_high": np.percentile(bs, 97.5), "p": p, "p_holm": pa,
                          **{k: v for k, v in rc.mcnemar_exact(c[a], c[b]).items() if k != "p"}})
    return pd.DataFrame(acc).set_index("model"), pd.DataFrame(tests)

ACC, TST = primary()
rc.save_table(ACC, OUT / "e1_primary_accuracy_s_unavail.csv", man)
rc.save_table(TST, OUT / "e1_primary_tests_s_unavail.csv", man, index=False)
display(ACC.round(3))
TST.round(4)

# %%
k = len(MODELS)
rule = {}
for name, _, _ in TESTS:
    t = TST[TST.comparison == name]
    sig = (t.p_holm < 0.05) & (t["diff"].abs() >= rc.PRACTICAL_THRESHOLD)
    rule[name] = {"n_sig_positive": int((sig & (t["diff"] > 0)).sum()), "n_sig_negative": int((sig & (t["diff"] < 0)).sum()),
                  "median_diff": float(t["diff"].median()),
                  "consistent": "positive" if (sig & (t["diff"] > 0)).sum() >= k - 1 else
                                "negative" if (sig & (t["diff"] < 0)).sum() >= k - 1 else "no"}
    # Description only (pre-registered): Wilcoxon over models.
    rule[name]["wilcoxon_over_models_p"] = rc.wilcoxon_p(t["diff"].to_numpy())
po_consistent = rule["PO - NC"]["consistent"] == "positive"
doc_better = [n for n in ("Policy - PO", "Manual - PO", "Combined - PO") if rule[n]["consistent"] == "positive"]
if po_consistent and not doc_better:
    outcome = ("Pre-registered outcome 1: PO > NC is consistent and no document condition is consistently better "
               "than PO. Finding 3 is rewritten: for the queried models, the gain on information-unavailable cases "
               "comes from the with-context instructions, not from the document.")
elif doc_better:
    outcome = f"Pre-registered outcome 2: document conditions consistently better than PO: {doc_better}."
else:
    outcome = "Pre-registered outcome 3 or mixed: see the per-model results."
print(json.dumps(rule, indent=1)); print(outcome)

# %%
# Sensitivity: the primary analysis with P-strict (R-wc) and with R-nc (P-orig).
sens = {}
for col in ("p_strict_rwc", "p_orig_rnc"):
    a, t = primary(col)
    sens[col] = {"po_accuracy": a.prompt_only.round(4).to_dict(),
                 "same_conclusion": bool(((t.p_holm < 0.05) & (np.sign(t["diff"]) == np.sign(TST["diff"]))).all())}
print(json.dumps(sens, indent=1))

# %% [markdown]
# ## Secondary analyses

# %%
# (a) Information-available subsets: BA of the document condition (own GT) vs PO and NC (Combined GT),
#     excluding the conflict cases (Policy GT "No", Combined GT "Yes").
conf = S["S_conflict"].to_numpy()
sec = []
for sname, cond in [("S_avail_P", "policy"), ("S_avail_M", "manual"), ("S_avail_C", "combined")]:
    mask = S[sname].to_numpy() & ~conf
    for m in MODELS:
        gc = df.gt_combined.to_numpy()[mask]
        sec.append({"subset": sname, "n": int(mask.sum()), "model": m,
                    "ba_document": rc.balanced_accuracy(df[rc.gt_col(cond)].to_numpy()[mask], df[rc.pred_col(cond, m)].to_numpy()[mask]),
                    "ba_prompt_only": rc.balanced_accuracy(gc, po_pred(m)[mask]),
                    "ba_nocontext": rc.balanced_accuracy(gc, df[rc.pred_col("nocontext", m)].to_numpy()[mask])})
SEC = pd.DataFrame(sec)
rc.save_table(SEC, OUT / "e1_secondary_info_available.csv", man, index=False)
print("conflict cases excluded:", int(conf.sum()))
SEC.groupby("subset")[["ba_document", "ba_prompt_only", "ba_nocontext"]].median().round(3)

# %%
# (b) All 1,610 cases against the Combined GT: BA of PO, NC, and (common reference) the documents.
gc = df.gt_combined.to_numpy()
ALL = pd.DataFrame([{"model": m, "ba_nocontext": rc.balanced_accuracy(gc, df[rc.pred_col("nocontext", m)]),
                     "ba_prompt_only": rc.balanced_accuracy(gc, po_pred(m)),
                     **{f"ba_{c}_common_ref": rc.balanced_accuracy(gc, df[rc.pred_col(c, m)]) for c in ("policy", "manual", "combined")}}
                    for m in MODELS]).set_index("model")
rc.save_table(ALL, OUT / "e1_all_cases_combined_gt.csv", man)
ALL.round(3)

# %%
# (c) Answer distribution (share of Yes, No, Unknown) per model and condition, all 1,610 cases.
dist = []
for m in MODELS:
    for cond, pred in [("nocontext", df[rc.pred_col("nocontext", m)].to_numpy()), ("prompt_only", po_pred(m)),
                       ("prompt_only_no_device", po_pred(m, NODEV)),
                       *[(c, df[rc.pred_col(c, m)].to_numpy()) for c in ("policy", "manual", "combined")]]:
        dist.append({"model": m, "condition": cond, **{lab: float(np.mean(pred == code)) for lab, code in CODE.items()}})
DIST = pd.DataFrame(dist)
rc.save_table(DIST, OUT / "e1_answer_distribution.csv", man, index=False)
DIST.pivot(index="model", columns="condition", values="Unknown").round(3)

# %%
# (d) Robustness: the single-document information-unavailable subsets (Policy GT "Unknown" for Policy,
#     Manual GT "Unknown" for Manual), as in the original Figure 4 panel (b).
rob = []
for cond in ("policy", "manual"):
    mask = (df[rc.gt_col(cond)] == rc.UNK).to_numpy()
    for m in MODELS:
        g = df[rc.gt_col(cond)].to_numpy()[mask]
        rob.append({"document": cond, "n": int(mask.sum()), "model": m,
                    "acc_document": float(np.mean(df[rc.pred_col(cond, m)].to_numpy()[mask] == g)),
                    "acc_prompt_only": float(np.mean(po_pred(m)[mask] == g)),
                    "acc_nocontext": float(np.mean(df[rc.pred_col("nocontext", m)].to_numpy()[mask] == g))})
ROB = pd.DataFrame(rob)
rc.save_table(ROB, OUT / "e1_robustness_single_document_unavailable.csv", man, index=False)
ROB.groupby("document")[["acc_document", "acc_prompt_only", "acc_nocontext"]].median().round(3)

# %% [markdown]
# ## Analyses reported in the paper (presentation of 2026-11-10)
#
# The paper names the two run conditions *Empty Context* (`empty_context_no_device`) and
# *Empty Context + Device Name* (`empty_context_adding_device`, the pre-registered "PO").

# %%
# (e) Case-level answer classes under the two empty-context conditions, all 1,610 cases.
#     "No valid answer": none of the three responses is "Yes", "No", or "Unknown" (all P-orig "Others").
#     Otherwise the case answer is the R-wc majority label (as in the primary analysis).
EC_NAMES = {NODEV: "Empty Context", PO: "Empty Context + Device Name"}
CASE_IDX = df.set_index(["device", "q_idx"]).index

def case_classes(model, cond):
    a = ANS[(ANS.condition == cond) & (ANS.model == model)].set_index(["device_key", "q_idx"]).reindex(CASE_IDX)
    novalid = (a.p_orig_others == a.n_responses).to_numpy()
    return a.p_orig_rwc.to_numpy(), novalid

NC = {m: df[rc.pred_col("nocontext", m)].to_numpy() for m in MODELS}
GTC = df.gt_combined.to_numpy()
cls = []
for m in MODELS:
    for cond in (NODEV, PO):
        lab, nv = case_classes(m, cond)
        yn = (lab != rc.UNK) & ~nv
        cls.append({"model": m, "condition": EC_NAMES[cond], "n_cases": len(lab),
                    "unknown_pct": 100 * np.mean((lab == rc.UNK) & ~nv), "yes_no_pct": 100 * np.mean(yn),
                    "yes_pct": 100 * np.mean(yn & (lab == rc.YES)), "no_pct": 100 * np.mean(yn & (lab == rc.NO)),
                    "no_valid_answer_pct": 100 * np.mean(nv), "yes_no_n": int(yn.sum()),
                    "same_as_nc_n": int((yn & (lab == NC[m])).sum()),
                    "nc_unknown_on_yes_no_n": int((yn & (NC[m] == rc.UNK)).sum()),
                    "yes_no_on_s_unavail_n": int((yn & U).sum()),
                    "same_as_combined_gt_n": int((yn & (lab == GTC)).sum()),
                    "unknown_pct_on_info_available": 100 * np.mean(((lab == rc.UNK) & ~nv)[~U])})
CLS = pd.DataFrame(cls)
assert np.allclose(CLS.unknown_pct + CLS.yes_no_pct + CLS.no_valid_answer_pct, 100)
rc.save_table(CLS, OUT / "e1_empty_context_answer_classes.csv", man, index=False)
print("cases with a Yes/No answer under Empty Context + Device Name:", int(CLS[CLS.condition == EC_NAMES[PO]].yes_no_n.sum()),
      "| same as No Context:", int(CLS[CLS.condition == EC_NAMES[PO]].same_as_nc_n.sum()))
print("information-available cases (Combined GT Yes/No):", int((~U).sum()))
CLS.round(2)

# %%
# Response-level shares (check of the case-level classes).
RESP = (R.groupby(["condition", "csv_model_key"]).p_orig.value_counts(normalize=True)
        .unstack(fill_value=0).mul(100).round(2))
rc.save_table(RESP, OUT / "e1_response_level_shares.csv", man)
RESP

# %%
# (f) What the models replied when the reply was not "Yes", "No", or "Unknown" (Empty Context).
inv = R[(R.condition == NODEV) & (R.p_orig == "Others")].copy()
t = inv.raw_text.fillna("").str.lower()
inv["reply_type"] = np.select(
    [t.str.contains("context") | t.str.contains("provide the"), t.str.contains(r"cannot|can't|unable", regex=True)],
    ["says the context is missing or asks for it", "declines to answer"], "other")
REPLY = inv.groupby("csv_model_key").reply_type.value_counts().unstack(fill_value=0)
rc.save_table(REPLY, OUT / "e1_empty_context_invalid_reply_types.csv", man)
REPLY

# %%
# (g) S_unavail: share of "Yes" or "No" answers (unsupported answers) per condition, in percent.
for c in ("policy", "manual"):
    assert (df[rc.gt_col(c)].to_numpy()[U] == rc.UNK).all(), f"{c} GT is not Unknown on all of S_unavail"
yn_rows = {}
for m in MODELS:
    row = {"nocontext": np.mean(NC[m][U] != rc.UNK)}
    for cond, key in ((NODEV, "empty_context"), (PO, "empty_context_device")):
        lab, nv = case_classes(m, cond)
        row[key] = np.mean(((lab != rc.UNK) & ~nv)[U])
    for c in ("policy", "manual", "combined"):
        row[c] = np.mean(df[rc.pred_col(c, m)].to_numpy()[U] != rc.UNK)
    yn_rows[m] = row
YN = pd.DataFrame(yn_rows).T.loc[MODELS] * 100
for c_yn, c_acc in (("nocontext", "nocontext"), ("empty_context_device", "prompt_only"),
                    ("policy", "policy"), ("manual", "manual"), ("combined", "combined")):
    assert np.allclose(YN[c_yn].to_numpy(), 100 * (1 - ACC.loc[MODELS, c_acc].to_numpy())), c_yn
rc.save_table(YN, OUT / "e1_yes_no_share_s_unavail.csv", man)

# Empty Context (not pre-registered): the same exact McNemar tests, Holm within model.
tec = []
for m in MODELS:
    lab, nv = case_classes(m, NODEV)
    ec = ((lab != rc.UNK) & ~nv)[U]
    comp = {"No Context": NC[m][U] != rc.UNK,
            **{c.capitalize(): df[rc.pred_col(c, m)].to_numpy()[U] != rc.UNK for c in ("policy", "manual", "combined")}}
    ps = [rc.mcnemar_exact(~ec, ~o)["p"] for o in comp.values()]
    for (name, o), p, pa in zip(comp.items(), ps, rc.holm(ps)):
        tec.append({"model": m, "comparison": f"Empty Context - {name}", "diff_pct": 100 * (ec.mean() - o.mean()),
                    "p": p, "p_holm": pa})
TEC = pd.DataFrame(tec)
rc.save_table(TEC, OUT / "e1_empty_context_tests_s_unavail.csv", man, index=False)
assert (TEC.diff_pct < 0).all() and TEC.p_holm.max() < 0.001
display(YN.round(1)); print("median:", YN.median().round(1).to_dict())
TEC.round(4)

# %% [markdown]
# ## Draft figure (not used in the paper; the appendix uses tables)

# %%
fig = go.Figure()
for col, name, color in [("nocontext", "No Context", "#7f7f7f"), ("empty_context", "Empty Context", "#9467bd"),
                         ("empty_context_device", "Empty Context + Device Name", "#c5b0d5"),
                         ("policy", "Policy", rc.COND_COLORS["policy"]), ("manual", "Manual", rc.COND_COLORS["manual"]),
                         ("combined", "Combined", rc.COND_COLORS["combined"])]:
    fig.add_bar(name=name, x=[rc.MODEL_DISPLAY[m] for m in MODELS], y=YN[col], marker_color=color)
fig.update_layout(template=rc.PLOT_TEMPLATE, barmode="group", yaxis_title='"Yes" or "No" answers (%)',
                  yaxis_range=[0, 100], title="Information-unavailable cases (N = 848)", width=950, height=420)
rc.save_fig(fig, OUT / "e1_s_unavail_yes_no_share.pdf", man)
fig.show()

# %% [markdown]
# ## Appendix tables and report

# %%
HEAD = ("% Generated by code_new/revision_2026nov/e1_prompt_only/e1_analysis.ipynb; edit the notebook source, not this file.\n"
        "% \\revcolor (preamble.tex) prints the revised content in blue.\n")
pct = lambda v: f"{v:.1f}"
# Table A: answers on all cases, as "number (percentage)", the order used in the ground-truth table
# of the paper (Table 6). Each value uses two sub-columns joined by a fixed space: the number
# right-aligned and the percentage left-aligned, so the space between them is aligned in each
# column (author decision, 2026-11-10).
KINDS = ("unknown_pct", "yes_no_pct", "no_valid_answer_pct")
rows_a = []
for m in MODELS:
    cells = []
    for cond in (NODEV, PO):
        x = CLS[(CLS.model == m) & (CLS.condition == EC_NAMES[cond])].iloc[0]
        for k in KINDS:
            n = f"{int(round(x[k] / 100 * x.n_cases)):,}".replace(",", "{,}")
            cells.append(rf"{n} & ({x[k]:.1f}\%)")
    rows_a.append(f"{rc.MODEL_DISPLAY[m]} & " + " & ".join(cells) + r" \\")
HDR = [r"``Unknown''", r"``Yes'' or ``No''", r"\makecell{No\\answer}"]  # "No answer" on two lines; "Yes or No" on one line (author decision)
tex_a = HEAD + r"""\begin{table}[htbp]
\revcolor
\centering
\small
\caption{\revcolor Answers of the six LLMs to the with-context prompt template with an empty context, without (\textit{Empty Context}) and with the device name (\textit{Empty Context + Device Name}), as the number (and percentage) of the 1{,}610 cases.
No answer: none of the three responses to a case was ``Yes'', ``No'', or ``Unknown''.}
\label{tab:empty_context_answers}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}l """ + " ".join([r"r@{\hspace{0.3em}}l"] * 6) + r"""@{}}
\toprule
& \multicolumn{6}{c}{\textbf{\textit{Empty Context}}} & \multicolumn{6}{c@{}}{\textbf{\textit{Empty Context + Device Name}}} \\
\cmidrule(lr){2-7} \cmidrule(l){8-13}
\textbf{LLM} & """ + " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{h}}}}}" for h in HDR * 2) + r""" \\
\midrule
""" + "\n".join(rows_a) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
(TABS / "revision_empty_context_answers.tex").write_text(tex_a, encoding="utf-8")
man.add_output(TABS / "revision_empty_context_answers.tex")
print(tex_a)

# %%
# Table B (share of "Yes"/"No" answers on S_unavail) was removed from the paper on 2026-11-10 at the
# authors' request; the appendix text gives the medians, and e1_yes_no_share_s_unavail.csv keeps the values.
assert TST.p_holm.max() < 0.001 and TEC.p_holm.max() < 0.001, "appendix text says p<0.001 for every comparison"
assert (TST[TST.comparison == "PO - NC"]["diff"] > 0).all() and (TST[TST.comparison != "PO - NC"]["diff"] < 0).all()
print("medians:", YN.median().round(1).to_dict())

# %%
nodev = parse.loc[NODEV]
ecd = CLS[CLS.condition == EC_NAMES[PO]].set_index("model")
report = f"""# E1 empty-context control: results (generated by e1_analysis.ipynb)

Names: *Empty Context + Device Name* = run condition `empty_context_adding_device` (pre-registered as "PO",
"prompt-only"); *Empty Context* = `empty_context_no_device` (added at the authors' request).

## Data checks
- Stored response lines: {n_raw}; lines with an error: {n_err}; responses used: {len(R)}.
- Cases with fewer than 3 responses: {checks['cases_with_fewer_than_3_responses']}.
- Returned model identifiers: {checks['returned_models']}.
- Query period (UTC): {min(checks['first_utc'].values())} to {max(checks['last_utc'].values())}.
- Parsing (Empty Context + Device Name, pre-registered): "Others" under P-orig per model: {parse.loc[PO].others_p_orig.to_dict()};
  P-orig vs P-strict disagreement (%): {parse.loc[PO].disagree_pct.round(2).to_dict()} (1% rule triggered: {bool(parse.loc[PO].over_1pct_rule.any())}).
- Empty Context: "Others" under P-orig: {nodev.others_p_orig.to_dict()} of {int(nodev.responses.iloc[0])} responses per model.
- NC-check (pre-registered runner test on Apple HomePod) was not run.

## Answers on all 1,610 cases (case level; percent)
{CLS[['model', 'condition', 'unknown_pct', 'yes_no_pct', 'no_valid_answer_pct', 'yes_no_n', 'same_as_nc_n', 'yes_no_on_s_unavail_n', 'same_as_combined_gt_n', 'unknown_pct_on_info_available']].round(2).to_string(index=False)}

Empty Context + Device Name, all six models: {int(ecd.yes_no_n.sum())} cases with a Yes/No answer; {int(ecd.same_as_nc_n.sum())} equal the No Context answer.

Response level (percent):
{RESP.to_string()}

Replies that were not Yes/No/Unknown under Empty Context (responses):
{REPLY.to_string()}

## Information-unavailable cases (S_unavail, 848): share of Yes/No answers (percent)
{YN.round(1).to_string()}

Median: {YN.median().round(1).to_dict()}

Empty Context tests (not pre-registered):
{TEC.round(4).to_string(index=False)}

## Pre-registered primary analysis (S_unavail, accuracy = share of "Unknown"; PO = Empty Context + Device Name)
{ACC.round(3).to_string()}

Median over the six models: {ACC.median().round(3).to_dict()}

{TST.round(4).to_string(index=False)}

Consistency rule: {json.dumps(rule)}

**{outcome}**

Sensitivity (P-strict; R-nc): {json.dumps(sens)}

## Pre-registered secondary analyses (not in the paper)
Information-available subsets (median over models, conflict cases excluded):
{SEC.groupby('subset')[['n', 'ba_document', 'ba_prompt_only', 'ba_nocontext']].median().round(3).to_string()}

All 1,610 cases against the Combined GT:
{ALL.round(3).to_string()}

Share of "Unknown" answers (all cases; R-wc, so "no valid answer" counts as "Unknown" here):
{DIST.pivot(index='model', columns='condition', values='Unknown').round(3).to_string()}

Robustness (single-document information-unavailable subsets; median over models):
{ROB.groupby('document')[['n', 'acc_document', 'acc_prompt_only', 'acc_nocontext']].median().round(3).to_string()}
"""
(OUT / "e1_report.md").write_text(report, encoding="utf-8")
man.add_output(OUT / "e1_report.md")
man.notes = {"outcome": outcome, "retired_models_not_queried": RETIRED,
             "llama_32_11b_host": "Dartmouth Chat API (original: Dartmouth AI API)",
             "names_in_paper": {"empty_context_adding_device": "Empty Context + Device Name",
                                "empty_context_no_device": "Empty Context"},
             "presentation_change_2026_11_10": "Paper reports answer shares and agreement with No Context, not accuracy, for the empty-context conditions."}
man.write()
print(report[:4000])
