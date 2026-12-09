# %% [markdown]
# # E6. Label changes across conditions and the common reference (C1-a to C1-d)
#
# - E6-a: Policy versus Combined on `S_same` (1,448 cases where Policy GT = Combined GT).
# - E6-b: `S_manual_adds` (157 cases where only the manual answers) and `S_conflict` (5 cases).
# - E6-c: Table 2 with every condition scored against Combined GT (common reference).
# - E6-d: Figure 5 and Table 11 under the common reference; the Offline Functionality example.
# - E6-e: document selection under the common reference is in E7.
#
# Matched reference: Policy -> Policy GT, Manual -> Manual GT, Combined and No Context ->
# Combined GT. Common reference: all conditions -> Combined GT.

# %%
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from iotqa import common as rc
from iotqa.common import display
from iotqa import analyses as an

OUT = rc.out_dir("common_reference")
man = rc.Manifest("analysis/common_reference.py", OUT,
                  seeds={"device_bootstrap": rc.BOOT_SEED, "n_boot": rc.N_BOOT})
man.add_input(rc.MAIN_CSV)
df = rc.load_cases()
S = rc.subsets(df)
ORDER = rc.MODELS_BY_BRAND
summary = {}


def pooled_diff_ci(mask, cond_a, cond_b, reference="matched", metric="ba"):
    """Median over LLMs of the paired difference in pooled score, with a device-bootstrap CI."""
    d = df[np.asarray(mask, bool)].reset_index(drop=True)
    G = {c: d[rc.gt_col(rc.ref_for(c, reference))].to_numpy(float) for c in (cond_a, cond_b)}
    P = {(c, m): d[rc.pred_col(c, m)].to_numpy(float) for c in (cond_a, cond_b) for m in ORDER}
    f = rc.balanced_accuracy if metric == "ba" else rc.accuracy

    def stat(ix):
        return np.median([f(G[cond_a][ix], P[(cond_a, m)][ix]) - f(G[cond_b][ix], P[(cond_b, m)][ix]) for m in ORDER])
    est = stat(np.arange(len(d)))
    boots = [stat(ix) for ix in rc.device_bootstrap_indices(d)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(est), float(lo), float(hi)

# %% [markdown]
# ## E6-a. Policy versus Combined on `S_same` (1,448 cases)
#
# On `S_same`, Policy GT equals Combined GT, so the matched and common references coincide.
# Unit of inference: LLM (n = 10), score = median over devices of the per-device BA (Table 2
# convention). Per-LLM McNemar tests on case-level correctness are exploratory (BH over 10).

# %%
m_same = S["S_same"].to_numpy()
rows = []
for m in ORDER:
    bp = rc.per_device_scores(df, "policy", m, mask=m_same)
    bc = rc.per_device_scores(df, "combined", m, mask=m_same)
    d = df[m_same]
    cp = (d[rc.pred_col("policy", m)] == d.gt_policy).to_numpy()
    cc = (d[rc.pred_col("combined", m)] == d.gt_combined).to_numpy()
    mc = rc.mcnemar_exact(cp, cc)
    rows.append(dict(model=m, ba_policy_median_dev=bp.median(), ba_combined_median_dev=bc.median(),
                     ba_policy_pooled=rc.score(df, "policy", m, mask=m_same),
                     ba_combined_pooled=rc.score(df, "combined", m, mask=m_same),
                     acc_policy=cp.mean(), acc_combined=cc.mean(),
                     n_policy_only_correct=mc["a_only"], n_combined_only_correct=mc["b_only"], mcnemar_p=mc["p"]))
e6a = pd.DataFrame(rows)
e6a["diff_median_dev"] = e6a.ba_policy_median_dev - e6a.ba_combined_median_dev
e6a["diff_pooled"] = e6a.ba_policy_pooled - e6a.ba_combined_pooled
e6a["mcnemar_p_bh"] = rc.bh(e6a.mcnemar_p)
p_main = rc.wilcoxon_p(e6a.ba_policy_median_dev, e6a.ba_combined_median_dev)
est, lo, hi = pooled_diff_ci(m_same, "policy", "combined")
# within each label
lab_rows = []
for lab in [rc.YES, rc.NO, rc.UNK]:
    mk = m_same & (df.gt_policy == lab).to_numpy()
    ap = np.array([rc.score(df, "policy", m, metric="acc", mask=mk) for m in ORDER])
    ac = np.array([rc.score(df, "combined", m, metric="acc", mask=mk) for m in ORDER])
    e, l, h = pooled_diff_ci(mk, "policy", "combined", metric="acc")
    lab_rows.append(dict(label=rc.LABEL_NAME[lab], n_cases=int(mk.sum()), median_acc_policy=np.median(ap),
                         median_acc_combined=np.median(ac), median_paired_diff=np.median(ap - ac),
                         diff_ci_lo=l, diff_ci_hi=h, n_llms_policy_better=int((ap > ac).sum()),
                         n_llms_combined_better=int((ac > ap).sum()), wilcoxon_p=rc.wilcoxon_p(ap, ac)))
e6a_lab = pd.DataFrame(lab_rows)
e6a_lab["holm_p"] = rc.holm(e6a_lab.wilcoxon_p)
rc.save_table(e6a, OUT / "e6a_policy_vs_combined_same_label_per_llm.csv", man, index=False)
rc.save_table(e6a_lab, OUT / "e6a_policy_vs_combined_by_label.csv", man, index=False)
summary["e6a"] = dict(n_cases=int(m_same.sum()), median_policy=float(e6a.ba_policy_median_dev.median()),
                      median_combined=float(e6a.ba_combined_median_dev.median()),
                      median_paired_diff_median_dev=float(e6a.diff_median_dev.median()),
                      n_llms_policy_better=int((e6a.diff_median_dev > 0).sum()), wilcoxon_p=p_main,
                      pooled_median_paired_diff=est, pooled_ci=[lo, hi],
                      n_mcnemar_bh_sig=int((e6a.mcnemar_p_bh < 0.05).sum()),
                      n_mcnemar_bh_sig_policy_better=int(((e6a.mcnemar_p_bh < 0.05) & (e6a.diff_pooled > 0)).sum()))
print(json.dumps(summary["e6a"], indent=1))
display(e6a_lab.round(3))
e6a.round(3)

# %% [markdown]
# ## E6-b. Cases where only the manual answers (`S_manual_adds`, 157) and conflicts (`S_conflict`, 5)
#
# On `S_manual_adds`, Policy GT is Unknown and Combined GT (= Manual GT) is Yes or No.
# - Policy correct = the model answers "Unknown" with the policy (what the policy supports).
# - Combined correct = the model gives the Combined GT answer (it used the added manual).
# - Manual correct (reference) = the model gives that answer when it reads the manual alone.

# %%
m_add = S["S_manual_adds"].to_numpy()
d = df[m_add]
rows = []
for m in ORDER:
    pp, pc, pm = d[rc.pred_col("policy", m)], d[rc.pred_col("combined", m)], d[rc.pred_col("manual", m)]
    g = d.gt_combined
    rows.append(dict(model=m, n=len(d), policy_unknown_share=(pp == 2).mean(),
                     policy_matches_combined_gt=(pp == g).mean(),
                     combined_matches_combined_gt=(pc == g).mean(), combined_unknown_share=(pc == 2).mean(),
                     combined_opposite_share=(pc.isin([0, 1]) & (pc != g)).mean(),
                     manual_matches_manual_gt=(pm == d.gt_manual).mean(),
                     combined_correct_given_manual_correct=((pc == g) & (pm == g)).sum() / max((pm == g).sum(), 1)))
e6b = pd.DataFrame(rows)
rc.save_table(e6b, OUT / "e6b_manual_adds_per_llm.csv", man, index=False)
dist = d.gt_combined.map(rc.LABEL_NAME).value_counts().to_dict()
cf = df[S["S_conflict"].to_numpy()]
conf_rows = []
for r in cf.itertuples():
    row = {"case_id": r.case_id, "category": r.category, "gt_manual": rc.LABEL_NAME[r.gt_manual],
           "gt_policy": rc.LABEL_NAME[r.gt_policy], "gt_combined": rc.LABEL_NAME[r.gt_combined]}
    for m in ORDER:
        row[f"{m}_policy"] = rc.LABEL_NAME.get(getattr(r, rc.pred_col("policy", m)))
        row[f"{m}_combined"] = rc.LABEL_NAME.get(getattr(r, rc.pred_col("combined", m)))
    conf_rows.append(row)
e6b_conf = pd.DataFrame(conf_rows)
rc.save_table(e6b_conf, OUT / "e6b_conflict_cases.csv", man, index=False)
conf_summary = {"policy_answers_equal_policy_gt": int(sum((cf[rc.pred_col("policy", m)] == cf.gt_policy).sum() for m in ORDER)),
                "combined_answers_equal_combined_gt": int(sum((cf[rc.pred_col("combined", m)] == cf.gt_combined).sum() for m in ORDER)),
                "n_answers": 5 * 10}
summary["e6b"] = dict(n_cases=int(m_add.sum()), combined_gt_distribution=dist,
                      policy_unknown_share_range=[float(e6b.policy_unknown_share.min()), float(e6b.policy_unknown_share.max())],
                      policy_unknown_share_median=float(e6b.policy_unknown_share.median()),
                      combined_correct_range=[float(e6b.combined_matches_combined_gt.min()), float(e6b.combined_matches_combined_gt.max())],
                      combined_correct_median=float(e6b.combined_matches_combined_gt.median()),
                      manual_correct_median=float(e6b.manual_matches_manual_gt.median()),
                      conflicts=conf_summary)
print(json.dumps(summary["e6b"], indent=1))
e6b.round(3)

# %% [markdown]
# ## E6-c. Table 2 under the common reference

# %%
sc_mat, pw_mat, fr_mat = an.table2_tests(df, reference="matched")
sc_com, pw_com, fr_com = an.table2_tests(df, reference="common")
t2 = pw_mat[["group1", "group2", "median_group1", "median_group2", "delta_median", "median_paired_diff",
             "n_llms_group1_better", "holm_p"]].merge(
    pw_com[["group1", "group2", "median_group1", "median_group2", "delta_median", "median_paired_diff",
            "n_llms_group1_better", "raw_p", "holm_p"]], on=["group1", "group2"], suffixes=("_matched", "_common"))
rc.save_table(t2, OUT / "e6c_table2_matched_vs_common.csv", man, index=False)
rc.save_table(pd.DataFrame({"matched": sc_mat.median(), "common": sc_com.median()}), OUT / "e6c_condition_medians.csv", man)
rc.save_table(sc_com, OUT / "e6c_per_llm_common.csv", man)
# bootstrap CI of Policy - Combined under the common reference (pooled BA over all 1,610 cases)
est_c, lo_c, hi_c = pooled_diff_ci(np.ones(len(df), bool), "policy", "combined", reference="common")
est_pm, lo_pm, hi_pm = pooled_diff_ci(np.ones(len(df), bool), "policy", "manual", reference="common")
# best condition per device (mean over LLMs), both references
best = []
for ref in ["matched", "common"]:
    for dev in sorted(df.device.unique()):
        mk = (df.device == dev).to_numpy()
        means = {c: np.mean([rc.score(df, c, m, ref, mask=mk) for m in ORDER]) for c in rc.CONDITIONS}
        best.append(dict(reference=ref, device=dev, best=max(means, key=means.get), **means))
best = pd.DataFrame(best)
rc.save_table(best, OUT / "e6c_best_condition_per_device.csv", man, index=False)
summary["e6c"] = dict(friedman_matched=fr_mat, friedman_common=fr_com,
                      medians_common=sc_com.median().round(4).to_dict(),
                      pairs=t2.round(4).to_dict(orient="records"),
                      policy_minus_combined_common_pooled=[est_c, lo_c, hi_c],
                      policy_minus_manual_common_pooled=[est_pm, lo_pm, hi_pm],
                      best_counts={ref: best[best.reference == ref].best.value_counts().to_dict() for ref in ["matched", "common"]})
print(json.dumps({k: summary["e6c"][k] for k in ["friedman_common", "medians_common", "best_counts",
                                                 "policy_minus_combined_common_pooled"]}, indent=1))
t2.round(4)

# %% [markdown]
# ## E6-d. Category comparison under the common reference
#
# ### Figure 5 values (Delta BA = BA(context) - BA(No Context), per category and LLM)

# %%
cats = df.category.drop_duplicates().tolist()
nc = an.category_scores(df, "nocontext", "matched", legacy_round=False)
delta = {}
for ref in ["matched", "common"]:
    for c in rc.WITH_CONTEXT:
        dm = an.category_scores(df, c, ref, legacy_round=False) - nc
        dm["median"] = dm[ORDER].median(axis=1)
        delta[(ref, c)] = dm
        rc.save_table(dm.round(4), OUT / f"e6d_fig5_delta_{c}_{ref}.csv", man)
fig5_cmp = pd.DataFrame({f"{c}_{ref}": delta[(ref, c)]["median"] for ref in ["matched", "common"] for c in rc.WITH_CONTEXT})
fig5_cmp["policy_minus_manual_matched"] = fig5_cmp.policy_matched - fig5_cmp.manual_matched
fig5_cmp["policy_minus_manual_common"] = fig5_cmp.policy_common - fig5_cmp.manual_common
rc.save_table(fig5_cmp.round(4), OUT / "e6d_fig5_median_column_matched_vs_common.csv", man)
fig5_cmp.round(3)

# %%
def heat(ref, title_suffix, path):
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.02,
                        subplot_titles=[f"{rc.COND_DISPLAY[c]} - No Context" for c in rc.WITH_CONTEXT])
    x = [rc.MODEL_DISPLAY[m] for m in ORDER] + ["Median"]
    for j, c in enumerate(rc.WITH_CONTEXT, start=1):
        z = delta[(ref, c)][ORDER + ["median"]].to_numpy()
        fig.add_trace(go.Heatmap(z=z, x=x, y=cats, zmin=-1, zmax=1, colorscale="RdBu", reversescale=False,
                                 text=np.round(z, 2), texttemplate="%{text}", textfont={"size": 9},
                                 showscale=(j == 3), colorbar=dict(title="Delta BA")), row=1, col=j)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-60)
    fig.update_layout(template=rc.PLOT_TEMPLATE, height=760, width=1500,
                      title=f"Delta BA per category and LLM ({title_suffix})", margin=dict(l=10, r=10, t=70, b=10))
    rc.save_fig(fig, path, man)
    return fig

heat("common", "common reference: every condition scored against Combined GT; draft, not for the paper",
     OUT / "e6d_fig5_common_reference_draft.pdf").show()

# %% [markdown]
# ### Table 11 under the common reference

# %%
t11_mat = an.category_manual_vs_policy(df, reference="matched")
t11_com = an.category_manual_vs_policy(df, reference="common")
t11 = t11_mat[["category", "median_diff_manual_minus_policy", "direction", "sig_one_sided_uncorrected", "holm_p_two_sided"]].merge(
    t11_com[["category", "median_diff_manual_minus_policy", "direction", "n_llms_manual_better", "n_llms_policy_better",
             "p_manual_greater", "p_policy_greater", "sig_one_sided_uncorrected", "p_two_sided", "holm_p_two_sided"]],
    on="category", suffixes=("_matched", "_common"))
rc.save_table(t11, OUT / "e6d_table11_matched_vs_common.csv", man, index=False)
cnt = lambda t, ref: {"Manual": int(((t[f"direction_{ref}"] == "Manual") & t[f"sig_one_sided_uncorrected_{ref}"]).sum()),
                      "Policy": int(((t[f"direction_{ref}"] == "Policy") & t[f"sig_one_sided_uncorrected_{ref}"]).sum()),
                      "Manual_holm": int(((t[f"direction_{ref}"] == "Manual") & (t[f"holm_p_two_sided_{ref}"] < 0.05)).sum()),
                      "Policy_holm": int(((t[f"direction_{ref}"] == "Policy") & (t[f"holm_p_two_sided_{ref}"] < 0.05)).sum())}
summary["e6d"] = dict(matched=cnt(t11, "matched"), common=cnt(t11, "common"),
                      flips=t11[(t11.direction_matched != t11.direction_common)].category.tolist(),
                      policy_sig_matched_not_common=t11[(t11.direction_matched == "Policy") & t11.sig_one_sided_uncorrected_matched
                                                        & ~((t11.direction_common == "Policy") & t11.sig_one_sided_uncorrected_common)].category.tolist())
print(json.dumps(summary["e6d"], indent=1))
t11.round(3)

# %% [markdown]
# ### The Offline Functionality example

# %%
cat = "Offline Functionality"
mk = (df.category == cat).to_numpy()
d = df[mk]
gtd = {r: d[f"gt_{r}"].map(rc.LABEL_NAME).value_counts().to_dict() for r in ["policy", "manual", "combined"]}
rows = []
for m in ORDER:
    pp, pm = d[rc.pred_col("policy", m)], d[rc.pred_col("manual", m)]
    sil = (d.gt_policy == 2)
    rows.append(dict(model=m,
                     policy_ba_matched=rc.score(df, "policy", m, "matched", mask=mk),
                     manual_ba_matched=rc.score(df, "manual", m, "matched", mask=mk),
                     policy_ba_common=rc.score(df, "policy", m, "common", mask=mk),
                     manual_ba_common=rc.score(df, "manual", m, "common", mask=mk),
                     policy_correct_unknown_when_policy_silent=int(((pp == 2) & sil).sum()),
                     policy_correct_total_matched=int((pp == d.gt_policy).sum()),
                     policy_correct_total_common=int((pp == d.gt_combined).sum())))
off = pd.DataFrame(rows)
off["diff_matched_manual_minus_policy"] = off.manual_ba_matched - off.policy_ba_matched
off["diff_common_manual_minus_policy"] = off.manual_ba_common - off.policy_ba_common
off["share_policy_correct_from_unknown"] = off.policy_correct_unknown_when_policy_silent / off.policy_correct_total_matched
rc.save_table(off, OUT / "e6d_offline_functionality_example.csv", man, index=False)
summary["e6d_offline"] = dict(n_cases=int(mk.sum()), gt_distribution=gtd,
                              median_policy_ba_matched=float(off.policy_ba_matched.median()),
                              median_manual_ba_matched=float(off.manual_ba_matched.median()),
                              median_diff_matched=float(off.diff_matched_manual_minus_policy.median()),
                              median_policy_ba_common=float(off.policy_ba_common.median()),
                              median_manual_ba_common=float(off.manual_ba_common.median()),
                              median_diff_common=float(off.diff_common_manual_minus_policy.median()),
                              median_share_policy_correct_from_unknown=float(off.share_policy_correct_from_unknown.median()))
print(json.dumps(summary["e6d_offline"], indent=1))
off.round(3)

# %%
(OUT / "e6_summary.json").write_text(json.dumps(summary, indent=1, default=float))
man.add_output(OUT / "e6_summary.json")
man.write();
