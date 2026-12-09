# %% [markdown]
# # E2. Three-way agreement and the effect of label uncertainty
#
# Revision plan, Section 3, E2 (C3-a, E4-d, editors' item 2).
# - E2-a: agreement before adjudication (raw, Cohen's kappa, Gwet's AC1, Krippendorff's alpha;
#   three-way labels and F1 only; device-bootstrap 95% intervals), agreement by final label and by
#   category, adjudication outcomes, and the sensitivity check for the 43 invalid responses.
# - E2-b: label prevalence and AC1 next to kappa.
# - E2-c: agreed-only robustness on `S_agreed_all` (954 cases) for Table 2, Finding 4, and
#   Finding 5. The Finding 3 part needs E1 and is not run here.
#
# Three-way label of an annotator: Unknown if F2 = 0; Yes if F1 = 1; No if F1 = 0 (invalid
# F1 = 1 with F2 = 0 maps to Unknown). Bootstrap: 2,000 resamples of the 14 devices, seed 20261102.
# With 14 clusters the intervals are approximate.

# %%
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from iotqa import common as rc
from iotqa.common import display
from iotqa import analyses as an
from iotqa import routing as rt

OUT = rc.out_dir("annotator_agreement")
man = rc.Manifest("analysis/annotator_agreement.py", OUT,
                  seeds={"device_bootstrap": rc.BOOT_SEED, "n_boot": rc.N_BOOT})
man.add_input(rc.MAIN_CSV)
df = rc.load_cases()
S = rc.subsets(df)
print({k: int(v.sum()) for k, v in S.items()})

# %% [markdown]
# ## E2-a. Agreement before adjudication

# %%
# Long table: one row per single-document case (3,220 rows)
long = []
for doc in rc.DOCS:
    t = pd.DataFrame({
        "case_id": df.case_id, "device": df.device, "category": df.category, "doc": doc,
        "a1": df[f"ann3_a1_{doc}"], "a2": df[f"ann3_a2_{doc}"],
        "f1_a1": df[f"f1_a1_{doc}"], "f1_a2": df[f"f1_a2_{doc}"],
        "inv_a1": df[f"invalid_a1_{doc}"], "inv_a2": df[f"invalid_a2_{doc}"],
        "final": df[f"gt_{doc}"], "escalated": ~df[f"agreed_f1f2_{doc}"]})
    long.append(t)
long = pd.concat(long, ignore_index=True)
CATS3 = [0, 1, 2]
CATS2 = [0, 1]


def stats_with_ci(d: pd.DataFrame, x: str, y: str, cats) -> dict:
    """Point estimates and device-bootstrap percentile intervals for the four statistics."""
    a, b = d[x].to_numpy(float), d[y].to_numpy(float)
    est = rc.agreement_stats(a, b, cats)
    idx = rc.device_bootstrap_indices(d, rc.N_BOOT, rc.BOOT_SEED)
    keys = ["raw_agreement", "cohen_kappa", "gwet_ac1", "kripp_alpha"]
    boots = np.array([[rc.raw_agreement(a[i], b[i]), rc.cohen_kappa(a[i], b[i], cats),
                       rc.gwet_ac1(a[i], b[i], cats), rc.krippendorff_alpha_nominal(a[i], b[i])] for i in idx])
    out = {"n": est["n"]}
    for j, k in enumerate(keys):
        lo, hi = np.nanpercentile(boots[:, j], [2.5, 97.5])
        out[k], out[f"{k}_lo"], out[f"{k}_hi"] = est[k], lo, hi
    return out


rows = []
for labels, x, y, cats in [("three-way", "a1", "a2", CATS3), ("F1 only", "f1_a1", "f1_a2", CATS2)]:
    for scope in ["manual", "policy", "pooled"]:
        d = long if scope == "pooled" else long[long.doc == scope]
        rows.append({"labels": labels, "document": scope, **stats_with_ci(d, x, y, cats)})
agree = pd.DataFrame(rows)
rc.save_table(agree, OUT / "e2a_agreement_summary.csv", man, index=False)
fmt = lambda r, k: f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"
pd.DataFrame([{**{c: r[c] for c in ["labels", "document", "n"]},
               **{k: fmt(r, k) for k in ["raw_agreement", "cohen_kappa", "gwet_ac1", "kripp_alpha"]}}
              for _, r in agree.iterrows()])

# %% [markdown]
# ### Agreement by final label and by question category (appendix)

# %%
by_label = (long.assign(agree=lambda t: t.a1 == t.a2)
            .groupby(["doc", "final"]).agg(n=("agree", "size"), raw_agreement=("agree", "mean"),
                                            share_escalated=("escalated", "mean")).reset_index())
by_label["final"] = by_label["final"].map(rc.LABEL_NAME)
rc.save_table(by_label, OUT / "e2a_agreement_by_final_label.csv", man, index=False)
cat_rows = []
for (doc, cat), g in long.groupby(["doc", "category"], sort=False):
    st = rc.agreement_stats(g.a1, g.a2, CATS3)
    cat_rows.append({"doc": doc, "category": cat, **st,
                     "share_unknown_final": float((g.final == 2).mean())})
by_cat = pd.DataFrame(cat_rows)
rc.save_table(by_cat, OUT / "e2a_agreement_by_category.csv", man, index=False)
display(by_label)
by_cat.pivot(index="category", columns="doc", values=["raw_agreement", "cohen_kappa", "gwet_ac1"]).round(2)

# %% [markdown]
# ### Adjudication outcomes

# %%
adj = []
for doc in rc.DOCS:
    t = long[long.doc == doc]
    dis = t[t.a1 != t.a2]
    chose_a1 = int((dis.final == dis.a1).sum())
    chose_a2 = int((dis.final == dis.a2).sum())
    third = int(((dis.final != dis.a1) & (dis.final != dis.a2)).sum())
    esc_agree3 = t[t.escalated & (t.a1 == t.a2)]
    adj.append(dict(doc=doc, escalated_f1_or_f2_differ=int(t.escalated.sum()),
                    three_way_disagreements=len(dis), final_equals_a1=chose_a1, final_equals_a2=chose_a2,
                    final_third_label=third,
                    escalated_but_three_way_agree=len(esc_agree3),
                    of_which_final_equals_shared_label=int((esc_agree3.final == esc_agree3.a1).sum()),
                    agreed_f1f2_but_final_differs=int(((~t.escalated) & (t.final != t.a1)).sum())))
adj = pd.DataFrame(adj)
adj.loc[len(adj)] = ["pooled"] + adj.drop(columns="doc").sum().tolist()
rc.save_table(adj, OUT / "e2a_adjudication_outcomes.csv", man, index=False)
third_detail = long[(long.a1 != long.a2) & (long.final != long.a1) & (long.final != long.a2)]
third_detail = third_detail.assign(a1=third_detail.a1.map(rc.LABEL_NAME), a2=third_detail.a2.map(rc.LABEL_NAME),
                                   final=third_detail.final.map(rc.LABEL_NAME))
rc.save_table(third_detail[["case_id", "doc", "category", "a1", "a2", "final"]],
              OUT / "e2a_third_label_cases.csv", man, index=False)
display(adj)
pd.crosstab([third_detail.a1, third_detail.a2], third_detail.final)

# %% [markdown]
# ### Sensitivity: the 43 invalid responses counted as disagreements
#
# An invalid response (F1 = 1, F2 = 0) is coded as a separate value that never matches the other
# annotator (code 3 for annotator 1, code 4 for annotator 2). Kappa and alpha use the observed
# codes; AC1 keeps the three-category scale (the invalid codes never match and add no category).

# %%
sens = long.copy()
sens["a1s"] = np.where(sens.inv_a1, 3, sens.a1)
sens["a2s"] = np.where(sens.inv_a2, 4, sens.a2)
srows = []
for scope in ["manual", "policy", "pooled"]:
    d = sens if scope == "pooled" else sens[sens.doc == scope]
    base = rc.agreement_stats(d.a1, d.a2, CATS3)
    alt = rc.agreement_stats(d.a1s, d.a2s, CATS3)
    srows.append({"document": scope, "n_cases_with_invalid": int((d.inv_a1 | d.inv_a2).sum()),
                  **{f"{k}_main": base[k] for k in ["raw_agreement", "cohen_kappa", "gwet_ac1", "kripp_alpha"]},
                  **{f"{k}_invalid_as_disagree": alt[k] for k in ["raw_agreement", "cohen_kappa", "gwet_ac1", "kripp_alpha"]}})
sens_t = pd.DataFrame(srows)
rc.save_table(sens_t, OUT / "e2a_sensitivity_invalid.csv", man, index=False)
sens_t.round(3).T

# %% [markdown]
# ## E2-b. Why kappa is low: label prevalence and chance agreement

# %%
prev = []
for scope in ["manual", "policy", "pooled"]:
    d = long if scope == "pooled" else long[long.doc == scope]
    lab = pd.concat([d.a1, d.a2])
    a, b = d.a1.to_numpy(float), d.a2.to_numpy(float)
    po = rc.raw_agreement(a, b)
    pe_k = sum(np.mean(a == c) * np.mean(b == c) for c in CATS3)
    pi = np.array([(np.mean(a == c) + np.mean(b == c)) / 2 for c in CATS3])
    pe_ac1 = float(np.sum(pi * (1 - pi)) / 2)
    prev.append({"document": scope, "share_yes": float((lab == 1).mean()), "share_no": float((lab == 0).mean()),
                 "share_unknown": float((lab == 2).mean()),
                 "final_share_yes": float((d.final == 1).mean()), "final_share_no": float((d.final == 0).mean()),
                 "final_share_unknown": float((d.final == 2).mean()),
                 "observed_agreement": po, "chance_agreement_kappa": pe_k, "chance_agreement_ac1": pe_ac1,
                 "cohen_kappa": rc.cohen_kappa(a, b, CATS3), "gwet_ac1": rc.gwet_ac1(a, b, CATS3)})
prev = pd.DataFrame(prev)
rc.save_table(prev, OUT / "e2b_prevalence_and_chance_agreement.csv", man, index=False)
prev.round(3).T

# %% [markdown]
# ## E2-c. Agreed-only robustness (`S_agreed_all`, 954 cases)
#
# ### Table 2 (matched reference)

# %%
sc_full, pw_full, fr_full = an.table2_tests(df)
sc_ag, pw_ag, fr_ag = an.table2_tests(df, mask=S["S_agreed_all"])
# secondary: condition-specific agreed sets
mbc = {"policy": df.agreed_3way_policy.to_numpy(), "manual": df.agreed_3way_manual.to_numpy(),
       "combined": S["S_agreed_all"].to_numpy(), "nocontext": S["S_agreed_all"].to_numpy()}
sc_cs, pw_cs, fr_cs = an.table2_tests(df, masks_by_cond=mbc)
cmp = pw_full[["group1", "group2", "delta_median", "holm_p"]].rename(columns={"delta_median": "delta_all", "holm_p": "holm_p_all"})
cmp = cmp.join(pw_ag[["delta_median", "median_paired_diff", "n_llms_group1_better", "holm_p"]].rename(
    columns={"delta_median": "delta_agreed", "median_paired_diff": "median_paired_diff_agreed",
             "n_llms_group1_better": "n_llms_g1_better_agreed", "holm_p": "holm_p_agreed"}))
cmp = cmp.join(pw_cs[["delta_median", "holm_p"]].rename(columns={"delta_median": "delta_condition_specific",
                                                                 "holm_p": "holm_p_condition_specific"}))
cmp["same_direction"] = np.sign(cmp.delta_all) == np.sign(cmp.delta_agreed)
cmp["same_decision"] = (cmp.holm_p_all < 0.05) == (cmp.holm_p_agreed < 0.05)
rc.save_table(cmp, OUT / "e2c_table2_agreed.csv", man, index=False)
med = pd.DataFrame({"all_1610": sc_full.median(), "agreed_954": sc_ag.median(), "condition_specific": sc_cs.median()})
rc.save_table(med, OUT / "e2c_table2_agreed_medians.csv", man)
rc.save_table(sc_ag, OUT / "e2c_table2_agreed_per_llm.csv", man)
print("Friedman all:", fr_full, " agreed:", fr_ag, " condition-specific:", fr_cs)
display(med.round(3))
cmp.round(4)

# %% [markdown]
# ### Finding 4: Manual versus Policy per category on agreed cases
#
# Same test as the published Table 11 (category BA per LLM, Wilcoxon over 10 LLMs, one-sided
# p < 0.05, uncorrected). We count how many of the 16 published significant categories keep the
# same direction and stay significant. Categories with fewer than 14 agreed cases (fewer than one
# per device) are flagged as small.

# %%
f4_all = an.category_manual_vs_policy(df)
f4_ag = an.category_manual_vs_policy(df, mask=S["S_agreed_all"])
f4 = f4_all[["category", "n_cases", "median_diff_manual_minus_policy", "direction", "sig_one_sided_uncorrected"]].merge(
    f4_ag[["category", "n_cases", "median_diff_manual_minus_policy", "direction", "sig_one_sided_uncorrected",
           "p_two_sided", "holm_p_two_sided"]], on="category", suffixes=("_all", "_agreed"))
f4["small_agreed_set"] = f4.n_cases_agreed < 14
f4["same_direction"] = f4.direction_all == f4.direction_agreed
pub_sig = f4[f4.sig_one_sided_uncorrected_all]
f4_summary = {
    "published_significant": int(len(pub_sig)),
    "same_direction_on_agreed": int(pub_sig.same_direction.sum()),
    "same_direction_and_significant_on_agreed": int((pub_sig.same_direction & pub_sig.sig_one_sided_uncorrected_agreed).sum()),
    "small_agreed_set_among_published_significant": int(pub_sig.small_agreed_set.sum()),
    "significant_on_agreed_not_in_published": int((~f4.sig_one_sided_uncorrected_all & f4.sig_one_sided_uncorrected_agreed).sum()),
}
rc.save_table(f4, OUT / "e2c_finding4_agreed.csv", man, index=False)
print(f4_summary)
f4.round(3)

# %% [markdown]
# ### Finding 5: Table 4 with mappings re-learned on agreed cases only
#
# The routing (Policy baseline, leave-one-device-out, all-device) is trained and evaluated on the
# 954 agreed cases. Panels: (a) Combined GT definitive (BA), (b) Combined GT Unknown (accuracy).
# LLM columns only.

# %%
def table4_llm(d: pd.DataFrame) -> pd.DataFrame:
    av = (d.gt_combined != 2).to_numpy()
    rows = []
    for m in rc.MODELS:
        r = {"model": m}
        maps = {"policy": rt.apply_mapping(d, m, pd.Series("policy", index=sorted(d.q_idx.unique()))),
                "lodo": rt.apply_mapping(d, m, rt.mapping_lodo(d, m), per_device=True),
                "all": rt.apply_mapping(d, m, rt.mapping_all_device(d, m))}
        for k, tab in maps.items():
            g, p = tab["gt"].to_numpy(), tab["pred"].to_numpy()
            r[f"a_{k}"] = 100 * rc.balanced_accuracy(g[av], p[av])
            r[f"b_{k}"] = 100 * rc.balanced_accuracy(g[~av], p[~av])
        rows.append(r)
    t = pd.DataFrame(rows).set_index("model")
    for pnl in "ab":
        t[f"{pnl}_gain_lodo"] = t[f"{pnl}_lodo"] - t[f"{pnl}_policy"]
        t[f"{pnl}_gain_all"] = t[f"{pnl}_all"] - t[f"{pnl}_policy"]
    return t


t4_all = table4_llm(df)
t4_ag = table4_llm(df[S["S_agreed_all"]].copy())
f5 = []
for name, t in [("all_1610", t4_all), ("agreed_954", t4_ag)]:
    for pnl in "ab":
        for k in ["lodo", "all"]:
            g = t[f"{pnl}_gain_{k}"]
            f5.append(dict(case_set=name, panel=pnl, method=k, n_llms_improved=int((g > 0).sum()),
                           mean_gain_pp=float(g.mean()), median_gain_pp=float(g.median()),
                           wilcoxon_p=rc.wilcoxon_p(g)))
f5 = pd.DataFrame(f5)
rc.save_table(t4_ag.round(2), OUT / "e2c_finding5_table4_agreed.csv", man)
rc.save_table(f5, OUT / "e2c_finding5_summary.csv", man, index=False)
n_agreed_av = int((df[S["S_agreed_all"]].gt_combined != 2).sum())
print("agreed cases: info-available", n_agreed_av, "info-unavailable", int(S["S_agreed_all"].sum()) - n_agreed_av)
f5.round(3)

# %% [markdown]
# ## Summary for the report

# %%
r = agree.set_index(["labels", "document"])
summary = {
    "three_way": {d: {k: [round(r.loc[("three-way", d), k], 3), round(r.loc[("three-way", d), k + "_lo"], 3),
                          round(r.loc[("three-way", d), k + "_hi"], 3)] for k in ["raw_agreement", "cohen_kappa", "gwet_ac1", "kripp_alpha"]}
                  for d in ["manual", "policy", "pooled"]},
    "f1_only": {d: {k: [round(r.loc[("F1 only", d), k], 3), round(r.loc[("F1 only", d), k + "_lo"], 3),
                        round(r.loc[("F1 only", d), k + "_hi"], 3)] for k in ["raw_agreement", "cohen_kappa", "gwet_ac1", "kripp_alpha"]}
                for d in ["manual", "policy", "pooled"]},
    "adjudication": adj.to_dict(orient="records"),
    "sensitivity_invalid": sens_t.round(4).to_dict(orient="records"),
    "prevalence": prev.round(4).to_dict(orient="records"),
    "table2_agreed": cmp.round(4).to_dict(orient="records"),
    "table2_medians": med.round(4).to_dict(),
    "friedman": {"all": fr_full, "agreed": fr_ag, "condition_specific": fr_cs},
    "finding4_agreed": f4_summary,
    "finding5_agreed": f5.round(4).to_dict(orient="records"),
}
import json
(OUT / "e2_summary.json").write_text(json.dumps(summary, indent=1, default=float))
man.add_output(OUT / "e2_summary.json")
man.write()
print(json.dumps(summary["three_way"], indent=1))
