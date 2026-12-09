# %% [markdown]
# # E7. Document selection on unseen questions (C5, C1-c) and corrected human scores (E8-b)
#
# Methods per LLM (selection rule as in Table 4: highest standard accuracy on the training cases;
# ties go to Policy):
# - Policy: always Policy (baseline).
# - LODO: per-EQ mapping learned on the other 13 devices (existing).
# - All-device: per-EQ mapping learned on all 14 devices (existing; in-sample upper bound).
# - LOQO-cat (new, unseen question): EQ q in category k uses the other EQs of k on all 14 devices.
# - LOQO-cat x LODO (new, unseen question and unseen device): EQ q on test device d uses the other
#   EQs of k on the other 13 devices.
# - Singleton categories (Special Data Handling, Privacy Policy, Laws and Standards) use Policy in
#   both new methods (pre-registered).
#
# Evaluation as in Table 4: panel (a) Combined GT definitive (N = 762, BA); panel (b) Combined GT
# Unknown (N = 848, accuracy). Primary: matched reference (each answer scored against the GT of the
# selected document). Secondary: common reference (selection and scoring against Combined GT).
#
# Human reference (E8-b): the annotators of the selected document, scored with the same metric
# as the LLMs in each panel (BA in panel a, accuracy in panel b). Primary: invalid responses ->
# Unknown (plan rule, no case dropped). Also reported: the original treatment (invalid responses
# dropped) with the corrected metric, to separate the two changes.

# %%
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

from iotqa import common as rc
from iotqa.common import display
from iotqa import routing as rt

OUT = rc.out_dir("document_selection")
man = rc.Manifest("analysis/document_selection.py", OUT,
                  seeds={"device_bootstrap": rc.BOOT_SEED, "n_boot": rc.N_BOOT})
man.add_input(rc.MAIN_CSV)
df = rc.load_cases()
AV = (df.gt_combined != 2).to_numpy()
METHODS = ["policy", "lodo", "all_device", "loqo_cat", "loqo_cat_lodo"]
singletons = df.groupby("category").q_idx.nunique().pipe(lambda s: s[s == 1].index.tolist())
print("singleton categories:", singletons, "| N panel a:", int(AV.sum()), "| N panel b:", int((~AV).sum()))


def method_tables(model: str, reference: str) -> dict:
    loqo, loqo_lodo = rt.loqo_cat_mappings(df, model, reference)
    q_all = range(1, 116)
    return {
        "policy": rt.apply_mapping(df, model, pd.Series("policy", index=q_all), reference),
        "lodo": rt.apply_mapping(df, model, rt.mapping_lodo(df, model, reference), reference, per_device=True),
        "all_device": rt.apply_mapping(df, model, rt.mapping_all_device(df, model, reference), reference),
        "loqo_cat": rt.apply_mapping(df, model, loqo, reference),
        "loqo_cat_lodo": rt.apply_mapping(df, model, loqo_lodo, reference, per_device=True),
    }


def human_scores(tab: pd.DataFrame, reference: str, invalid: str) -> dict:
    a1, a2, g = rt.human_labels_for_mapping(df, tab["doc"], invalid=invalid)
    if reference == "common":
        g = df.gt_combined.to_numpy(float)
    drop = invalid == "nan"
    return {"a": rt.human_score(g[AV], a1[AV], a2[AV], "ba", drop),
            "b": rt.human_score(g[~AV], a1[~AV], a2[~AV], "acc", drop),
            "a_acc": rt.human_score(g[AV], a1[AV], a2[AV], "acc", drop)}


rows, docs_used, tabs_keep = [], [], {}
for reference in ["matched", "common"]:
    for m in rc.MODELS:
        tabs = method_tables(m, reference)
        tabs_keep[(reference, m)] = tabs
        for k, tab in tabs.items():
            g, p = tab["gt"].to_numpy(), tab["pred"].to_numpy()
            r = dict(reference=reference, model=m, method=k,
                     llm_a=rc.balanced_accuracy(g[AV], p[AV]), llm_b=rc.accuracy(g[~AV], p[~AV]),
                     llm_a_acc=rc.accuracy(g[AV], p[AV]))
            hs = human_scores(tab, reference, "unknown")
            ho = human_scores(tab, reference, "nan")
            r.update(human_a=hs["a"], human_b=hs["b"], human_a_acc_invalid_unknown=hs["a_acc"],
                     human_a_invalid_dropped=ho["a"], human_b_invalid_dropped=ho["b"],
                     human_a_acc_invalid_dropped=ho["a_acc"])
            rows.append(r)
            vc = tab["doc"].value_counts()
            docs_used.append(dict(reference=reference, model=m, method=k, **{d: int(vc.get(d, 0)) for d in rt.DOC_CHOICES}))
res = pd.DataFrame(rows)
rc.save_table(res, OUT / "e7_scores_long.csv", man, index=False)
rc.save_table(pd.DataFrame(docs_used), OUT / "e7_selected_documents.csv", man, index=False)
res.head()

# %% [markdown]
# ## Check: the existing columns reproduce Table 4 (LLM columns; matched reference)

# %%
t = res[res.reference == "matched"].pivot(index="model", columns="method", values=["llm_a", "llm_b"])
check = pd.DataFrame({"a_policy": t[("llm_a", "policy")], "a_lodo": t[("llm_a", "lodo")], "a_all": t[("llm_a", "all_device")],
                      "b_policy": t[("llm_b", "policy")], "b_lodo": t[("llm_b", "lodo")], "b_all": t[("llm_b", "all_device")]}) * 100
print("mean row:", check.mean().round(1).tolist(), "(published 71.2, 75.5, 79.8 | 75.9, 81.0, 83.4)")

# %% [markdown]
# ## Gains over Policy, tests, and device-bootstrap intervals
#
# Bootstrap: the selected document of every case is fixed; devices are resampled (2,000 times)
# and each LLM's panel score is recomputed; the interval is for the mean gain over the 10 LLMs.
# Wilcoxon over the 10 LLMs for LOQO-cat versus Policy and LOQO-cat x LODO versus Policy, Holm over
# these 2 tests within each panel and reference. LODO and all-device rows are descriptive.

# %%
boot_idx = rc.device_bootstrap_indices(df)
summ = []
for reference in ["matched", "common"]:
    for panel, mask, f in [("a", AV, rc.balanced_accuracy), ("b", ~AV, rc.accuracy)]:
        sub_rows = np.flatnonzero(mask)
        for k in ["lodo", "all_device", "loqo_cat", "loqo_cat_lodo"]:
            gains = []
            arrs = []
            for m in rc.MODELS:
                tb, tp = tabs_keep[(reference, m)][k], tabs_keep[(reference, m)]["policy"]
                gains.append(f(tb["gt"].to_numpy()[mask], tb["pred"].to_numpy()[mask]) -
                             f(tp["gt"].to_numpy()[mask], tp["pred"].to_numpy()[mask]))
                arrs.append((tb["gt"].to_numpy(), tb["pred"].to_numpy(), tp["gt"].to_numpy(), tp["pred"].to_numpy()))
            gains = np.array(gains)
            bmeans = []
            for ix in boot_idx:
                ix = ix[mask[ix]]
                bmeans.append(np.mean([f(a[0][ix], a[1][ix]) - f(a[2][ix], a[3][ix]) for a in arrs]))
            lo, hi = np.percentile(bmeans, [2.5, 97.5])
            summ.append(dict(reference=reference, panel=panel, method=k, n_llms_improved=int((gains > 0).sum()),
                             n_llms_hurt=int((gains < 0).sum()), mean_gain_pp=100 * gains.mean(),
                             median_gain_pp=100 * np.median(gains), ci_lo_pp=100 * lo, ci_hi_pp=100 * hi,
                             n_ge_3pp=int((gains >= 0.03).sum()), wilcoxon_p=rc.wilcoxon_p(gains)))
summ = pd.DataFrame(summ)
summ["holm_p_2tests"] = np.nan
for (reference, panel), g in summ.groupby(["reference", "panel"]):
    ix = g[g.method.isin(["loqo_cat", "loqo_cat_lodo"])].index
    summ.loc[ix, "holm_p_2tests"] = rc.holm(summ.loc[ix, "wilcoxon_p"])
rc.save_table(summ, OUT / "e7_gain_summary.csv", man, index=False)
summ.round(3)

# %% [markdown]
# ## Table 4 extended (matched reference, %): LLM and corrected human scores

# %%
mt = res[res.reference == "matched"].set_index(["model", "method"])
cols = {}
for k in METHODS:
    cols[(f"(a) {k}", "LLM")] = mt.xs(k, level="method").llm_a * 100
    cols[(f"(a) {k}", "Human")] = mt.xs(k, level="method").human_a * 100
for k in METHODS:
    cols[(f"(b) {k}", "LLM")] = mt.xs(k, level="method").llm_b * 100
    cols[(f"(b) {k}", "Human")] = mt.xs(k, level="method").human_b * 100
t4x = pd.DataFrame(cols).reindex(rc.MODELS)
t4x.loc["Mean"] = t4x.mean()
t4x.index = [rc.MODEL_DISPLAY.get(i, i) for i in t4x.index]
rc.save_table(t4x.round(1), OUT / "e7_table4_extended_matched.csv", man)
# human score variants for the published mappings (E8-b)
hv = []
for k in ["lodo", "all_device"]:
    g = mt.xs(k, level="method")
    hv.append(dict(method=k,
                   published_style_panel_a_acc_dropped=100 * g.human_a_acc_invalid_dropped.mean(),
                   corrected_metric_panel_a_ba_dropped=100 * g.human_a_invalid_dropped.mean(),
                   corrected_panel_a_ba_invalid_unknown=100 * g.human_a.mean(),
                   panel_b_acc_dropped=100 * g.human_b_invalid_dropped.mean(),
                   panel_b_acc_invalid_unknown=100 * g.human_b.mean(),
                   llm_panel_a=100 * g.llm_a.mean(), llm_panel_b=100 * g.llm_b.mean()))
hv = pd.DataFrame(hv)
hv["gap_a_published_style"] = hv.published_style_panel_a_acc_dropped - hv.llm_panel_a
hv["gap_a_corrected"] = hv.corrected_panel_a_ba_invalid_unknown - hv.llm_panel_a
hv["gap_b_corrected"] = hv.panel_b_acc_invalid_unknown - hv.llm_panel_b
rc.save_table(hv, OUT / "e8b_human_scores_corrected.csv", man, index=False)
display(hv.round(1))
t4x.round(1)

# %% [markdown]
# ## Why human BA is lower than human accuracy in panel (a): per-class recall (LODO mapping)

# %%
pc_rows = []
for m in rc.MODELS:
    tab = tabs_keep[("matched", m)]["lodo"]
    a1, a2, g = rt.human_labels_for_mapping(df, tab["doc"], invalid="unknown")
    gl, pl = tab["gt"].to_numpy()[AV], tab["pred"].to_numpy()[AV]
    for lab in [rc.YES, rc.NO, rc.UNK]:
        k = g[AV] == lab
        pc_rows.append(dict(model=m, gt_label=rc.LABEL_NAME[lab], n=int(k.sum()),
                            human_recall=(np.mean(a1[AV][k] == lab) + np.mean(a2[AV][k] == lab)) / 2,
                            llm_recall=float(np.mean(pl[gl == lab] == lab))))
pcr = pd.DataFrame(pc_rows).groupby("gt_label")[["n", "human_recall", "llm_recall"]].mean()
rc.save_table(pcr.round(4), OUT / "e8b_per_class_recall_panel_a_lodo.csv", man)
pcr.round(3)

# %% [markdown]
# ## Common reference (secondary)

# %%
ct = res[res.reference == "common"].pivot(index="model", columns="method", values=["llm_a", "llm_b", "human_a", "human_b"]) * 100
ct.loc["Mean"] = ct.mean()
rc.save_table(ct.round(1), OUT / "e7_table4_extended_common.csv", man)
ct.round(1)

# %% [markdown]
# ## Summary for the report

# %%
s = {"gains": summ.round(4).to_dict(orient="records"), "human_corrected": hv.round(2).to_dict(orient="records"),
     "table4_mean_matched": t4x.loc["Mean"].round(2).to_dict(), "singletons": singletons}
s["table4_mean_matched"] = {f"{a}|{b}": v for (a, b), v in s["table4_mean_matched"].items()}
(OUT / "e7_summary.json").write_text(json.dumps(s, indent=1, default=float))
man.add_output(OUT / "e7_summary.json")
man.write()
summ[summ.reference == "matched"].round(2)
