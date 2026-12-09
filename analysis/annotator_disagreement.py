# %% [markdown]
# # E5. Annotator disagreement versus model error, all 10 LLMs (D2-a, E4-b; editors' item 6)
#
# Agreement status (primary): the two annotators' three-way labels are equal. For Combined and No
# Context a case is "agreed" only if both the Manual pair and the Policy pair agreed. Continuity
# check: F1 agreement as in the current Section 7.6.2.
# - E5-a: BA on agreed and on disagreed cases per LLM and condition; Wilcoxon over 10 LLMs per
#   condition, Holm over the 4 conditions.
# - E5-b: logistic GEE per condition, error ~ disagreed + GT label + LLM, devices as clusters;
#   odds ratio for "disagreed" with a device-bootstrap interval.
# - E5-c: concentration of errors on disagreed cases.
# - E5-d: error-type composition on agreed versus disagreed cases.
# E5-e needs the expert labels (E3) and is not run.
#
# Wording rule for the paper: these are associations ("LLM errors were more frequent on cases where
# annotators disagreed"), not causes.

# %%
import sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from iotqa import common as rc

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = rc.out_dir("annotator_disagreement")
man = rc.Manifest("analysis/annotator_disagreement.py", OUT,
                  seeds={"device_bootstrap": rc.BOOT_SEED, "n_boot": rc.N_BOOT})
man.add_input(rc.MAIN_CSV)
df = rc.load_cases()
ORDER = rc.MODELS_BY_BRAND
AG = {c: rc.agreement_mask(df, c, "3way").to_numpy() for c in rc.CONDITIONS}
AG_F1 = {c: rc.agreement_mask(df, c, "f1").to_numpy() for c in rc.CONDITIONS}
print({c: (int(v.sum()), int((~v).sum())) for c, v in AG.items()})

# %% [markdown]
# ## E5-a. BA on agreed versus disagreed cases

# %%
def ba_split(agmask: dict, label: str) -> pd.DataFrame:
    rows = []
    for c in rc.CONDITIONS:
        g = df[rc.gt_col(rc.matched_ref(c))].to_numpy()
        for m in ORDER:
            p = df[rc.pred_col(c, m)].to_numpy()
            a = agmask[c]
            rows.append(dict(agreement=label, condition=c, model=m, n_agreed=int(a.sum()), n_disagreed=int((~a).sum()),
                             ba_agreed=rc.balanced_accuracy(g[a], p[a]), ba_disagreed=rc.balanced_accuracy(g[~a], p[~a]),
                             acc_agreed=rc.accuracy(g[a], p[a]), acc_disagreed=rc.accuracy(g[~a], p[~a])))
    t = pd.DataFrame(rows)
    t["diff_ba"] = t.ba_agreed - t.ba_disagreed
    return t

e5a = pd.concat([ba_split(AG, "three-way"), ba_split(AG_F1, "F1")], ignore_index=True)
rc.save_table(e5a, OUT / "e5a_ba_agreed_vs_disagreed_per_llm.csv", man, index=False)
boot = rc.device_bootstrap_indices(df)
fam = []
for lab in ["three-way", "F1"]:
    for c in rc.CONDITIONS:
        t = e5a[(e5a.agreement == lab) & (e5a.condition == c)]
        a = (AG if lab == "three-way" else AG_F1)[c]
        g = df[rc.gt_col(rc.matched_ref(c))].to_numpy()
        P = [df[rc.pred_col(c, m)].to_numpy() for m in ORDER]
        bmed = []
        for ix in boot:
            ai = a[ix]
            bmed.append(np.median([rc.balanced_accuracy(g[ix][ai], p[ix][ai]) - rc.balanced_accuracy(g[ix][~ai], p[ix][~ai]) for p in P]))
        lo, hi = np.nanpercentile(bmed, [2.5, 97.5])
        fam.append(dict(agreement=lab, condition=c, median_ba_agreed=t.ba_agreed.median(), median_ba_disagreed=t.ba_disagreed.median(),
                        median_diff=t.diff_ba.median(), ci_lo=lo, ci_hi=hi, n_llms_lower_on_disagreed=int((t.diff_ba > 0).sum()),
                        n_ge_3pp=int((t.diff_ba >= 0.03).sum()), wilcoxon_p=rc.wilcoxon_p(t.ba_agreed, t.ba_disagreed)))
fam = pd.DataFrame(fam)
fam["holm_p"] = np.nan
for lab in ["three-way", "F1"]:
    ix = fam.agreement == lab
    fam.loc[ix, "holm_p"] = rc.holm(fam.loc[ix, "wilcoxon_p"])
rc.save_table(fam, OUT / "e5a_family_tests.csv", man, index=False)
fam.round(3)

# %% [markdown]
# ## E5-b. Logistic GEE: error ~ disagreed + GT label + LLM (devices as clusters)
#
# Point estimate and robust (sandwich) interval: GEE with an independence working correlation. Its
# point estimates equal a logistic GLM, which is refitted on 2,000 device-bootstrap samples for the
# percentile interval. Sensitivity: exchangeable working correlation. With 14 clusters the robust
# interval is approximate.

# %%
def long_for(c):
    g = df[rc.gt_col(rc.matched_ref(c))]
    parts = [pd.DataFrame({"device": df.device, "gt": g.map(rc.LABEL_NAME), "model": m,
                           "disagreed": (~AG[c]).astype(int),
                           "error": (df[rc.pred_col(c, m)] != g).astype(int)}) for m in ORDER]
    return pd.concat(parts, ignore_index=True)

gee_rows = []
for c in rc.CONDITIONS:
    d = long_for(c)
    f = "error ~ disagreed + C(gt) + C(model)"
    r_ind = smf.gee(f, groups="device", data=d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence()).fit()
    r_exc = smf.gee(f, groups="device", data=d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    X = sm.add_constant(pd.get_dummies(d[["disagreed", "gt", "model"]], columns=["gt", "model"], drop_first=True).astype(float))
    y = d.error.to_numpy()
    codes, uniq = pd.factorize(d.device, sort=True)
    rows_by = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    rng = np.random.default_rng(rc.BOOT_SEED)
    bs = []
    for _ in range(rc.N_BOOT):
        ix = np.concatenate([rows_by[i] for i in rng.integers(0, len(uniq), len(uniq))])
        try:
            bs.append(sm.GLM(y[ix], X.iloc[ix], family=sm.families.Binomial()).fit().params["disagreed"])
        except Exception:
            bs.append(np.nan)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    ci = r_ind.conf_int().loc["disagreed"]
    gee_rows.append(dict(condition=c, n_rows=len(d), odds_ratio=float(np.exp(r_ind.params["disagreed"])),
                         robust_ci_lo=float(np.exp(ci[0])), robust_ci_hi=float(np.exp(ci[1])), robust_p=float(r_ind.pvalues["disagreed"]),
                         boot_ci_lo=float(np.exp(lo)), boot_ci_hi=float(np.exp(hi)),
                         odds_ratio_exchangeable=float(np.exp(r_exc.params["disagreed"]))))
gee = pd.DataFrame(gee_rows)
rc.save_table(gee, OUT / "e5b_gee_odds_ratios.csv", man, index=False)
gee.round(3)

# %% [markdown]
# ## E5-c. Concentration of errors on disagreed cases

# %%
cc = []
for c in rc.CONDITIONS:
    g = df[rc.gt_col(rc.matched_ref(c))].to_numpy()
    dis = ~AG[c]
    for m in ORDER:
        err = df[rc.pred_col(c, m)].to_numpy() != g
        share_err = err[dis].sum() / err.sum()
        cc.append(dict(condition=c, model=m, n_errors=int(err.sum()), n_errors_on_disagreed=int(err[dis].sum()),
                       share_errors_on_disagreed=share_err, share_cases_disagreed=dis.mean(),
                       concentration_ratio=share_err / dis.mean(),
                       error_rate_agreed=err[~dis].mean(), error_rate_disagreed=err[dis].mean()))
cc = pd.DataFrame(cc)
rc.save_table(cc, OUT / "e5c_error_concentration_per_llm.csv", man, index=False)
ccs = cc.groupby("condition").agg(share_cases_disagreed=("share_cases_disagreed", "first"),
                                  median_share_errors_on_disagreed=("share_errors_on_disagreed", "median"),
                                  min_share=("share_errors_on_disagreed", "min"), max_share=("share_errors_on_disagreed", "max"),
                                  median_ratio=("concentration_ratio", "median"), min_ratio=("concentration_ratio", "min"),
                                  max_ratio=("concentration_ratio", "max"),
                                  total_errors=("n_errors", "sum"), total_on_disagreed=("n_errors_on_disagreed", "sum")).reindex(rc.CONDITIONS)
ccs["pooled_share_errors_on_disagreed"] = ccs.total_on_disagreed / ccs.total_errors
rc.save_table(ccs, OUT / "e5c_error_concentration_summary.csv", man)
ccs.round(3)

# %% [markdown]
# ## E5-d. Error-type composition on agreed versus disagreed cases (pooled over 10 LLMs)

# %%
dd = []
for c in rc.CONDITIONS:
    g = df[rc.gt_col(rc.matched_ref(c))].to_numpy()
    for status, mk in [("agreed", AG[c]), ("disagreed", ~AG[c])]:
        gg = np.concatenate([g[mk]] * len(ORDER))
        pp = np.concatenate([df[rc.pred_col(c, m)].to_numpy()[mk] for m in ORDER])
        r = rc.error_rates(gg, pp)
        et = rc.error_type(gg, pp)
        nerr = max((et != "correct").sum(), 1)
        dd.append(dict(condition=c, status=status, n_cases=int(mk.sum()),
                       gt_share_unknown=float(np.mean(g[mk] == 2)), gt_share_no=float(np.mean(g[mk] == 0)),
                       error_rate=r["error_rate"], rate_unsupported=r["rate_unsupported"],
                       rate_unsupported_yes=r["rate_unsupported_yes"], rate_unsupported_no=r["rate_unsupported_no"],
                       rate_opposite=r["rate_opposite"], rate_missed=r["rate_missed"],
                       **{f"share_errors_{k}": float(np.sum(et == k) / nerr) for k in ["unsupported_yes", "unsupported_no", "opposite", "missed"]}))
dd = pd.DataFrame(dd)
rc.save_table(dd, OUT / "e5d_error_types_agreed_vs_disagreed.csv", man, index=False)
dd.round(3)

# %%
summary = {"family_tests": fam.round(4).to_dict(orient="records"), "gee": gee.round(4).to_dict(orient="records"),
           "concentration": ccs.round(4).reset_index().to_dict(orient="records"),
           "error_types": dd.round(4).to_dict(orient="records")}
(OUT / "e5_summary.json").write_text(json.dumps(summary, indent=1, default=float))
man.add_output(OUT / "e5_summary.json")
man.write();
