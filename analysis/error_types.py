# %% [markdown]
# # E4. Error analysis across all 10 LLMs (B-2, D1-b; editors' item 4)
#
# - E4-a: error composition per LLM and condition (correct, unsupported Yes, unsupported No,
#   opposite, missed); figure (stacked bars) and full table.
# - E4-b: per-EQ error ranking (error rate pooled over 10 LLMs x 14 devices = 140 answers per EQ
#   and condition, device-bootstrap interval, composition) and a category summary.
# - E4-c: consistency across LLMs (Spearman per LLM pair, Kendall's W) per condition.
#   and under Manual (examples only, not evidence for all models).
# E4-d (question tags, H4a to H4c) needs tags from two authors and is not run.
#
# Matched reference for Policy, Manual, Combined; No Context (Combined GT) is reported separately.
# Rates use opportunities as denominators: unsupported over GT-Unknown cases; opposite and missed
# over GT-definitive cases.

# %%
import sys, json, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from iotqa import common as rc
from iotqa.common import display

OUT = rc.out_dir("error_types")
man = rc.Manifest("analysis/error_types.py", OUT,
                  seeds={"device_bootstrap": rc.BOOT_SEED, "n_boot": rc.N_BOOT})
man.add_input(rc.MAIN_CSV)
df = rc.load_cases()
ORDER = rc.MODELS_BY_BRAND
ERR = ["unsupported_yes", "unsupported_no", "opposite", "missed"]

# long table: one row per (case, condition, LLM)
parts = []
for c in rc.CONDITIONS:
    g = df[rc.gt_col(rc.matched_ref(c))].to_numpy()
    for m in ORDER:
        p = df[rc.pred_col(c, m)].to_numpy()
        parts.append(pd.DataFrame({"case_id": df.case_id, "device": df.device, "q_idx": df.q_idx, "eq": df["eq"],
                                   "category": df.category, "condition": c, "model": m, "y": g, "yhat": p,
                                   "etype": rc.error_type(g, p)}))
L = pd.concat(parts, ignore_index=True)
assert (L.etype != "missing").all()
L.groupby("condition").etype.value_counts().unstack()

# %% [markdown]
# ## E4-a. Error composition per LLM and condition

# %%
rows = []
for (c, m), g in L.groupby(["condition", "model"], sort=False):
    rows.append({"condition": c, "model": m, **rc.error_rates(g["y"], g["yhat"])})
comp = pd.DataFrame(rows)
for k in rc.ERROR_TYPES:
    comp[f"share_{k}"] = comp[f"n_{k}"] / comp["n"]
rc.save_table(comp, OUT / "e4a_error_composition_per_llm.csv", man, index=False)
# pooled over LLMs: share of errors by type
pool = L[L.etype != "correct"].groupby("condition").etype.value_counts(normalize=True).unstack()[ERR]
pool["error_rate"] = L.groupby("condition").apply(lambda g: (g.etype != "correct").mean(), include_groups=False)
rates_pooled = pd.DataFrame([{"condition": c, **rc.error_rates(g["y"], g["yhat"])} for c, g in L.groupby("condition", sort=False)])
rc.save_table(pool, OUT / "e4a_error_type_shares_pooled.csv", man)
rc.save_table(rates_pooled, OUT / "e4a_error_rates_pooled.csv", man, index=False)
med_rates = comp.groupby("condition")[["rate_unsupported", "rate_unsupported_yes", "rate_unsupported_no",
                                       "rate_opposite", "rate_missed", "error_rate"]].agg(["median", "min", "max"])
rc.save_table(med_rates, OUT / "e4a_error_rates_median_range.csv", man)
display(pool.round(3))
med_rates.round(3)

# %%
def stacked(conds, path, title, width):
    fig = make_subplots(rows=1, cols=len(conds), shared_yaxes=True, horizontal_spacing=0.02,
                        subplot_titles=[f"{rc.COND_DISPLAY[c]}" + (" (Combined GT)" if c == "nocontext" else "") for c in conds])
    for j, c in enumerate(conds, start=1):
        sub = comp[comp.condition == c].set_index("model").reindex(ORDER)
        for k in ERR:
            fig.add_trace(go.Bar(x=[rc.MODEL_DISPLAY[m] for m in ORDER], y=100 * sub[f"share_{k}"],
                                 name=rc.ERROR_DISPLAY[k], marker_color=rc.ERROR_COLORS[k], legendgroup=k,
                                 showlegend=(j == 1)), row=1, col=j)
    ymax = 100 * comp[comp.condition.isin(conds)]["error_rate"].max()
    fig.update_layout(barmode="stack", template=rc.PLOT_TEMPLATE, width=width, height=470,
                      title=dict(text=title, y=0.98), legend=dict(orientation="h", y=1.2, x=0.5, xanchor="center", yanchor="bottom"),
                      margin=dict(l=60, r=10, t=120, b=10), font=dict(size=13))
    fig.update_xaxes(tickangle=-60)
    fig.update_yaxes(range=[0, 5 * np.ceil(ymax / 5) + 2])
    fig.update_yaxes(title_text="Share of all 1,610 answers (%)", row=1, col=1)
    rc.save_fig(fig, path, man)
    return fig

stacked(rc.WITH_CONTEXT, OUT / "e4a_error_composition.pdf",
        "Error composition per LLM (bar height = error rate; matched reference)", 1300).show()
stacked(["nocontext"], OUT / "e4a_error_composition_nocontext.pdf", "No Context (scored against Combined GT)", 520).show()

# %% [markdown]
# ## E4-b. Per-EQ error ranking (140 answers per EQ and condition)

# %%
boot = rc.device_bootstrap_indices(df)          # row indices into df (cases)
dev_codes, dev_names = pd.factorize(df.device, sort=True)
eq_rows = []
for c in rc.CONDITIONS:
    Lc = L[L.condition == c]
    wrong = (Lc.etype != "correct").to_numpy().reshape(len(ORDER), len(df)).sum(axis=0)  # errors per case (0..10)
    # errors per (q_idx, device): cases are unique per (q, device)
    E = pd.DataFrame({"q": df.q_idx, "dev": dev_codes, "w": wrong}).pivot(index="q", columns="dev", values="w").to_numpy()
    rate = E.sum(axis=1) / (10 * E.shape[1])
    # bootstrap over devices
    rng = np.random.default_rng(rc.BOOT_SEED)
    bs = np.array([E[:, rng.integers(0, E.shape[1], E.shape[1])].sum(axis=1) / (10 * E.shape[1]) for _ in range(rc.N_BOOT)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    comp_q = Lc.groupby("q_idx").etype.value_counts().unstack(fill_value=0).reindex(columns=rc.ERROR_TYPES, fill_value=0)
    gtq = Lc[Lc.model == ORDER[0]].groupby("q_idx")["y"].value_counts().unstack(fill_value=0).reindex(columns=[1, 0, 2], fill_value=0)
    for i, q in enumerate(sorted(df.q_idx.unique())):
        eq_rows.append(dict(condition=c, q_idx=q, eq=df.loc[df.q_idx == q, "eq"].iloc[0],
                            category=df.loc[df.q_idx == q, "category"].iloc[0], error_rate=rate[i], ci_lo=lo[i], ci_hi=hi[i],
                            n_gt_yes=int(gtq.loc[q, 1]), n_gt_no=int(gtq.loc[q, 0]), n_gt_unknown=int(gtq.loc[q, 2]),
                            **{f"n_{k}": int(comp_q.loc[q, k]) for k in rc.ERROR_TYPES}))
eqr = pd.DataFrame(eq_rows)
eqr["rank"] = eqr.groupby("condition").error_rate.rank(ascending=False, method="min").astype(int)
eqr["dominant_error"] = eqr[[f"n_{k}" for k in ERR]].idxmax(axis=1).str.replace("n_", "")
eqr = eqr.sort_values(["condition", "rank"])
rc.save_table(eqr, OUT / "e4b_eq_error_ranking.csv", man, index=False)
wide = eqr.pivot(index="q_idx", columns="condition", values="error_rate")[rc.CONDITIONS]
wide["mean_with_context"] = wide[rc.WITH_CONTEXT].mean(axis=1)
wide = wide.join(df.groupby("q_idx")[["eq", "category"]].first()).sort_values("mean_with_context", ascending=False)
wide["rank_with_context"] = np.arange(1, len(wide) + 1)
rc.save_table(wide, OUT / "e4b_eq_error_ranking_wide.csv", man)
for c in rc.WITH_CONTEXT:
    print(f"\n{c}: top 10")
    display(eqr[eqr.condition == c].head(10)[["rank", "q_idx", "category", "eq", "error_rate", "ci_lo", "ci_hi", "dominant_error",
                                              "n_gt_yes", "n_gt_no", "n_gt_unknown"]].round(3))

# %%
cat_rows = []
for (c, cat), g in L.groupby(["condition", "category"], sort=False):
    r = rc.error_rates(g["y"], g["yhat"])
    cat_rows.append({"condition": c, "category": cat, "n_eqs": g.q_idx.nunique(), "n_answers": len(g),
                     "error_rate": r["error_rate"], "rate_unsupported": r["rate_unsupported"],
                     "rate_unsupported_yes": r["rate_unsupported_yes"], "rate_unsupported_no": r["rate_unsupported_no"],
                     "rate_opposite": r["rate_opposite"], "rate_missed": r["rate_missed"],
                     **{f"share_errors_{k}": (g.etype == k).sum() / max((g.etype != "correct").sum(), 1) for k in ERR}})
cats = pd.DataFrame(cat_rows)
rc.save_table(cats, OUT / "e4b_category_error_summary.csv", man, index=False)
cats.pivot(index="category", columns="condition", values="error_rate")[rc.CONDITIONS].sort_values("policy", ascending=False).round(3)

# %% [markdown]
# ## E4-c. Consistency across LLMs

# %%
def kendall_w(R: np.ndarray) -> tuple[float, float]:
    """Kendall's W with tie correction. R: raters x items matrix of scores (higher = harder)."""
    m, n = R.shape
    ranks = np.vstack([stats.rankdata(r) for r in R])
    Rs = ranks.sum(axis=0)
    S = np.sum((Rs - Rs.mean()) ** 2)
    T = sum(np.sum(cnt ** 3 - cnt) for cnt in (np.unique(r, return_counts=True)[1] for r in R))
    W = 12 * S / (m ** 2 * (n ** 3 - n) - m * T)
    chi2 = m * (n - 1) * W
    return float(W), float(stats.chi2.sf(chi2, n - 1))

cons = []
pair_rows = []
for c in rc.CONDITIONS:
    Lc = L[L.condition == c]
    R = Lc.assign(w=Lc.etype != "correct").groupby(["model", "q_idx"]).w.mean().unstack().reindex(ORDER).to_numpy()
    rhos = []
    for i, j in itertools.combinations(range(len(ORDER)), 2):
        rho = stats.spearmanr(R[i], R[j]).statistic
        rhos.append(rho)
        pair_rows.append(dict(condition=c, model_a=ORDER[i], model_b=ORDER[j], spearman=rho))
    W, pW = kendall_w(R)
    cons.append(dict(condition=c, spearman_median=np.median(rhos), spearman_min=np.min(rhos), spearman_max=np.max(rhos),
                     kendall_w=W, kendall_w_p=pW))
cons = pd.DataFrame(cons)
rc.save_table(cons, OUT / "e4c_consistency.csv", man, index=False)
rc.save_table(pd.DataFrame(pair_rows), OUT / "e4c_spearman_pairs.csv", man, index=False)
cons.round(3)

# %%
summary = {"pooled_shares": pool.round(4).to_dict(), "rates_pooled": rates_pooled.round(4).to_dict(orient="records"),
           "median_rates": {c: comp[comp.condition == c][["rate_unsupported", "rate_unsupported_yes", "rate_unsupported_no",
                                                         "rate_opposite", "rate_missed", "error_rate"]].median().round(4).to_dict()
                            for c in rc.CONDITIONS},
           "top10": {c: eqr[eqr.condition == c].head(10)[["q_idx", "category", "eq", "error_rate", "ci_lo", "ci_hi",
                                                          "dominant_error"]].round(3).to_dict(orient="records") for c in rc.CONDITIONS},
           "top_categories": {c: cats[cats.condition == c].sort_values("error_rate", ascending=False).head(5)[
               ["category", "error_rate"]].round(3).to_dict(orient="records") for c in rc.CONDITIONS},
           "consistency": cons.round(4).to_dict(orient="records")}
(OUT / "e4_summary.json").write_text(json.dumps(summary, indent=1, default=float))
man.add_output(OUT / "e4_summary.json")
man.write();
