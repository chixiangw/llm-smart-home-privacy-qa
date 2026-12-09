"""Reusable analysis blocks shared by E2, E6, and E8 (Table 2 tests, category tests)."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from . import common as rc


def per_llm_summary(df: pd.DataFrame, cond: str, models=rc.MODELS_BY_BRAND, reference="matched",
                    mask=None, per_llm="median", metric="ba") -> np.ndarray:
    """One score per LLM: median (or mean) over devices of the per-device score."""
    vals = []
    for m in models:
        s = rc.per_device_scores(df, cond, m, reference, metric, mask)
        vals.append(float(s.median() if per_llm == "median" else s.mean()))
    return np.array(vals)


def table2_tests(df: pd.DataFrame, conds=rc.CONDITIONS, reference="matched", mask=None,
                 per_llm="median", masks_by_cond: dict | None = None,
                 models=rc.MODELS_BY_BRAND) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Friedman over conditions and pairwise Wilcoxon (Holm over all pairs), unit = LLM.

    ``masks_by_cond`` lets each condition use its own case set (secondary analyses).
    Returns (per-LLM scores, pairwise table, Friedman result).
    """
    scores = {}
    for c in conds:
        mk = masks_by_cond[c] if masks_by_cond is not None else mask
        scores[c] = per_llm_summary(df, c, models, reference, mk, per_llm)
    sc = pd.DataFrame(scores, index=models)
    fr = stats.friedmanchisquare(*[sc[c] for c in conds]) if len(conds) > 2 else None
    rows = []
    for a, b in itertools.combinations(conds, 2):
        d = sc[a] - sc[b]
        rows.append(dict(group1=a, group2=b, median_group1=float(sc[a].median()), median_group2=float(sc[b].median()),
                         delta_median=float(sc[a].median() - sc[b].median()), median_paired_diff=float(d.median()),
                         n_llms_group1_better=int((d > 0).sum()), n_llms_group2_better=int((d < 0).sum()),
                         raw_p=rc.wilcoxon_p(sc[a], sc[b])))
    pw = pd.DataFrame(rows)
    pw["holm_p"] = rc.holm(pw["raw_p"])
    pw["significant"] = pw["holm_p"] < 0.05
    pw["practical"] = pw["median_paired_diff"].abs() >= rc.PRACTICAL_THRESHOLD
    friedman = {"chi2": float(fr.statistic), "p": float(fr.pvalue)} if fr is not None else {}
    return sc, pw, friedman


def category_scores(df: pd.DataFrame, cond: str, reference="matched", mask=None,
                    legacy_round=True, models=rc.MODELS_BY_BRAND) -> pd.DataFrame:
    """Category-level BA (pooled over devices) per LLM; rows = categories (dataset order)."""
    d = df if mask is None else df[np.asarray(mask, dtype=bool)]
    ref = rc.gt_col(rc.ref_for(cond, reference))
    cats = df["category"].drop_duplicates().tolist()
    out = {}
    for m in models:
        pc = rc.pred_col(cond, m)
        col = {}
        for cat in cats:
            g = d[d["category"] == cat]
            v = rc.balanced_accuracy(g[ref], g[pc]) if len(g) else np.nan
            col[cat] = round(v, 3) if (legacy_round and not np.isnan(v)) else v
        out[m] = col
    return pd.DataFrame(out).reindex(cats)


def category_manual_vs_policy(df: pd.DataFrame, reference="matched", mask=None, legacy_round=True,
                              models=rc.MODELS_BY_BRAND) -> pd.DataFrame:
    """Manual versus Policy per category, Wilcoxon over the 10 LLMs (as Table 11).

    Reports the one-sided p-values used in the paper, the two-sided p-value, Holm over the 21
    categories (two-sided), and the median of the paired differences (Manual - Policy).
    """
    d = df if mask is None else df[np.asarray(mask, dtype=bool)]
    man = category_scores(df, "manual", reference, mask, legacy_round, models)
    pol = category_scores(df, "policy", reference, mask, legacy_round, models)
    rows = []
    for cat in man.index:
        mv, pv = man.loc[cat].to_numpy(float), pol.loc[cat].to_numpy(float)
        ok = ~(np.isnan(mv) | np.isnan(pv))
        mv, pv = mv[ok], pv[ok]
        diff = mv - pv
        n_cases = int((d["category"] == cat).sum())
        if diff.size == 0 or np.allclose(diff, 0):
            pg = pl = p2 = 1.0
        else:
            pg = float(stats.wilcoxon(mv, pv, alternative="greater").pvalue)
            pl = float(stats.wilcoxon(mv, pv, alternative="less").pvalue)
            p2 = float(stats.wilcoxon(mv, pv).pvalue)
        rows.append(dict(category=cat, n_cases=n_cases, n_llms=int(diff.size),
                         median_diff_manual_minus_policy=float(np.median(diff)) if diff.size else np.nan,
                         n_llms_manual_better=int((diff > 0).sum()), n_llms_policy_better=int((diff < 0).sum()),
                         p_manual_greater=pg, p_policy_greater=pl, p_two_sided=p2))
    t = pd.DataFrame(rows)
    t["holm_p_two_sided"] = rc.holm(t["p_two_sided"])
    t["sig_one_sided_uncorrected"] = (t["p_manual_greater"] < 0.05) | (t["p_policy_greater"] < 0.05)
    t["direction"] = np.where(t["median_diff_manual_minus_policy"] > 0, "Manual",
                              np.where(t["median_diff_manual_minus_policy"] < 0, "Policy", "tie"))
    return t
