"""Per-EQ document selection (Section 7.5, Table 4), re-implemented from
code_new/optimized_routing/per_eq_routing_analysis.ipynb and extended for E7.

Selection rule (unchanged): for each EQ, choose the document (Policy, Manual, Combined) with the
highest standard accuracy on the training cases; ties go to Policy (Policy is tried first and is
replaced only by a strictly better document; Manual is tried before Combined).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as rc

DOC_CHOICES = ["policy", "manual", "combined"]


def _acc_by_eq(train: pd.DataFrame, model: str, reference: str = "matched") -> pd.DataFrame:
    """Standard accuracy per (EQ index, document) on the training rows."""
    out = {}
    for d in DOC_CHOICES:
        g = train[rc.gt_col(rc.ref_for(d, reference))].to_numpy(float)
        p = train[rc.pred_col(d, model)].to_numpy(float)
        ok = ~(np.isnan(g) | np.isnan(p))
        corr = pd.Series(np.where(ok, (g == p).astype(float), np.nan), index=train.index)
        out[d] = corr.groupby(train["q_idx"]).mean()
    return pd.DataFrame(out)


def choose(acc: pd.DataFrame) -> pd.Series:
    """Policy first; replace only if strictly better (Manual, then Combined)."""
    best = pd.Series("policy", index=acc.index)
    best_score = acc["policy"].fillna(-1)
    for d in ["manual", "combined"]:
        s = acc[d]
        better = s.notna() & (s > best_score)
        best[better] = d
        best_score = best_score.where(~better, s)
    return best


def _complete(mapping: pd.Series, q_all) -> pd.Series:
    """EQs without training cases get the Policy baseline."""
    return mapping.reindex(sorted(set(q_all))).fillna("policy")


def mapping_all_device(df: pd.DataFrame, model: str, reference: str = "matched") -> pd.Series:
    """In-sample mapping (q_idx -> document) learned on all 14 devices."""
    return _complete(choose(_acc_by_eq(df, model, reference)), df["q_idx"])


def mapping_lodo(df: pd.DataFrame, model: str, reference: str = "matched") -> dict:
    """Leave-one-device-out mappings: device -> Series(q_idx -> document)."""
    return {dev: _complete(choose(_acc_by_eq(df[df["device"] != dev], model, reference)), df["q_idx"])
            for dev in sorted(df["device"].unique())}


def mapping_loqo_cat(df: pd.DataFrame, model: str, reference: str = "matched",
                     exclude_device: str | None = None) -> pd.Series:
    """Leave-one-question-out within category: EQ q uses the other EQs of its category.

    The training accuracy of a document is pooled over all training cases of the other EQs in the
    category (on all devices, or all devices except ``exclude_device``). Singleton categories use
    the Policy baseline (pre-registered).
    """
    train = df if exclude_device is None else df[df["device"] != exclude_device]
    cat_of = df.groupby("q_idx")["category"].first()
    out = {}
    for q, cat in cat_of.items():
        others = cat_of[(cat_of == cat) & (cat_of.index != q)].index
        if len(others) == 0:
            out[q] = "policy"
            continue
        t = train[train["q_idx"].isin(others)]
        acc = {}
        for d in DOC_CHOICES:
            g = t[rc.gt_col(rc.ref_for(d, reference))].to_numpy(float)
            p = t[rc.pred_col(d, model)].to_numpy(float)
            ok = ~(np.isnan(g) | np.isnan(p))
            acc[d] = float(np.mean(g[ok] == p[ok])) if ok.any() else np.nan
        out[q] = choose(pd.DataFrame([acc]))[0]
    return pd.Series(out)


def apply_mapping(df: pd.DataFrame, model: str, mapping, reference: str = "matched",
                  per_device: bool = False) -> pd.DataFrame:
    """Rows: cases. Columns: doc (selected), gt (GT of the selected document under ``reference``),
    pred (LLM answer under the selected document), gt_combined, device, q_idx."""
    if per_device:
        doc = pd.Series([mapping[dv][q] for dv, q in zip(df["device"], df["q_idx"])], index=df.index)
    else:
        doc = df["q_idx"].map(mapping)
    gt = np.full(len(df), np.nan)
    pred = np.full(len(df), np.nan)
    for d in DOC_CHOICES:
        m = (doc == d).to_numpy()
        gt[m] = df.loc[m, rc.gt_col(rc.ref_for(d, reference))].to_numpy(float)
        pred[m] = df.loc[m, rc.pred_col(d, model)].to_numpy(float)
    return pd.DataFrame({"device": df["device"].to_numpy(), "q_idx": df["q_idx"].to_numpy(),
                         "doc": doc.to_numpy(), "gt": gt, "pred": pred,
                         "gt_combined": df["gt_combined"].to_numpy(float)}, index=df.index)


def human_labels_for_mapping(df: pd.DataFrame, docs: pd.Series, invalid: str = "nan") -> tuple:
    """Annotator labels (a1, a2) and the GT that they are scored against, for selected documents.

    Policy or Manual: the pair that read that document, scored against that document's GT.
    Combined: the pair whose single-document GT equals the Combined GT (Manual pair first, as in
    the original notebook; if neither equals it, the Manual pair), scored against Combined GT.
    ``invalid``: 'nan' reproduces the original notebook (invalid responses dropped);
    'unknown' applies the plan rule (invalid -> Unknown).
    """
    lab = {}
    for doc in rc.DOCS:
        for a in ("a1", "a2"):
            lab[(a, doc)] = rc.three_way_label(df[f"f1_{a}_{doc}"], df[f"f2_{a}_{doc}"], invalid=invalid).to_numpy()
    n = len(df)
    a1 = np.full(n, np.nan)
    a2 = np.full(n, np.nan)
    gt = np.full(n, np.nan)
    docs = np.asarray(docs)
    gm, gp, gc = (df[c].to_numpy(float) for c in ["gt_manual", "gt_policy", "gt_combined"])
    for i in range(n):
        d = docs[i]
        if d in ("manual", "policy"):
            src = d
            gt[i] = gm[i] if d == "manual" else gp[i]
        else:
            gt[i] = gc[i]
            src = "manual" if gm[i] == gc[i] else ("policy" if gp[i] == gc[i] else "manual")
        a1[i] = lab[("a1", src)][i]
        a2[i] = lab[("a2", src)][i]
    return a1, a2, gt


def human_score(gt, a1, a2, metric: str = "acc", drop_pair_if_any_nan: bool = True) -> float:
    """Mean of the two annotators' scores. With ``drop_pair_if_any_nan`` (original notebook), a case
    is dropped for both annotators if either label is missing."""
    gt = np.asarray(gt, float)
    a1 = np.asarray(a1, float)
    a2 = np.asarray(a2, float)
    f = rc.balanced_accuracy if metric == "ba" else rc.accuracy
    if drop_pair_if_any_nan:
        ok = ~(np.isnan(gt) | np.isnan(a1) | np.isnan(a2))
        return (f(gt[ok], a1[ok]) + f(gt[ok], a2[ok])) / 2
    return (f(gt, a1) + f(gt, a2)) / 2


def _correct_matrix(df: pd.DataFrame, model: str, reference: str = "matched") -> dict:
    """doc -> DataFrame (rows: device, columns: q_idx) of 0/1 correctness (NaN if missing)."""
    out = {}
    for d in DOC_CHOICES:
        g = df[rc.gt_col(rc.ref_for(d, reference))].to_numpy(float)
        p = df[rc.pred_col(d, model)].to_numpy(float)
        c = np.where(np.isnan(g) | np.isnan(p), np.nan, (g == p).astype(float))
        out[d] = pd.DataFrame({"device": df["device"].to_numpy(), "q_idx": df["q_idx"].to_numpy(), "c": c}).pivot(
            index="device", columns="q_idx", values="c")
    return out


def loqo_cat_mappings(df: pd.DataFrame, model: str, reference: str = "matched") -> tuple[pd.Series, dict]:
    """Unseen-question document selection (E7).

    Returns (mapping_loqo, mappings_loqo_lodo):
      mapping_loqo: q_idx -> document chosen from the other EQs of the same category, all devices;
      mappings_loqo_lodo: test device -> (q_idx -> document) chosen from the other EQs of the same
      category on the other 13 devices.
    Training accuracy of a document = pooled standard accuracy over the training cases. Ties go
    to Policy (then Manual before Combined). Singleton categories use Policy.
    """
    C = _correct_matrix(df, model, reference)
    cat_of = df.groupby("q_idx")["category"].first()
    qs = list(cat_of.index)
    devices = list(C["policy"].index)
    others = {q: [x for x in qs if cat_of[x] == cat_of[q] and x != q] for q in qs}

    def pick(acc: dict) -> str:
        best, best_s = "policy", (acc["policy"] if not np.isnan(acc["policy"]) else -1)
        for d in ["manual", "combined"]:
            if not np.isnan(acc[d]) and acc[d] > best_s:
                best, best_s = d, acc[d]
        return best

    loqo = {}
    for q in qs:
        if not others[q]:
            loqo[q] = "policy"
            continue
        loqo[q] = pick({d: np.nanmean(C[d][others[q]].to_numpy()) for d in DOC_CHOICES})
    loqo_lodo = {}
    for dev in devices:
        m = {}
        for q in qs:
            if not others[q]:
                m[q] = "policy"
                continue
            m[q] = pick({d: np.nanmean(C[d].drop(index=dev)[others[q]].to_numpy()) for d in DOC_CHOICES})
        loqo_lodo[dev] = pd.Series(m)
    return pd.Series(loqo), loqo_lodo
