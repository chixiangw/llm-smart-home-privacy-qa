"""Independent expert check (Sections 4.6.5 and 7.1): the expert's labels versus the ground truth.

Input: data/expert_check/expert_check.csv (100 sampled cases with the annotators' fields, the
adjudicator's fields, the final ground-truth label, the sampling weights, and the expert's answers)
and the LLM answers. Outputs: outputs/expert_check/.

The returned answer sheet contained three columns that an author pasted for a visual check ("AE label",
"Final GT label", "GT matches annotator"); the expert did not see them. The analysis uses only the
expert's fields (F1, F2, F3, evidence, page, notes).

Expert three-way label: Unknown if F2 = No; otherwise F1 (Yes or No). The annotators' three-way labels
before adjudication use the same rule (F1 = Yes with F2 = No gives Unknown).
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.proportion import proportion_confint

HERE = Path(__file__).resolve().parent
from iotqa import common as rc

SAMPLE = rc.DATA_DIR / "expert_check" / "expert_check.csv"
OUT = rc.out_dir("expert_check")
VERSIONS = {"final": SAMPLE}
PRIMARY = "final"
CATS = ["Yes", "No", "Unknown"]
CODE = {"Yes": rc.YES, "No": rc.NO, "Unknown": rc.UNK}
N_BOOT = 5000
SEED = 20261109
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


# ---------------------------------------------------------------------------
# Reading the returned workbook (standard library only; openpyxl is not installed)
# ---------------------------------------------------------------------------

def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_sheet(path: Path, name: str) -> pd.DataFrame:
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            ss.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    sheet = next(s for s in wb.find("m:sheets", NS) if s.get("name") == name)
    target = rels[sheet.get(f"{{{NS['r']}}}id")].lstrip("/")
    target = target if target.startswith("xl/") else "xl/" + target
    rows = []
    for row in ET.fromstring(z.read(target)).find("m:sheetData", NS):
        vals = {}
        for c in row:
            t, v, isv = c.get("t"), c.find("m:v", NS), c.find("m:is", NS)
            if t == "s" and v is not None:
                val = ss[int(v.text)]
            elif t == "inlineStr" and isv is not None:
                val = "".join(x.text or "" for x in isv.iter(f"{{{NS['m']}}}t"))
            else:
                val = v.text if v is not None else ""
            vals[_col(c.get("r"))] = val
        rows.append([vals.get(i, "") for i in range(max(vals) + 1)] if vals else [])
    head = rows[0]
    body = [r + [""] * (len(head) - len(r)) for r in rows[1:]]
    return pd.DataFrame([r[:len(head)] for r in body], columns=head)


def expert_label(f1: str, f2: str) -> str:
    if f1 not in ("Yes", "No") or f2 not in ("Yes", "No"):
        return ""
    if f1 == "Yes" and f2 == "No":
        return "Invalid"
    return "Unknown" if f2 == "No" else f1


def ann_label(f1: str, f2: str) -> str:
    """Annotator three-way label before adjudication (Section 5 rule: F2 = No -> Unknown)."""
    return "Unknown" if f2 == "No" else f1


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def codes(s: pd.Series) -> np.ndarray:
    return s.map(CODE).astype(float).to_numpy()


def stats(a: pd.Series, b: pd.Series, w: np.ndarray | None = None) -> dict:
    """Agreement, Cohen's kappa, Gwet's AC1 (weighted if w is given)."""
    x, y = codes(a), codes(b)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    w = np.ones(len(x)) if w is None else np.asarray(w, float)[ok]
    w = w / w.sum()
    po = float(np.sum(w * (x == y)))
    px = np.array([np.sum(w * (x == c)) for c in (1, 0, 2)])
    py = np.array([np.sum(w * (y == c)) for c in (1, 0, 2)])
    pe_k = float(np.sum(px * py))
    pi = (px + py) / 2
    pe_g = float(np.sum(pi * (1 - pi)) / 2)
    return dict(n=int(ok.sum()), agree=int(np.sum(x == y)), agreement=po,
                kappa=(po - pe_k) / (1 - pe_k) if pe_k < 1 else np.nan,
                ac1=(po - pe_g) / (1 - pe_g))


def boot(df: pd.DataFrame, a: str, b: str, weighted: bool, rng) -> dict:
    """Bootstrap over cases within the four sampling strata (the design's sampling unit)."""
    groups = [g.index.to_numpy() for _, g in df.groupby("Stratum")]
    res = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        d = df.loc[idx]
        res.append(stats(d[a], d[b], d.Weight.to_numpy() if weighted else None))
    r = pd.DataFrame(res)
    return {f"{k}_lo": float(np.nanpercentile(r[k], 2.5)) for k in ("agreement", "kappa", "ac1")} | \
           {f"{k}_hi": float(np.nanpercentile(r[k], 97.5)) for k in ("agreement", "kappa", "ac1")}


def wilson(k: int, n: int) -> tuple[float, float]:
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return float(lo), float(hi)


# ---------------------------------------------------------------------------

def load_expert(path: Path, key: pd.DataFrame) -> pd.DataFrame:
    q = pd.read_csv(path, keep_default_na=False)
    assert (q.Item.to_numpy() == key.Item.to_numpy()).all()
    out = pd.DataFrame({
        "Item": q.Item,
        "F1": q["Expert F1"], "F2": q["Expert F2"], "F3": q["Expert F3"],
        "Evidence": q["Expert evidence given"], "Page": q["Expert page"], "Notes": q["Expert notes"],
    })
    out["Label"] = [expert_label(a, b) for a, b in zip(out.F1, out.F2)]
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    key = pd.read_csv(SAMPLE, keep_default_na=False)
    key["Half"] = np.where(key.Status.str.startswith("Adjudicated"), "adjudicated", "agreed")
    key["Ann1"] = [ann_label(a, b) for a, b in zip(key["Ann1 F1"], key["Ann1 F2"])]
    key["Ann2"] = [ann_label(a, b) for a, b in zip(key["Ann2 F1"], key["Ann2 F2"])]
    key["GT"] = key["Final GT label"]
    results: dict = {"primary_version": PRIMARY, "primary_file": str(VERSIONS[PRIMARY].name)}

    ex = {v: load_expert(p, key) for v, p in VERSIONS.items()}
    m = key.copy()
    for v, e in ex.items():
        for c in ["F1", "F2", "F3", "Evidence", "Label"]:
            m[f"{v}_{c}"] = e[c].to_numpy()
    m["Expert"] = m[f"{PRIMARY}_Label"]
    assert (m.Expert != "").all() and (m.Expert != "Invalid").all(), "primary version has missing or invalid answers"

    # ---------------- completeness, and the record of the intermediate snapshot ----------------
    for v, e in ex.items():
        results[f"completeness_{v}"] = dict(
            rows=len(e), f1_f2_answered=int((e.Label != "").sum()), missing_items=list(e.Item[e.Label == ""]),
            invalid_f1yes_f2no=int((e.Label == "Invalid").sum()),
            f3_blank=int((e.F3 == "").sum()), f3_blank_when_f2_no=int(((e.F3 == "") & (e.F2 == "No")).sum()),
            f3_blank_when_f2_yes=int(((e.F3 == "") & (e.F2 == "Yes")).sum()),
            evidence_given=int((e.Evidence != "").sum()), pages=int((e.Page != "").sum()),
            notes=int((e.Notes != "").sum()))

    # ---------------- expert versus final label ----------------
    rows = []
    for v in [PRIMARY]:
        col = f"{v}_Label"
        d0 = m[m[col] != ""].reset_index(drop=True)
        for half in ["adjudicated", "agreed", "all (unweighted)", "population (weighted)"]:
            d = d0 if half.startswith(("all", "population")) else d0[d0.Half == half].reset_index(drop=True)
            weighted = half.startswith("population")
            st = stats(d[col], d.GT, d.Weight.to_numpy() if weighted else None)
            row = dict(version=v if v == PRIMARY else "intermediate (record only)", group=half) | st
            if not weighted:
                row["wilson_lo"], row["wilson_hi"] = wilson(st["agree"], st["n"])
            if v == PRIMARY:
                row |= boot(d, col, "GT", weighted, rng)
            rows.append(row)
    agr = pd.DataFrame(rows)
    agr.to_csv(OUT / "e3v3_agreement_with_gt.csv", index=False)
    results["agreement_with_gt"] = agr.round(4).to_dict(orient="records")

    # difference between halves (primary version)
    a_adj, a_agr = m[m.Half == "adjudicated"], m[m.Half == "agreed"]
    k1, n1 = int((a_adj.Expert == a_adj.GT).sum()), len(a_adj)
    k2, n2 = int((a_agr.Expert == a_agr.GT).sum()), len(a_agr)
    results["difference_adjudicated_minus_agreed"] = dict(
        adjudicated=f"{k1}/{n1}", agreed=f"{k2}/{n2}", diff=k1 / n1 - k2 / n2,
        fisher_p=float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]))

    # ---------------- adjudicated cases: whose side? ----------------
    side_rows = []
    for v in [PRIMARY]:
        d = m[(m.Half == "adjudicated") & (m[f"{v}_Label"] != "")]
        def side(r):
            e = r[f"{v}_Label"]
            overruled = {x for x in (r.Ann1, r.Ann2) if x != r.GT}
            if e == r.GT:
                return "same as AE (final label)"
            if e in overruled:
                return "same as the overruled annotator"
            return "neither"
        s = d.apply(side, axis=1).value_counts()
        disputed = d[d.Ann1 != d.Ann2]
        s2 = disputed.apply(side, axis=1).value_counts()
        side_rows.append(dict(version=v, n=len(d), **{k: int(s.get(k, 0)) for k in
                              ["same as AE (final label)", "same as the overruled annotator", "neither"]},
                              n_label_disputed=len(disputed),
                              **{f"disputed: {k}": int(s2.get(k, 0)) for k in
                                 ["same as AE (final label)", "same as the overruled annotator", "neither"]}))
    pd.DataFrame(side_rows).to_csv(OUT / "e3v3_adjudicated_side.csv", index=False)
    results["adjudicated_side"] = side_rows

    # ---------------- pairwise agreement (expert, Ann1, Ann2, final) ----------------
    pw = []
    for half in ["adjudicated", "agreed", "population (weighted)"]:
        d = m.reset_index(drop=True) if half.startswith("population") else \
            m[m.Half == half].reset_index(drop=True)
        w = d.Weight.to_numpy() if half.startswith("population") else None
        for a, b in [("Expert", "GT"), ("Expert", "Ann1"), ("Expert", "Ann2"), ("Ann1", "Ann2")]:
            row = dict(group=half, pair=f"{a} vs {b}") | stats(d[a], d[b], w)
            row |= boot(d, a, b, w is not None, rng)
            pw.append(row)
    pw = pd.DataFrame(pw)
    pw.to_csv(OUT / "e3v3_pairwise_agreement.csv", index=False)
    results["pairwise"] = pw.round(4).to_dict(orient="records")

    # ---------------- confusion matrices and disagreement list ----------------
    conf = []
    for v in [PRIMARY]:
        for half in ["adjudicated", "agreed"]:
            d = m[(m.Half == half) & (m[f"{v}_Label"] != "")]
            ct = pd.crosstab(d.GT, d[f"{v}_Label"]).reindex(index=CATS, columns=CATS, fill_value=0)
            for g in CATS:
                conf.append(dict(version=v, group=half, final_label=g, **{f"expert_{c}": int(ct.loc[g, c]) for c in CATS}))
    pd.DataFrame(conf).to_csv(OUT / "e3v3_confusion.csv", index=False)

    def dtype(g, e):
        if g == e:
            return "same"
        if {g, e} == {"Unknown", "Yes"}:
            return "Yes vs Unknown"
        if {g, e} == {"Unknown", "No"}:
            return "No vs Unknown"
        return "Yes vs No"
    dis = m[m.Expert != m.GT].copy()
    dis["type"] = [dtype(g, e) for g, e in zip(dis.GT, dis.Expert)]
    dis[["Item", "Half", "Device", "Document type", "Question category", "Question", "Ann1", "Ann2", "AE label",
         "GT", "Expert", "type"]] \
        .to_csv(OUT / "e3v3_disagreements.csv", index=False)
    results["disagreements"] = dis[["Item", "Half", "Ann1", "Ann2", "GT", "Expert", "type"]].to_dict(orient="records")

    # ---------------- LLM answers on the sampled cases (item 6b) ----------------
    df = rc.load_cases()
    llm_rows, acc_rows = [], []
    m_llm = m.copy()
    for model in rc.MODELS:
        vals = []
        for _, r in m.iterrows():
            cond = "manual" if r.unit_id.startswith("manual:") else "policy"
            x = df.loc[df.case_id == r.case_id, rc.pred_col(cond, model)].iloc[0]
            vals.append(rc.LABEL_NAME.get(int(x), "") if pd.notna(x) else "")
        m_llm[f"llm_{model}"] = vals
    m_llm.to_csv(OUT / "e3v3_merged_with_llm.csv", index=False)
    f = m_llm
    for half in ["adjudicated", "agreed", "all"]:
        d = f if half == "all" else f[f.Half == half]
        tot_err = tot_exp = 0
        for model in rc.MODELS:
            p = d[f"llm_{model}"]
            ok = p != ""
            err = ok & (p != d.GT)
            exp_eq = err & (p == d.Expert)
            tot_err += int(err.sum())
            tot_exp += int(exp_eq.sum())
            llm_rows.append(dict(group=half, model=rc.MODEL_DISPLAY[model], answers=int(ok.sum()),
                                 errors_vs_final=int(err.sum()), expert_agrees_with_llm=int(exp_eq.sum()),
                                 share=exp_eq.sum() / err.sum() if err.sum() else np.nan,
                                 acc_vs_final=float((p[ok] == d.GT[ok]).mean()),
                                 acc_vs_expert=float((p[ok] == d.Expert[ok]).mean())))
        # population-weighted share (each case weighted by its inclusion weight)
        num = den = 0.0
        for model in rc.MODELS:
            p = d[f"llm_{model}"]
            err = ((p != "") & (p != d.GT)).to_numpy()
            num += float(np.sum(d.Weight.to_numpy() * (err & (p == d.Expert).to_numpy())))
            den += float(np.sum(d.Weight.to_numpy() * err))
        llm_rows.append(dict(group=half, model="All 10 LLMs (pooled)", errors_vs_final=tot_err,
                             expert_agrees_with_llm=tot_exp, share=tot_exp / tot_err if tot_err else np.nan,
                             share_weighted=num / den if den else np.nan))
    llm = pd.DataFrame(llm_rows)
    llm.to_csv(OUT / "e3v3_llm_errors_vs_expert.csv", index=False)
    results["llm_errors_pooled"] = llm[llm.model.str.startswith("All")].round(4).to_dict(orient="records")
    # weighted accuracy of each LLM against the final label and against the expert (population view)
    for model in rc.MODELS:
        p = f[f"llm_{model}"]
        ok = (p != "").to_numpy()
        w = f.Weight.to_numpy()[ok]
        acc_rows.append(dict(model=rc.MODEL_DISPLAY[model],
                             acc_w_vs_final=float(np.sum(w * (p[ok] == f.GT[ok])) / w.sum()),
                             acc_w_vs_expert=float(np.sum(w * (p[ok] == f.Expert[ok])) / w.sum())))
    acc = pd.DataFrame(acc_rows)
    acc["diff"] = acc.acc_w_vs_expert - acc.acc_w_vs_final
    acc["rank_final"] = acc.acc_w_vs_final.rank(ascending=False)
    acc["rank_expert"] = acc.acc_w_vs_expert.rank(ascending=False)
    acc.to_csv(OUT / "e3v3_llm_accuracy_final_vs_expert.csv", index=False)
    results["llm_accuracy_weighted"] = acc.round(4).to_dict(orient="records")
    results["llm_rank_spearman"] = float(acc.rank_final.corr(acc.rank_expert, method="spearman"))

    m.to_csv(OUT / "e3v3_merged.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: results[k] for k in [f"completeness_{PRIMARY}", 
                                              "difference_adjudicated_minus_agreed"]}, indent=1, default=str))
    print(agr[["version", "group", "n", "agree", "agreement", "kappa", "ac1", "wilson_lo", "wilson_hi",
               "agreement_lo", "agreement_hi", "kappa_lo", "kappa_hi"]].round(3).to_string())
    print(pd.DataFrame(side_rows).to_string())
    print(pw[["group", "pair", "n", "agreement", "kappa", "ac1", "kappa_lo", "kappa_hi"]].round(3).to_string())
    print(llm[llm.model.str.startswith("All")].to_string())
    print(llm[(llm.group == "all") & ~llm.model.str.startswith("All")][["model", "errors_vs_final",
          "expert_agrees_with_llm", "share"]].round(3).to_string())
    print(acc.round(3).to_string(), "spearman", results["llm_rank_spearman"])
    print(dis[["Item", "Half", "Device", "Document type", "Ann1", "Ann2", "GT", "Expert", "type"]].to_string())
    print(dis[["Item", "Question"]].to_string())


if __name__ == "__main__":
    main()
