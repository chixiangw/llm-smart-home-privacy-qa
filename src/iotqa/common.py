"""Shared constants, data loading, metrics, and statistics for the analysis scripts.

Conventions:
- Labels: Yes = 1, No = 0, Unknown = 2.
- A case is a (device, Essential Question) pair; 1,610 cases (14 devices x 115 EQs).
- Matched reference: Policy -> Policy ground truth, Manual -> Manual ground truth,
  Combined and No Context -> Combined ground truth.
- Balanced accuracy (BA): mean recall over the ground-truth classes present in the evaluated set.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` to the artifact folder (the one that holds data/questions.csv)."""
    p = Path(start or Path.cwd()).resolve()
    for cand in [p, *p.parents]:
        if (cand / "data" / "questions.csv").is_file():
            return cand
    raise FileNotFoundError("Could not find the artifact folder (the folder with data/questions.csv).")


REPO_ROOT = find_repo_root(Path(__file__).parent)
DATA_DIR = Path(os.environ.get("IOTQA_DATA", REPO_ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("IOTQA_OUTPUT", REPO_ROOT / "outputs"))
DERIVED_ROOT = OUTPUT_DIR  # outputs of earlier analysis scripts
MAIN_CSV = DATA_DIR / "llm_responses" / "llm_responses.csv"
LATEX_DIR = OUTPUT_DIR / "latex"  # LaTeX tables in the paper's format


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and "IPKernelApp" in ip.config
    except Exception:
        return False


if _in_notebook():
    from IPython.display import display  # noqa: F401
else:
    def display(obj):  # plain Python: print tables instead of rendering them
        print(obj.to_string() if hasattr(obj, "to_string") else obj)

    try:  # plain Python: do not open a browser window for each figure
        import plotly.graph_objects as _go
        _go.Figure.show = lambda self, *args, **kwargs: None
    except ImportError:
        pass

N_CASES = 1610
N_DEVICES = 14
N_EQS = 115
BOOT_SEED = 20261102
N_BOOT = 2000
PRACTICAL_THRESHOLD = 0.03  # 3 percentage points of BA

# ---------------------------------------------------------------------------
# Models, conditions, labels
# ---------------------------------------------------------------------------

# Order of the columns in the main CSV (also the row order of Table 4).
MODELS = [
    "deepseekv3", "claude3haiku", "llama318b", "gemini25flash", "gpt5",
    "gemini2flash", "gpt5mini", "llama4maverick", "gpt4omini", "llama3211b",
]
# Order used in Figure 2 / Figure 4 / the appendix tables (by brand).
MODELS_BY_BRAND = [
    "llama318b", "llama3211b", "llama4maverick", "gemini2flash", "gemini25flash",
    "claude3haiku", "deepseekv3", "gpt4omini", "gpt5mini", "gpt5",
]
MODEL_DISPLAY = {
    "deepseekv3": "DeepSeek V3", "claude3haiku": "Claude 3 Haiku", "llama318b": "Llama 3.1 8B",
    "gemini25flash": "Gemini 2.5 Flash", "gpt5": "GPT-5", "gemini2flash": "Gemini 2.0 Flash",
    "gpt5mini": "GPT-5 mini", "llama4maverick": "Llama 4 Maverick", "gpt4omini": "GPT-4o mini",
    "llama3211b": "Llama 3.2 11B",
}
CONDITIONS = ["policy", "manual", "combined", "nocontext"]
WITH_CONTEXT = ["policy", "manual", "combined"]
COND_DISPLAY = {"policy": "Policy", "manual": "Manual", "combined": "Combined",
                "nocontext": "No Context", "prompt_only": "Prompt-only"}
DOCS = ["manual", "policy"]  # single documents that the annotators labeled

YES, NO, UNK = 1, 0, 2
LABEL_NAME = {YES: "Yes", NO: "No", UNK: "Unknown"}
LABEL_CODE = {v: k for k, v in LABEL_NAME.items()}
LABEL_ORDER = [YES, NO, UNK]

ERROR_TYPES = ["correct", "unsupported_yes", "unsupported_no", "opposite", "missed"]


def raw_pred_col(cond: str, model: str) -> str:
    """Column name of an LLM answer in the main CSV."""
    if cond == "nocontext":
        return f"{model}_3way_nocontext_new"
    prefix = {"manual": "manuals", "policy": "policies", "combined": "combined"}[cond]
    return f"{prefix}_3way_wholedoc_temp0_{model}"


def pred_col(cond: str, model: str) -> str:
    """Standardized column name of an LLM answer in ``load_cases()``."""
    return f"pred_{cond}_{model}"


def gt_col(ref: str) -> str:
    """Standardized GT column for a reference document ('policy', 'manual', 'combined')."""
    return f"gt_{ref}"


def matched_ref(cond: str) -> str:
    """Reference document of a condition under the matched reference."""
    return {"policy": "policy", "manual": "manual", "combined": "combined",
            "nocontext": "combined", "prompt_only": "combined"}[cond]


def ref_for(cond: str, reference: str = "matched") -> str:
    if reference == "matched":
        return matched_ref(cond)
    if reference == "common":
        return "combined"
    raise ValueError(reference)



# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

# Release annotator IDs -> roles used in the analysis code. Manual: A1, A2; Policy: A3, A4;
# AE: the adjudicating expert's aggregated annotation for each single document.
ANNOTATOR_ROLE = {("manual", "A1"): "a1", ("manual", "A2"): "a2", ("manual", "AE"): "ae",
                  ("policy", "A3"): "a1", ("policy", "A4"): "a2", ("policy", "AE"): "ae"}
RELEASE_COND = {"policy": "policy", "manual": "manual", "combined": "combined",
                "no_context": "nocontext"}


def question_list() -> list[str]:
    """The 115 Essential Questions in EQ order."""
    return pd.read_csv(DATA_DIR / "questions.csv")["question"].tolist()


def device_names() -> dict[str, str]:
    """Device ID -> device name."""
    d = pd.read_csv(DATA_DIR / "devices.csv")
    return dict(zip(d["device_id"], d["device_name"]))


def load_llm_responses() -> pd.DataFrame:
    """One row per (model, condition, device, EQ): response counts and the final answer."""
    return pd.read_csv(DATA_DIR / "llm_responses" / "llm_responses.csv")


def load_cases() -> pd.DataFrame:
    """Load the 1,610 cases as one table.

    Columns:
      device, q_idx (1..115), case_id, category, eq,
      gt_manual / gt_policy / gt_combined (int),
      f{1,2,3}_{a1,a2,ae}_{manual,policy} (annotator fields; ae = adjudicating expert),
      ann3_{a1,a2,ae}_{doc} (three-way labels), invalid_{a1,a2}_{doc}, agreed_f1f2_{doc},
      agreed_3way_{doc}, agreed_f1_{doc}, agreed_all, pred_<cond>_<model> (int).
    """
    q = pd.read_csv(DATA_DIR / "questions.csv")
    df = pd.read_csv(DATA_DIR / "annotations" / "ground_truth.csv")
    df = df.rename(columns={"device_id": "device", "eq_id": "q_idx"})
    df = df.sort_values(["device", "q_idx"]).reset_index(drop=True)
    assert len(df) == N_CASES, len(df)
    assert df["device"].nunique() == N_DEVICES
    assert (df.groupby("device").size() == N_EQS).all()
    df["case_id"] = df["device"] + "_" + df["q_idx"].map(lambda i: f"{i:03d}")
    qi = q.set_index("eq_id")
    df["category"] = df["q_idx"].map(qi["category"])
    df["eq"] = df["q_idx"].map(qi["question"])
    for ref in ["manual", "policy", "combined"]:
        df[gt_col(ref)] = df[gt_col(ref)].map(LABEL_CODE).astype(int)
    key = pd.MultiIndex.from_frame(df[["device", "q_idx"]])

    a = pd.read_csv(DATA_DIR / "annotations" / "annotations.csv")
    a["role"] = [ANNOTATOR_ROLE[(d, x)] for d, x in zip(a["document"], a["annotator"])]
    for doc in DOCS:
        sub = a[a["document"] == doc].set_index(["device_id", "eq_id", "role"])
        for f, col in ((1, "field1_answer"), (2, "field2_info_available"), (3, "field3_inference")):
            wide = sub[col].unstack("role")
            for role in ("a1", "a2", "ae"):
                df[f"f{f}_{role}_{doc}"] = wide[role].reindex(key).astype(float).to_numpy()
        for ann in ("a1", "a2"):
            df[f"ann3_{ann}_{doc}"] = three_way_label(df[f"f1_{ann}_{doc}"], df[f"f2_{ann}_{doc}"])
            df[f"invalid_{ann}_{doc}"] = (df[f"f1_{ann}_{doc}"] == 1) & (df[f"f2_{ann}_{doc}"] == 0)
        df[f"agreed_f1f2_{doc}"] = (df[f"f1_a1_{doc}"] == df[f"f1_a2_{doc}"]) & (
            df[f"f2_a1_{doc}"] == df[f"f2_a2_{doc}"])
        df[f"agreed_f1_{doc}"] = df[f"f1_a1_{doc}"] == df[f"f1_a2_{doc}"]
        df[f"agreed_3way_{doc}"] = df[f"ann3_a1_{doc}"] == df[f"ann3_a2_{doc}"]
        df[f"ann3_ae_{doc}"] = three_way_label(df[f"f1_ae_{doc}"], df[f"f2_ae_{doc}"])
    df["agreed_all"] = df["agreed_3way_manual"] & df["agreed_3way_policy"]

    r = load_llm_responses()
    r["cond"] = r["condition"].map(RELEASE_COND)
    wide = r.set_index(["device_id", "eq_id", "cond", "model"])["answer"].unstack(["cond", "model"])
    preds = pd.DataFrame({pred_col(c, m): wide[(c, m)].reindex(key).map(LABEL_CODE).to_numpy()
                          for c in CONDITIONS for m in MODELS}, index=df.index)
    return pd.concat([df, preds], axis=1).copy()


# ---------------------------------------------------------------------------
# Labels and agreement
# ---------------------------------------------------------------------------


def three_way_label(f1, f2, invalid: str = "unknown"):
    """Three-way label from annotator fields: Unknown if F2 = 0; Yes if F1 = 1; No if F1 = 0.

    ``invalid`` controls F1 = 1 with F2 = 0: 'unknown' (plan rule) or 'nan' (as in the original
    per-EQ routing notebook, which dropped such responses).
    """
    idx = f1.index if isinstance(f1, pd.Series) else None
    f1 = pd.Series(np.asarray(f1, dtype=float), index=idx)
    f2 = pd.Series(np.asarray(f2, dtype=float), index=f1.index)
    out = pd.Series(np.nan, index=f1.index)
    out[(f2 == 0)] = UNK
    out[(f2 == 1) & (f1 == 1)] = YES
    out[(f2 == 1) & (f1 == 0)] = NO
    if invalid == "nan":
        out[(f1 == 1) & (f2 == 0)] = np.nan
    elif invalid != "unknown":
        raise ValueError(invalid)
    return out


def status_single_doc(df: pd.DataFrame, doc: str) -> pd.Series:
    """'agreed' if the two annotators gave the same F1 and F2 (AE did not review), else 'adjudicated'."""
    return np.where(df[f"agreed_f1f2_{doc}"], "agreed", "adjudicated")


def agreement_mask(df: pd.DataFrame, cond: str, kind: str = "3way") -> pd.Series:
    """Agreement status for a condition. kind: '3way' (primary), 'f1' (Section 7.6.2), 'f1f2'.

    Combined and No Context: agreed only if both pairs agreed.
    """
    if cond in DOCS:
        return df[f"agreed_{kind}_{cond}"].astype(bool)
    return (df[f"agreed_{kind}_manual"] & df[f"agreed_{kind}_policy"]).astype(bool)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def balanced_accuracy(y_true, y_pred) -> float:
    """Mean recall over the GT classes present in ``y_true`` (sklearn's balanced_accuracy_score).

    Pairs with a missing value are dropped. Returns NaN for an empty set.
    """
    t = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    ok = ~(np.isnan(t) | np.isnan(p))
    t, p = t[ok], p[ok]
    if t.size == 0:
        return float("nan")
    recalls = [np.mean(p[t == c] == c) for c in np.unique(t)]
    return float(np.mean(recalls))


def accuracy(y_true, y_pred) -> float:
    t = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    ok = ~(np.isnan(t) | np.isnan(p))
    if ok.sum() == 0:
        return float("nan")
    return float(np.mean(t[ok] == p[ok]))


def legacy_ba_rounded(gt, preds) -> float:
    """The balanced_accuracy() of the original plotting notebooks: rounded to 3 decimals."""
    return round(balanced_accuracy(gt, preds), 3)


def error_type(gt, pred) -> np.ndarray:
    """Error type per answer: correct, unsupported_yes, unsupported_no, opposite, missed."""
    g = np.asarray(gt, dtype=float)
    a = np.asarray(pred, dtype=float)
    out = np.full(g.shape, "missing", dtype=object)
    out[a == g] = "correct"
    out[(g == UNK) & (a == YES)] = "unsupported_yes"
    out[(g == UNK) & (a == NO)] = "unsupported_no"
    out[((g == YES) & (a == NO)) | ((g == NO) & (a == YES))] = "opposite"
    out[np.isin(g, [YES, NO]) & (a == UNK)] = "missed"
    return out


def error_rates(gt, pred) -> dict:
    """Counts and rates with opportunity denominators (plan Section 1.3)."""
    g = np.asarray(gt, dtype=float)
    et = error_type(g, pred)
    n_unk = int(np.sum(g == UNK))
    n_def = int(np.sum(np.isin(g, [YES, NO])))
    cnt = {k: int(np.sum(et == k)) for k in ERROR_TYPES}
    out = {f"n_{k}": v for k, v in cnt.items()}
    out.update(n_gt_unknown=n_unk, n_gt_definitive=n_def, n=len(g))
    out["rate_unsupported"] = (cnt["unsupported_yes"] + cnt["unsupported_no"]) / n_unk if n_unk else np.nan
    out["rate_unsupported_yes"] = cnt["unsupported_yes"] / n_unk if n_unk else np.nan
    out["rate_unsupported_no"] = cnt["unsupported_no"] / n_unk if n_unk else np.nan
    out["rate_opposite"] = cnt["opposite"] / n_def if n_def else np.nan
    out["rate_missed"] = cnt["missed"] / n_def if n_def else np.nan
    out["error_rate"] = 1 - cnt["correct"] / len(g) if len(g) else np.nan
    return out


def score(df: pd.DataFrame, cond: str, model: str, reference: str = "matched",
          metric: str = "ba", mask=None) -> float:
    """Score one LLM under one condition on (a subset of) the cases."""
    d = df if mask is None else df[np.asarray(mask, dtype=bool)]
    g = d[gt_col(ref_for(cond, reference))]
    p = d[pred_col(cond, model)]
    return balanced_accuracy(g, p) if metric == "ba" else accuracy(g, p)


def per_device_scores(df: pd.DataFrame, cond: str, model: str, reference: str = "matched",
                      metric: str = "ba", mask=None) -> pd.Series:
    """Score per device (index: device key, sorted)."""
    d = df if mask is None else df[np.asarray(mask, dtype=bool)]
    ref = gt_col(ref_for(cond, reference))
    pc = pred_col(cond, model)
    f = balanced_accuracy if metric == "ba" else accuracy
    return d.groupby("device").apply(lambda x: f(x[ref], x[pc]), include_groups=False).sort_index()


def score_table(df: pd.DataFrame, conds=CONDITIONS, models=MODELS, reference: str = "matched",
                metric: str = "ba", mask=None, summary: str = "median_of_devices") -> pd.DataFrame:
    """Rows: models; columns: conditions. summary: 'median_of_devices' (Table 2 convention),
    'mean_of_devices', or 'pooled' (one score over all selected cases)."""
    out = {}
    for c in conds:
        col = {}
        for m in models:
            if summary == "pooled":
                col[m] = score(df, c, m, reference, metric, mask)
            else:
                s = per_device_scores(df, c, m, reference, metric, mask)
                col[m] = float(s.median() if summary == "median_of_devices" else s.mean())
        out[c] = col
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Subsets (plan Section 1.3)
# ---------------------------------------------------------------------------


def subsets(df: pd.DataFrame) -> dict[str, pd.Series]:
    gp, gm, gc = df["gt_policy"], df["gt_manual"], df["gt_combined"]
    s = {
        "S_same": gp == gc,
        "S_manual_adds": (gp == UNK) & gc.isin([YES, NO]),
        "S_conflict": (gp == NO) & (gc == YES),
        "S_unavail": gc == UNK,
        "S_avail_P": gp.isin([YES, NO]),
        "S_avail_M": gm.isin([YES, NO]),
        "S_avail_C": gc.isin([YES, NO]),
        "S_agreed_all": df["agreed_all"].astype(bool),
    }
    return {k: v.astype(bool) for k, v in s.items()}


# ---------------------------------------------------------------------------
# Agreement statistics for two raters
# ---------------------------------------------------------------------------


def _clean_pair(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    return a[ok], b[ok]


def raw_agreement(a, b) -> float:
    a, b = _clean_pair(a, b)
    return float(np.mean(a == b)) if a.size else np.nan


def cohen_kappa(a, b, categories: Sequence | None = None) -> float:
    a, b = _clean_pair(a, b)
    if a.size == 0:
        return np.nan
    cats = np.unique(np.concatenate([a, b])) if categories is None else np.asarray(categories, float)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def gwet_ac1(a, b, categories: Sequence) -> float:
    """Gwet's AC1 for two raters. ``categories`` is the full rating scale (for example [0, 1, 2])."""
    a, b = _clean_pair(a, b)
    if a.size == 0:
        return np.nan
    q = len(categories)
    po = np.mean(a == b)
    pi = np.array([(np.mean(a == c) + np.mean(b == c)) / 2 for c in categories])
    pe = float(np.sum(pi * (1 - pi)) / (q - 1))
    return float((po - pe) / (1 - pe))


def krippendorff_alpha_nominal(a, b) -> float:
    """Krippendorff's alpha (nominal) for two coders and no missing values."""
    a, b = _clean_pair(a, b)
    if a.size == 0:
        return np.nan
    vals = np.concatenate([a, b])
    cats = np.unique(vals)
    n = vals.size  # number of pairable values
    # coincidence matrix: each unit with two values contributes o[c,k] += 1/(m-1) for both orders
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        o[idx[x], idx[y]] += 1
        o[idx[y], idx[x]] += 1
    nc = o.sum(axis=1)
    d_o = (o.sum() - np.trace(o)) / n
    d_e = (n * n - np.sum(nc ** 2)) / (n * (n - 1))
    return float(1 - d_o / d_e) if d_e > 0 else np.nan


def agreement_stats(a, b, categories: Sequence) -> dict:
    return {
        "n": int(_clean_pair(a, b)[0].size),
        "raw_agreement": raw_agreement(a, b),
        "cohen_kappa": cohen_kappa(a, b, categories),
        "gwet_ac1": gwet_ac1(a, b, categories),
        "kripp_alpha": krippendorff_alpha_nominal(a, b),
    }


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------


def holm(pvals: Sequence[float]) -> np.ndarray:
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def bh(pvals: Sequence[float]) -> np.ndarray:
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def wilcoxon_p(x, y=None, **kw) -> float:
    """Two-sided Wilcoxon signed-rank p-value (scipy defaults); 1.0 if all differences are zero."""
    x = np.asarray(x, dtype=float)
    d = x if y is None else x - np.asarray(y, dtype=float)
    d = d[~np.isnan(d)]
    if d.size == 0 or np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d, **kw).pvalue)


def mcnemar_exact(correct_a, correct_b) -> dict:
    """Exact McNemar test on paired correctness (two-sided binomial test on discordant pairs)."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int(np.sum(a & ~b))  # a correct, b wrong
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    p = 1.0 if n == 0 else float(stats.binomtest(n01, n, 0.5).pvalue)
    return {"a_only": n01, "b_only": n10, "p": p}


def cluster_bootstrap(df: pd.DataFrame, stat_fn: Callable[[pd.DataFrame], float | np.ndarray],
                      cluster: str = "device", n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                      ci: float = 0.95) -> dict:
    """Percentile bootstrap that resamples clusters (devices) with replacement.

    ``stat_fn`` receives a resampled data frame (clusters may repeat; a column '_boot_cluster'
    gives a unique id per drawn cluster) and returns a float or an array.
    """
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster, sort=True)}
    keys = list(groups)
    est = np.asarray(stat_fn(df), dtype=float)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        parts = []
        for j, i in enumerate(pick):
            g = groups[keys[i]].copy()
            g["_boot_cluster"] = j
            parts.append(g)
        draws.append(np.asarray(stat_fn(pd.concat(parts, ignore_index=True)), dtype=float))
    draws = np.array(draws)
    lo, hi = np.nanpercentile(draws, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100], axis=0)
    return {"estimate": est, "ci_low": lo, "ci_high": hi, "n_boot": n_boot, "seed": seed}


def device_bootstrap_indices(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                             cluster: str = "device") -> list[np.ndarray]:
    """Row-index arrays for a device bootstrap (fast path for statistics on numpy arrays)."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(df[cluster], sort=True)
    rows_by = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([rows_by[i] for i in pick]))
    return out


def summarize_paired(diff: Sequence[float], threshold: float = PRACTICAL_THRESHOLD) -> dict:
    """Effect-size summary of paired differences over LLMs."""
    d = np.asarray(diff, dtype=float)
    return {
        "median_diff": float(np.median(d)),
        "mean_diff": float(np.mean(d)),
        "n_positive": int(np.sum(d > 0)),
        "n_negative": int(np.sum(d < 0)),
        "n_ge_threshold": int(np.sum(d >= threshold)),
        "n_le_minus_threshold": int(np.sum(d <= -threshold)),
        "n": int(d.size),
    }


def fmt_p(p: float) -> str:
    if p is None or np.isnan(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def round_half_up(x: float, nd: int = 3) -> float:
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass
class Manifest:
    """Records inputs, outputs, package versions, and run time in ``manifest.json``."""
    notebook: str
    out_dir: Path
    seeds: dict = field(default_factory=dict)
    inputs: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    notes: dict = field(default_factory=dict)
    t0: float = field(default_factory=time.time)
    started_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self):
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _rel(self, p: Path) -> str:
        return str(p.relative_to(REPO_ROOT)) if p.is_absolute() and REPO_ROOT in p.parents else str(p)

    def add_input(self, path: Path | str):
        p = Path(path)
        if self._rel(p) not in [i["path"] for i in self.inputs]:
            self.inputs.append({"path": self._rel(p), "sha256": sha256_file(p)})

    def add_output(self, path: Path | str):
        rel = self._rel(Path(path))
        if rel not in self.outputs:
            self.outputs.append(rel)

    def write(self) -> Path:
        import importlib.metadata as md
        pk = {}
        for name in ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "plotly", "kaleido"]:
            try:
                pk[name] = md.version(name)
            except Exception:
                pk[name] = "not installed"
        man = {
            "script": self.notebook,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": pk,
            "random_seeds": self.seeds,
            "inputs": self.inputs,
            "outputs": sorted(self.outputs),
            "run_time_seconds": round(time.time() - self.t0, 2),
            "notes": self.notes,
        }
        path = self.out_dir / "manifest.json"
        path.write_text(json.dumps(man, indent=2, default=str))
        return path


def out_dir(name: str) -> Path:
    d = OUTPUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_table(df: pd.DataFrame, path: Path, manifest: Manifest | None = None, **kw) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, **kw)
    if manifest is not None:
        manifest.add_output(path)
    return path


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

PLOT_TEMPLATE = "plotly_white"
COND_COLORS = {"policy": "#1f77b4", "manual": "#ff7f0e", "combined": "#2ca02c",
               "nocontext": "#7f7f7f", "prompt_only": "#9467bd"}
ERROR_COLORS = {"correct": "#d9d9d9", "unsupported_yes": "#d62728", "unsupported_no": "#ff9896",
                "opposite": "#9467bd", "missed": "#1f77b4"}
ERROR_DISPLAY = {"correct": "Correct", "unsupported_yes": "Unsupported Yes",
                 "unsupported_no": "Unsupported No", "opposite": "Opposite", "missed": "Missed"}



def save_fig(fig, path: Path, manifest: Manifest | None = None, width=None, height=None, scale=1):
    """Write the figure as an image (PDF or PNG, needs Chrome for Kaleido) and as HTML. A PDF also gets
    a PNG copy, which the walkthrough notebook shows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    html = path.with_suffix(".html")
    fig.write_html(str(html), include_plotlyjs="cdn")
    if manifest is not None:
        manifest.add_output(html)
    try:
        fig.write_image(str(path), width=width, height=height, scale=scale)
    except Exception as e:  # Kaleido needs Chrome; the HTML file is always written.
        print(f"Note: {path.name} not written ({type(e).__name__}); see {html.name}.")
        return html
    if manifest is not None:
        manifest.add_output(path)
    if path.suffix == ".pdf":  # PNG copy, shown in the walkthrough notebook
        fig.write_image(str(path.with_suffix(".png")), width=width, height=height, scale=scale)
    return path

