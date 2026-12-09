"""Table 2 (Friedman and pairwise Wilcoxon tests across context conditions) and the per-LLM appendix table.

Generated from the cells [1, 4] of the authors' notebook overall_eval/all_eqs_boxplot_significance_analysis.ipynb; the cell code is unchanged except
for data loading (released data through iotqa.legacy) and output paths.
"""
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from iotqa import common as rc
from iotqa import legacy
from iotqa.common import display  # noqa: F401

warnings.filterwarnings("ignore")
OUT = rc.out_dir("context_conditions")
rc.LATEX_DIR.mkdir(parents=True, exist_ok=True)

df_all_ba = legacy.all_ba()


# %% Notebook cell 1
from collections import defaultdict
from tokenize import group
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
import itertools


data_map = defaultdict(dict)

list_model_names_by_brand = ['llama318b', 'llama3211b', 'llama4maverick', 'gemini2flash', 'gemini25flash', 'claude3haiku', 'deepseekv3', 'gpt4omini', 'gpt5mini', 'gpt5']

group_policy = []
group_manual = []
group_combined = []
group_nocontext = []

for llm_name in list_model_names_by_brand:
    group_policy.append(df_all_ba[f'policies_3way_wholedoc_temp0_{llm_name}'].iloc[0:14].to_list())
    group_manual.append(df_all_ba[f'manuals_3way_wholedoc_temp0_{llm_name}'].iloc[0:14].to_list())
    group_combined.append(df_all_ba[f'combined_3way_wholedoc_temp0_{llm_name}'].iloc[0:14].to_list())
    group_nocontext.append(df_all_ba[f'{llm_name}_3way_nocontext_new'].iloc[0:14].to_list())

data_map = {
    "Policy": group_policy,
    "Manual": group_manual,
    "Combined": group_combined,
    "No_Context": group_nocontext
}

# print(data_map.keys())

# print(data_map["Manual"])
# meani = []
# for listi in data_map["Manual"]:
#     meani.append(np.median(listi))
# print("data_map['Manual'] mean", meani)
# print(np.median(meani))

# print(data_map["Combined"])
# meanj = []
# for listj in data_map["Combined"]:
#     meanj.append(np.median(listj))
# print("data_map['Combined'] mean", meanj)
# print(np.median(meanj))


means_map = {}
for name, data in data_map.items():
    # Calculate mean of the 14 devices for each of the 10 LLMs
    # means_map[name] = [np.mean(llm_scores) for llm_scores in data]
    means_map[name] = [np.mean(llm_scores) for llm_scores in data]

for key in means_map.keys():
    print(key)
    print(means_map[key])
# print("means map:", means_map)

print("--- Median Accuracy per Group (across 10 LLMs) ---")
for name, scores in means_map.items():
    # print(f"{name}: {np.mean(scores):.4f}")
    print(f"{name}: {np.mean(scores):.4f}")
print("\n")


stat, p_value = stats.friedmanchisquare(
    means_map["Policy"],
    means_map["Manual"],
    means_map["Combined"],
    means_map["No_Context"]
)

print(f"Friedman Test: Statistic={stat:.4f}, p-value={p_value:.5e}")

if p_value > 0.05:
    print("No significant difference found. Stop here.")
else:
    print("Significant difference found. Proceeding to Pairwise comparisons...\n")


    # STEP 3: Post-hoc Pairwise (Wilcoxon Signed-Rank)
        
    # Generate all pairs of groups
    groups = list(means_map.keys())
    pairs = list(itertools.combinations(groups, 2))
    
    p_values = []
    pair_names = []
    
    for g1, g2 in pairs:
        # Wilcoxon is for PAIRED samples (same LLMs)
        s, p = stats.wilcoxon(means_map[g1], means_map[g2])
        p_values.append(p)
        pair_names.append(f"{g1} vs {g2}")
    

    # Correction (Holm-Bonferroni)

    reject, pvals_corrected, _, _ = multipletests(p_values, alpha=0.05, method='holm')
    
    print("--- Pairwise Comparisons (Wilcoxon + Holm Correction) ---")
    print(f"{'Comparison':<25} | {'Raw p':<10} | {'Corrected p':<12} | {'Significant?'}")
    print("-" * 65)
    
    for name, raw_p, corr_p, is_sig in zip(pair_names, p_values, pvals_corrected, reject):
        sig_str = "**YES**" if is_sig else "No"
        print(f"{name:<25} | {raw_p:.4f}     | {corr_p:.4f}       | {sig_str}")


# %% Notebook cell 4
# =============================================================================
# Per-LLM breakdown of the pairwise context-condition comparisons
# -> emits an ACM/booktabs appendix table
#
# Main text  (tab:pairwise_results_all_eqs): Wilcoxon paired across the 10 LLMs.
# This table                                : Wilcoxon paired across the 14 devices,
#                                             run separately for each LLM.
#
# Layout: one block per comparison. Within a block the six statistics are the
# rows and the 10 LLMs (plus an "Across LLMs" summary) are the columns, so the
# whole thing is a single ~40-row float rather than a multi-page longtable.
# =============================================================================

import itertools
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

N_DEVICES = 14

# Display order follows the order the LLMs are introduced in the paper (Sec. 6).
LLM_DISPLAY = [
    ("gpt4omini",      "GPT-4o mini"),
    ("gpt5mini",       "GPT-5 mini"),
    ("gpt5",           "GPT-5"),
    ("gemini2flash",   "Gemini 2.0 Flash"),
    ("gemini25flash",  "Gemini 2.5 Flash"),
    ("claude3haiku",   "Claude 3 Haiku"),
    ("llama318b",      "Llama 3.1 8B"),
    ("llama3211b",     "Llama 3.2 11B"),
    ("llama4maverick", "Llama 4 Maverick"),
    ("deepseekv3",     "DeepSeek V3"),
]

COND_COL = {
    "Policy":     lambda m: f"policies_3way_wholedoc_temp0_{m}",
    "Manual":     lambda m: f"manuals_3way_wholedoc_temp0_{m}",
    "Combined":   lambda m: f"combined_3way_wholedoc_temp0_{m}",
    "No Context": lambda m: f"{m}_3way_nocontext_new",
}

# scores[cond] -> (10 LLMs x 14 devices) matrix of balanced accuracies
scores = {
    cond: np.array([df_all_ba[col_of(m)].iloc[0:N_DEVICES].to_numpy()
                    for m, _ in LLM_DISPLAY])
    for cond, col_of in COND_COL.items()
}

PAIRS = list(itertools.combinations(COND_COL.keys(), 2))


def stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def fmt3(x):
    """Round half away from zero, matching the main-text table.

    Python's %.3f rounds half to even on the binary value, which renders the
    Manual vs. No Context aggregate delta (exactly 0.1765) as 0.176 while
    tab:pairwise_results_all_eqs reports 0.177. Half-up reproduces the
    published value for all six comparisons.
    """
    return str(Decimal(repr(float(x))).quantize(Decimal("0.001"),
                                                rounding=ROUND_HALF_UP))


def fmt_signed(x):
    out = fmt3(x)
    return out if out.startswith("-") else "+" + out


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else fmt3(p)


# ---------------------------------------------------------------- per-LLM tests
# Paired unit = the 14 devices. Holm corrects within each LLM over its own six
# comparisons, mirroring the family size the main-text analysis corrects over.
rows = []
for i, (m, label) in enumerate(LLM_DISPLAY):
    raw = [stats.wilcoxon(scores[g1][i], scores[g2][i]).pvalue for g1, g2 in PAIRS]
    _, corr, _, _ = multipletests(raw, alpha=0.05, method="holm")
    for (g1, g2), p_raw, p_corr in zip(PAIRS, raw, corr):
        med1, med2 = np.median(scores[g1][i]), np.median(scores[g2][i])
        rows.append(dict(comparison=f"{g1} vs. {g2}", llm=label,
                         med_g1=med1, med_g2=med2, delta=med1 - med2,
                         p_raw=p_raw, p_corr=p_corr))

df_per_llm = pd.DataFrame(rows)

# ----------------------------------------------- across-LLM reference (main text)
# Reproduces tab:pairwise_results_all_eqs: paired unit = the 10 LLMs, each
# summarized by its median across the 14 devices.
agg_raw = [stats.wilcoxon(np.median(scores[g1], axis=1),
                          np.median(scores[g2], axis=1)).pvalue for g1, g2 in PAIRS]
_, agg_corr, _, _ = multipletests(agg_raw, alpha=0.05, method="holm")
agg = {}
for (g1, g2), p_raw, p_corr in zip(PAIRS, agg_raw, agg_corr):
    m1 = np.median(np.median(scores[g1], axis=1))
    m2 = np.median(np.median(scores[g2], axis=1))
    agg[f"{g1} vs. {g2}"] = dict(med_g1=m1, med_g2=m2, delta=m1 - m2,
                                 p_raw=p_raw, p_corr=p_corr)

# --------------------------------------------------------------- console preview
pd.set_option("display.width", 250)
STAT_KEYS = ["med_g1", "med_g2", "delta", "p_raw", "p_corr"]
for g1, g2 in PAIRS:
    comp = f"{g1} vs. {g2}"
    blk = df_per_llm[df_per_llm.comparison == comp].set_index("llm")[STAT_KEYS].T
    blk["Across LLMs"] = [agg[comp][k] for k in STAT_KEYS]
    blk.index = [f"Med {g1}", f"Med {g2}", "Delta Median", "Raw p", "Corr p"]
    print(f"\n=== {comp} ===")
    print(blk.round(4).to_string())

# ------------------------------------------------------------------ LaTeX output
# Layout notes:
#  * 13 columns is wide for acmlarge's 452pt text block, so the LLM column
#    headers are rotated 90 degrees and p-values drop their leading zero.
#  * The comparison name is a \multirow cell -- vertically centered by \multirow
#    itself, horizontally centered by the "c" column type -- and \shortstack'd
#    over three lines to keep the first column narrow.

N_LLM = len(LLM_DISPLAY)


def stat_labels(g1, g2):
    return [rf"Med.\ \textit{{{g1}}}", rf"Med.\ \textit{{{g2}}}",
            r"$\Delta$ Median", r"Raw $p$", r"Corr.\ $p$", r"Sig."]


def fmt_cell(key, rec):
    if key in ("med_g1", "med_g2"):
        return fmt3(rec[key])
    if key == "delta":
        return fmt_signed(rec[key])
    return fmt_p(rec[key])


CAPTION = (
    r"\caption{Per-LLM decomposition of the pairwise context-condition comparisons "
    r"summarized in \tabref{pairwise_results_all_eqs}. For each LLM, balanced accuracy "
    r"is summarized as the median over the 14 devices under each context condition, and "
    r"the two conditions are compared with a Wilcoxon signed-rank test paired over those "
    r"14 devices ($n=14$). $\Delta$~Median is the first condition $-$ the second, and "
    r"Holm--Bonferroni correction is applied within each LLM over its own family of six "
    r"comparisons. The \textit{Across LLMs} column restates the corresponding main-text "
    r"result, where the same test is instead paired over the 10 LLMs ($n=10$). The two "
    r"are separate tests rather than a partition of one another: the per-LLM tests are "
    r"far less powered, so a non-significant per-LLM entry does not contradict a "
    r"significant aggregate effect.}")

header_cells = ["", ""]
header_cells += [rf"\rotatebox[origin=l]{{90}}{{{name}}}" for _, name in LLM_DISPLAY]
header_cells += [r"\rotatebox[origin=l]{90}{\textbf{Across LLMs}}"]

lines = [
    r"% Generated by all_eqs_boxplot_significance_analysis.ipynb -- do not edit by hand.",
    r"% Requires: booktabs, multirow, graphicx (all already loaded in paper/preamble.tex)",
    r"\begin{table}[tbp]",
    r"\centering",
    r"\footnotesize",
    r"\setlength{\tabcolsep}{3pt}",
    CAPTION,
    r"\tablabel{per_llm_pairwise_all_eqs}",
    r"\begin{threeparttable}",
    rf"\begin{{tabular}}{{@{{}}c l *{{{N_LLM}}}{{r}} @{{\hspace{{9pt}}}} r@{{}}}}",
    r"\toprule",
    " & ".join(header_cells) + r" \\",
    rf"\cmidrule(lr){{3-{N_LLM + 2}}}\cmidrule(l){{{N_LLM + 3}-{N_LLM + 3}}}",
]

for k, (g1, g2) in enumerate(PAIRS):
    comp = f"{g1} vs. {g2}"
    if k > 0:
        lines.append(r"\midrule")
    blk = df_per_llm[df_per_llm.comparison == comp].set_index("llm")
    name_cell = rf"\multirow{{6}}{{*}}{{\shortstack{{{g1}\\ vs.\\ {g2}}}}}"

    for j, (key, label) in enumerate(zip(STAT_KEYS + ["sig"], stat_labels(g1, g2))):
        lead = name_cell if j == 0 else ""
        if key == "sig":
            cells = [stars(blk.loc[name, "p_corr"]) for _, name in LLM_DISPLAY]
            cells.append(stars(agg[comp]["p_corr"]))
        else:
            cells = [fmt_cell(key, blk.loc[name]) for _, name in LLM_DISPLAY]
            cells.append(fmt_cell(key, agg[comp]))
        lines.append(f"{lead} & {label} & " + " & ".join(cells) + r" \\")

lines += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\begin{tablenotes}[flushleft]",
    r"\footnotesize",
    r"\item \textit{Significance markers:} *~$p<0.05$, **~$p<0.01$, ***~$p<0.001$; "
    r"n.s.~=~not significant.",
    r"\end{tablenotes}",
    r"\end{threeparttable}",
    r"\end{table}",
]
latex = "\n".join(lines)

# This notebook runs with cwd = code_new/plot_new/code (same convention as the
# "../../../data/..." and "../figures/..." paths used by the cells above),
# so this lands next to the notebook in overall_eval/.
out_path = str(rc.LATEX_DIR / "tab_per_llm_pairwise_all_eqs.tex")
with open(out_path, "w") as fh:
    fh.write(latex + "\n")

print("\n" + "=" * 78)
print(f"LaTeX written to {out_path}\n")
print(latex)

