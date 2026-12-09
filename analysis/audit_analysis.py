"""Section 7.3 (failure-mechanism audit of GPT-5 and GPT-5 mini) and the reasoning-token table (Appendix B.9).

Generated from the cells [0, 2, 4, 5, 6, 7, 8, 9, 10, 12, 13] of the authors' notebook code_new/plot_new/code/failure_analysis/step3_evidence_audit_analysis.ipynb; the cell code is unchanged except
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
OUT = rc.out_dir("audit")
rc.LATEX_DIR.mkdir(parents=True, exist_ok=True)

from iotqa import audit
FIG_OUTPUT_DIR = OUT


# %% Notebook cell 0
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Color convention (matches existing figures)
GPT5_COLOR = "#636EFA"   # blue
MINI_COLOR = "#EF553B"   # orange-red
MODEL_COLORS = {"gpt-5": GPT5_COLOR, "gpt-5-mini": MINI_COLOR}
MODEL_LABELS = {"gpt-5": "GPT-5", "gpt-5-mini": "GPT-5 mini"}


# %% Notebook cell 2
# Load analysis-ready CSVs
analysis_df = audit.load_prompt1()
dual_df = audit.load_dual()

print(f"analysis_ready.csv: {len(analysis_df)} rows, {analysis_df.columns.tolist()}")
print(f"dual_evidence_full.csv: {len(dual_df)} rows")
print(f"\nModels: {analysis_df['model'].value_counts().to_dict()}")
print(f"Pools:  {analysis_df['pool'].value_counts().to_dict()}")


# %% Notebook cell 4
# Compute answer stability and audit correctness rates
from sklearn.metrics import balanced_accuracy_score

def stability_summary(df, group_cols):
    """Compute answer_changed and audit_correct rates by group."""
    grouped = df.groupby(group_cols).agg(
        n=('case_id', 'count'),
        n_changed=('answer_changed', 'sum'),
        n_correct=('audit_correct', 'sum'),
    ).reset_index()
    grouped['pct_changed'] = (grouped['n_changed'] / grouped['n'] * 100).round(1)
    grouped['pct_correct'] = (grouped['n_correct'] / grouped['n'] * 100).round(1)
    grouped['pct_reproduced'] = (100 - grouped['pct_changed']).round(1)
    return grouped

# Overall by model
by_model = stability_summary(analysis_df, ['model'])
print("=== Answer Stability by Model ===")
for _, row in by_model.iterrows():
    print(f"  {MODEL_LABELS[row['model']]}: "
          f"{row['pct_reproduced']:.1f}% reproduced (same answer), "
          f"{row['pct_changed']:.1f}% changed, "
          f"{row['pct_correct']:.1f}% now correct (n={row['n']})")

# By model × pool
by_model_pool = stability_summary(analysis_df, ['model', 'pool'])
print("\n=== Answer Stability by Model × Pool ===")
print(by_model_pool[['model', 'pool', 'n', 'pct_reproduced', 'pct_changed', 'pct_correct']].to_string(index=False))

# By model × doc_type
by_model_doctype = stability_summary(analysis_df, ['model', 'doc_type'])
print("\n=== Answer Stability by Model × Doc Type ===")
print(by_model_doctype[['model', 'doc_type', 'n', 'pct_reproduced', 'pct_changed', 'pct_correct']].to_string(index=False))

# === Balanced accuracy: original (3-round majority) vs single-query audit ===
# Use the same metric reported in Section 7.4 ("How accurately do LLMs answer EQs?"):
# per-device BA (115 EQs each), then median across the 14 devices for each doc_type,
# then mean across the 3 doc_types. This makes the audit BA directly comparable to
# the original eval's reported BA scores.
print("\n=== Balanced Accuracy: Original (3-round majority) vs Audit (single query) ===")
print("Method: per-device BA, median across 14 devices, mean across 3 doc_types")
no_err = analysis_df[analysis_df['error'].isna() | (analysis_df['error'] == '')]

def median_then_mean_ba(df, pred_col):
    """Per-(model, doc_type, device) BA, median across devices, mean across doc_types."""
    rows = []
    for (model, doc_type, device), sub in df.groupby(['model', 'doc_type', 'device']):
        try:
            ba = balanced_accuracy_score(sub['gt_label'], sub[pred_col])
        except Exception:
            ba = float('nan')
        rows.append({'model': model, 'doc_type': doc_type, 'device': device, 'BA': ba})
    pdba = pd.DataFrame(rows)
    medians = pdba.groupby(['model', 'doc_type'])['BA'].median().reset_index()
    overall = medians.groupby('model')['BA'].mean().reset_index()
    overall.columns = ['model', 'BA']
    return medians, overall

orig_med, orig_overall = median_then_mean_ba(no_err, 'original_pred_label')
audit_med, audit_overall = median_then_mean_ba(no_err, 'audit_answer')

print("\nMedian BA across 14 devices, by (model, doc_type):")
combined = orig_med.merge(audit_med, on=['model', 'doc_type'], suffixes=('_orig', '_audit'))
combined['delta'] = combined['BA_audit'] - combined['BA_orig']
print(combined.round(4).to_string(index=False))

print("\nMean across 3 doc_types of those medians (the BA reported for each model):")
overall = orig_overall.merge(audit_overall, on='model', suffixes=('_orig', '_audit'))
overall['delta'] = overall['BA_audit'] - overall['BA_orig']
overall['model'] = overall['model'].map(MODEL_LABELS)
print(overall.round(4).to_string(index=False))

print("\nPer-pool flip rate (audit answer != original prediction):")
for model in ['gpt-5', 'gpt-5-mini']:
    sub = no_err[no_err['model'] == model]
    for pool in ['both_correct', 'both_wrong', 'gpt5_only_correct', 'mini_only_correct']:
        psub = sub[sub['pool'] == pool]
        if len(psub) == 0:
            continue
        flip = (psub['audit_answer'] != psub['original_pred_label']).mean()
        orig_corr = (psub['original_pred_label'] == psub['gt_label']).mean()
        audit_corr = (psub['audit_answer'] == psub['gt_label']).mean()
        print(f"  {MODEL_LABELS[model]:12s} {pool:18s} (n={len(psub):4d}): "
              f"flip={flip:.3f}, orig_correct={orig_corr:.3f}, audit_correct={audit_corr:.3f}")



# %% Notebook cell 5
# Figure: Answer stability by model and pool
pool_labels = {
    'both_correct': 'Both Correct',
    'both_wrong': 'Both Wrong',
    'mini_only_correct': 'Mini Only Correct\n(GPT-5 failed)',
    'gpt5_only_correct': 'GPT-5 Only Correct\n(Mini failed)',
}
pool_order = ['both_correct', 'both_wrong', 'mini_only_correct', 'gpt5_only_correct']

fig_stability = make_subplots(
    rows=1, cols=2,
    subplot_titles=['Same Answer as Original (%)', 'Audit Answer Correct (%)'],
    horizontal_spacing=0.12,
)

for col_idx, (metric, metric_col) in enumerate([
    ('Reproduced', 'pct_reproduced'),
    ('Correct', 'pct_correct'),
]):
    for model_name in ['gpt-5', 'gpt-5-mini']:
        model_data = by_model_pool[by_model_pool['model'] == model_name]
        model_data = model_data.set_index('pool').reindex(pool_order).reset_index()

        fig_stability.add_trace(
            go.Bar(
                name=MODEL_LABELS[model_name],
                x=[pool_labels[p] for p in model_data['pool']],
                y=model_data[metric_col],
                text=[f"{v:.1f}%" for v in model_data[metric_col]],
                textposition='outside',
                marker_color=MODEL_COLORS[model_name],
                showlegend=(col_idx == 0),
                legendgroup=model_name,
            ),
            row=1, col=col_idx + 1,
        )

fig_stability.update_yaxes(title_text='Percentage (%)', range=[0, 105], row=1, col=1)
fig_stability.update_yaxes(range=[0, 105], row=1, col=2)
fig_stability.update_layout(
    template='plotly_white',
    barmode='group',
    width=1100,
    height=500,
    font=dict(size=13),
    legend=dict(x=0.85, y=1.0),
    margin=dict(t=60, b=80),
)
fig_stability.show()


# %% Notebook cell 6
# H2 (over-reasoning) test using BOTH_WRONG ONLY
# Rationale: same 972 cases for both models = true apples-to-apples comparison.
# Removes confound from single-failure pools (gpt5_only_correct, mini_only_correct)
# where one model was originally correct.
both_wrong = analysis_df[analysis_df['pool'] == 'both_wrong']
print(f"Both-wrong pool: {both_wrong['case_id'].nunique()} unique cases, {len(both_wrong)} pairs")

print(f"\n{'=' * 60}")
print("=== H2 Test: BOTH_WRONG ONLY (primary, symmetric) ===")
print(f"{'=' * 60}")
for model_name in ['gpt-5', 'gpt-5-mini']:
    m = both_wrong[both_wrong['model'] == model_name]
    correct = m[m['audit_correct'] == True]['reasoning_tokens'].dropna()
    incorrect = m[m['audit_correct'] == False]['reasoning_tokens'].dropna()

    print(f"\n{MODEL_LABELS[model_name]} (n={len(m)}):")
    print(f"  Correct:   median={correct.median():.0f}, mean={correct.mean():.0f} +/- {correct.std():.0f}, n={len(correct)}")
    print(f"  Incorrect: median={incorrect.median():.0f}, mean={incorrect.mean():.0f} +/- {incorrect.std():.0f}, n={len(incorrect)}")

    if len(correct) > 0 and len(incorrect) > 0:
        u_stat, p_value = stats.mannwhitneyu(incorrect, correct, alternative='greater')
        n1, n2 = len(incorrect), len(correct)
        r_rb = 1 - (2 * u_stat) / (n1 * n2)
        print(f"  Mann-Whitney U: U={u_stat:,.0f}, p={p_value:.4f} (one-sided: incorrect > correct)")
        print(f"  Rank-biserial r={r_rb:.3f}")
        if p_value < 0.05:
            print(f"  -> Significant: incorrect cases use MORE reasoning tokens (supports H2)")
        else:
            print(f"  -> Not significant; correct cases use slightly more tokens (refutes H2)")

# Direct cross-model comparison on same 972 both_wrong cases
print(f"\n{'=' * 60}")
print("=== Cross-model comparison on SAME both_wrong cases ===")
print(f"{'=' * 60}")
gpt5_bw = both_wrong[both_wrong['model'] == 'gpt-5'].set_index('case_id')['reasoning_tokens']
mini_bw = both_wrong[both_wrong['model'] == 'gpt-5-mini'].set_index('case_id')['reasoning_tokens']
common = gpt5_bw.index.intersection(mini_bw.index)
gpt5_vals = gpt5_bw.loc[common].dropna()
mini_vals = mini_bw.loc[common].dropna()
print(f"  Common cases: {len(common)}")
print(f"  GPT-5 mean tokens: {gpt5_vals.mean():.0f} +/- {gpt5_vals.std():.0f}")
print(f"  Mini  mean tokens: {mini_vals.mean():.0f} +/- {mini_vals.std():.0f}")
print(f"  Ratio: GPT-5 uses {(gpt5_vals.mean()/mini_vals.mean() - 1)*100:.0f}% more tokens than mini")

# Reasoning tokens by pool (case-difficulty baseline)
print(f"\n{'=' * 60}")
print("=== Reasoning Tokens by Pool (case-difficulty baseline) ===")
print(f"{'=' * 60}")
for model_name in ['gpt-5', 'gpt-5-mini']:
    print(f"\n{MODEL_LABELS[model_name]}:")
    for pool in ['both_correct', 'both_wrong', 'mini_only_correct', 'gpt5_only_correct']:
        subset = analysis_df[(analysis_df['model'] == model_name) & (analysis_df['pool'] == pool)]
        tokens = subset['reasoning_tokens'].dropna()
        if len(tokens) > 0:
            print(f"  {pool}: mean={tokens.mean():.0f} +/- {tokens.std():.0f}, median={tokens.median():.0f}, n={len(tokens)}")


# %% Notebook cell 7
# Box plot: reasoning tokens by model x correctness, BOTH_WRONG ONLY
plot_df = both_wrong[['model', 'audit_correct', 'reasoning_tokens']].copy()
plot_df['Model'] = plot_df['model'].map(MODEL_LABELS)
plot_df['Outcome'] = plot_df['audit_correct'].map({True: 'Correct', False: 'Incorrect'})
plot_df['Group'] = plot_df['Model'] + ' — ' + plot_df['Outcome']

group_order = [
    'GPT-5 — Correct', 'GPT-5 — Incorrect',
    'GPT-5 mini — Correct', 'GPT-5 mini — Incorrect',
]
color_map = {
    'GPT-5 — Correct': '#636EFA',
    'GPT-5 — Incorrect': '#AB63FA',
    'GPT-5 mini — Correct': '#EF553B',
    'GPT-5 mini — Incorrect': '#FFA15A',
}

fig_tokens = go.Figure()
for group in group_order:
    subset = plot_df[plot_df['Group'] == group]
    fig_tokens.add_trace(go.Box(
        y=subset['reasoning_tokens'],
        name=group,
        marker_color=color_map[group],
        boxmean=True,
    ))

fig_tokens.update_layout(
    template='plotly_white',
    title='Reasoning Tokens: Correct vs Incorrect (Both-Wrong Cases, n=972)',
    yaxis_title='Reasoning Tokens',
    width=900,
    height=550,
    font=dict(size=13),
    showlegend=False,
    margin=dict(t=60, b=60),
)
fig_tokens.show()

# Secondary: reasoning tokens by pool (shows case-difficulty effect)
pool_plot = analysis_df[['model', 'pool', 'reasoning_tokens']].copy()
pool_plot['Model'] = pool_plot['model'].map(MODEL_LABELS)
pool_labels_short = {
    'both_correct': 'Both Correct',
    'both_wrong': 'Both Wrong',
    'mini_only_correct': 'Mini Correct',
    'gpt5_only_correct': 'GPT-5 Correct',
}
pool_order_plot = ['both_correct', 'both_wrong', 'mini_only_correct', 'gpt5_only_correct']
pool_plot['Pool'] = pool_plot['pool'].map(pool_labels_short)

fig_pool_tokens = go.Figure()
for model_name in ['gpt-5', 'gpt-5-mini']:
    m = pool_plot[pool_plot['model'] == model_name]
    for pool in pool_order_plot:
        subset = m[m['pool'] == pool]
        fig_pool_tokens.add_trace(go.Box(
            y=subset['reasoning_tokens'],
            name=f"{MODEL_LABELS[model_name]} — {pool_labels_short[pool]}",
            marker_color=MODEL_COLORS[model_name],
            boxmean=True,
            legendgroup=model_name,
            showlegend=(pool == pool_order_plot[0]),
        ))

fig_pool_tokens.update_layout(
    template='plotly_white',
    title='Reasoning Tokens by Pool (Case Difficulty Baseline)',
    yaxis_title='Reasoning Tokens',
    width=1200,
    height=550,
    font=dict(size=12),
    margin=dict(t=60, b=80),
)
fig_pool_tokens.show()


# %% Notebook cell 8
# Reasoning token grid for tab:reasoning_tokens_grid (BOTH_WRONG only, symmetric)
print("=== Reasoning Token Grid (for LaTeX table) ===")
print("Both-wrong cases only (972 cases x 2 models = 1,944 pairs)")
print("Same case-set for both models -> apples-to-apples comparison\n")

for model_name in ['gpt-5', 'gpt-5-mini']:
    m = both_wrong[both_wrong['model'] == model_name]
    print(f"\n{MODEL_LABELS[model_name]} (n={len(m)}):")
    print(f"  {'GT':<10} {'Audit':<10} {'Mean':>6} {'SD':>6} {'n':>6} {'Correct?'}")
    print(f"  {'-' * 50}")
    for gt in ['Yes', 'No', 'Unknown']:
        for aa in ['Yes', 'No', 'Unknown']:
            cell = m[(m['gt_label'] == gt) & (m['audit_answer'] == aa)]['reasoning_tokens'].dropna()
            if len(cell) > 0:
                marker = "Y" if gt == aa else " "
                print(f"  {gt:<10} {aa:<10} {cell.mean():>6.0f} {cell.std():>6.0f} {len(cell):>6} {marker}")

# Specific stats for paper text (both_wrong)
print("\n\n=== Key Statistics for Paper Text (both_wrong only) ===")
for model_name in ['gpt-5', 'gpt-5-mini']:
    m = both_wrong[both_wrong['model'] == model_name]
    correct = m[m['audit_correct'] == True]['reasoning_tokens'].dropna()
    incorrect = m[m['audit_correct'] == False]['reasoning_tokens'].dropna()
    u_stat, p_value = stats.mannwhitneyu(incorrect, correct, alternative='greater')
    print(f"\n{MODEL_LABELS[model_name]}:")
    print(f"  correct: mean={correct.mean():.0f} +/- {correct.std():.0f} (n={len(correct)})")
    print(f"  incorrect: mean={incorrect.mean():.0f} +/- {incorrect.std():.0f} (n={len(incorrect)})")
    print(f"  U={u_stat:,}, p={p_value:.2f}")

    # GT=Unknown, definitive vs GT=Yes/No, error
    unk_gt = m[m['gt_label'] == 'Unknown']
    definitive_err = unk_gt[unk_gt['audit_answer'].isin(['Yes', 'No'])]['reasoning_tokens'].dropna()
    yesno_gt_err = m[m['gt_label'].isin(['Yes', 'No']) & (m['audit_correct'] == False)]['reasoning_tokens'].dropna()
    if len(definitive_err) > 0 and len(yesno_gt_err) > 0:
        u2, p2 = stats.mannwhitneyu(definitive_err, yesno_gt_err, alternative='two-sided')
        print(f"  GT=Unknown, definitive err: mean={definitive_err.mean():.0f} +/- {definitive_err.std():.0f} (n={len(definitive_err)})")
        print(f"  GT=Yes/No, err: mean={yesno_gt_err.mean():.0f} +/- {yesno_gt_err.std():.0f} (n={len(yesno_gt_err)})")
        print(f"  U={u2:,}, p={p2:.4f}")

    # GT=Yes correct vs GT=Yes audit=Unknown
    yes_correct = m[(m['gt_label'] == 'Yes') & (m['audit_answer'] == 'Yes')]['reasoning_tokens'].dropna()
    yes_unknown = m[(m['gt_label'] == 'Yes') & (m['audit_answer'] == 'Unknown')]['reasoning_tokens'].dropna()
    if len(yes_correct) > 0 and len(yes_unknown) > 0:
        print(f"  GT=Yes, audit=Yes: {yes_correct.mean():.0f} +/- {yes_correct.std():.0f} (n={len(yes_correct)})")
        print(f"  GT=Yes, audit=Unknown: {yes_unknown.mean():.0f} +/- {yes_unknown.std():.0f} (n={len(yes_unknown)})")


# %% Notebook cell 9
# Background knowledge: cases where doc_evidence_status == "neither"
print("=== Background Knowledge Test (H1) ===")
print(f"\nTotal cases in dual_evidence_full: {len(dual_df)}")
print(f"\ndoc_evidence_status distribution:")
print(dual_df['doc_evidence_status'].value_counts().to_string())

neither = dual_df[dual_df['doc_evidence_status'] == 'neither'].copy()
print(f"\n'neither' cases: {len(neither)} ({len(neither)/len(dual_df)*100:.1f}% of all failed cases)")

# Among 'neither' cases, what was the original prediction?
print(f"\nOriginal prediction among 'neither' cases:")
print(neither['original_pred_label'].value_counts().to_string())

# Cases where model answered Yes or No despite no document evidence
definitive_neither = neither[neither['original_pred_label'].isin(['Yes', 'No'])]
print(f"\nDefinitive (Yes/No) answers with NO document evidence: {len(definitive_neither)} "
      f"({len(definitive_neither)/len(dual_df)*100:.1f}% of all failed cases)")
print(f"  → These are strong background knowledge signals.")

# Breakdown by model
print(f"\nBy model:")
for model_name in ['gpt-5', 'gpt-5-mini']:
    m_neither = neither[neither['model'] == model_name]
    m_definitive = definitive_neither[definitive_neither['model'] == model_name]
    m_total = dual_df[dual_df['model'] == model_name]
    print(f"  {MODEL_LABELS[model_name]}: {len(m_neither)} 'neither' cases "
          f"({len(m_neither)/len(m_total)*100:.1f}%), "
          f"{len(m_definitive)} with definitive answer "
          f"({len(m_definitive)/len(m_total)*100:.1f}%)")

# Breakdown by model × GT label
print(f"\nBackground knowledge cases by GT label:")
for model_name in ['gpt-5', 'gpt-5-mini']:
    m = definitive_neither[definitive_neither['model'] == model_name]
    print(f"  {MODEL_LABELS[model_name]}: {m['gt_label'].value_counts().to_dict()}")
    print(f"    Original pred: {m['original_pred_label'].value_counts().to_dict()}")


# %% Notebook cell 10
# Figure: doc_evidence_status distribution by model
status_order = ['yes_only', 'no_only', 'both', 'neither']
status_labels = {
    'yes_only': 'Yes evidence only',
    'no_only': 'No evidence only',
    'both': 'Both sides',
    'neither': 'Neither (no evidence)',
}
status_colors = {
    'yes_only': '#2CA02C',
    'no_only': '#D62728',
    'both': '#9467BD',
    'neither': '#8C564B',
}

fig_basis = go.Figure()
for model_name in ['gpt-5', 'gpt-5-mini']:
    m = dual_df[dual_df['model'] == model_name]
    counts = m['doc_evidence_status'].value_counts()
    total = len(m)

    for status in status_order:
        n = counts.get(status, 0)
        pct = n / total * 100
        fig_basis.add_trace(go.Bar(
            name=status_labels[status],
            x=[MODEL_LABELS[model_name]],
            y=[pct],
            text=[f"{pct:.1f}%<br>(n={n})"],
            textposition='inside',
            marker_color=status_colors[status],
            legendgroup=status,
            showlegend=(model_name == 'gpt-5'),
        ))

fig_basis.update_layout(
    template='plotly_white',
    barmode='stack',
    yaxis_title='Percentage of Failed Cases (%)',
    width=700,
    height=550,
    font=dict(size=13),
    legend=dict(title='Document Evidence Status'),
    margin=dict(t=40, b=60),
)
fig_basis.show()


# %% Notebook cell 12
# Evidence verification on Prompt 1 quotes. The released data give, for each response, the number of
# quotes and the number found verbatim in the document (rule of the original analysis: lowercase,
# collapsed whitespace, substring of the document).
analysis_df["n_matched"] = analysis_df["n_quotes_in_document"]
analysis_df["n_unmatched"] = analysis_df["n_quotes"] - analysis_df["n_matched"]
verif_df = analysis_df[["n_quotes", "n_matched", "n_unmatched"]].reset_index(drop=True)

# Summary
total_quotes = verif_df['n_quotes'].sum()
total_matched = verif_df['n_matched'].sum()
total_unmatched = verif_df['n_unmatched'].sum()

print("=== Evidence Verification Summary ===")
print(f"Total evidence quotes: {total_quotes}")
print(f"  Matched in document:    {total_matched} ({total_matched/total_quotes*100:.1f}%)")
print(f"  NOT matched (potential): {total_unmatched} ({total_unmatched/total_quotes*100:.1f}%)")

# Cases where ALL quotes matched vs NONE matched
cases_with_quotes = verif_df[verif_df['n_quotes'] > 0]
n_all_matched = (cases_with_quotes['n_unmatched'] == 0).sum()
n_none_matched = (cases_with_quotes['n_matched'] == 0).sum()
print(f"\nCases with quotes: {len(cases_with_quotes)}")
print(f"  All quotes matched:  {n_all_matched} ({n_all_matched/len(cases_with_quotes)*100:.1f}%)")
print(f"  No quotes matched:   {n_none_matched} ({n_none_matched/len(cases_with_quotes)*100:.1f}%)")

# By model
print(f"\nBy model:")
for model_name in ['gpt-5', 'gpt-5-mini']:
    m = analysis_df[analysis_df['model'] == model_name]
    m_quotes = m[m['n_quotes'] > 0]
    m_all = (m_quotes['n_unmatched'] == 0).sum()
    m_none = (m_quotes['n_matched'] == 0).sum()
    print(f"  {MODEL_LABELS[model_name]}: {m_all}/{len(m_quotes)} all-matched "
          f"({m_all/len(m_quotes)*100:.1f}%), "
          f"{m_none}/{len(m_quotes)} none-matched "
          f"({m_none/len(m_quotes)*100:.1f}%)")

print(f"\nNote: Unmatched quotes may be minor paraphrasing rather than hallucination. "
      f"The 120-case manual review will verify.")


# %% Notebook cell 13
# Save all figures to paper/figs/gpt5vsgpt5mini/
FIG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rc.save_fig(fig_stability, FIG_OUTPUT_DIR / "answer_stability_by_pool.pdf", scale=2)
print(f"Saved: {FIG_OUTPUT_DIR / 'answer_stability_by_pool.pdf'}")

rc.save_fig(fig_tokens, FIG_OUTPUT_DIR / "reasoning_tokens_boxplot.pdf", scale=2)
print(f"Saved: {FIG_OUTPUT_DIR / 'reasoning_tokens_boxplot.pdf'}")

rc.save_fig(fig_pool_tokens, FIG_OUTPUT_DIR / "reasoning_tokens_by_pool.pdf", scale=2)
print(f"Saved: {FIG_OUTPUT_DIR / 'reasoning_tokens_by_pool.pdf'}")

rc.save_fig(fig_basis, FIG_OUTPUT_DIR / "doc_evidence_status.pdf", scale=2)
print(f"Saved: {FIG_OUTPUT_DIR / 'doc_evidence_status.pdf'}")
