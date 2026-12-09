"""Figure 3 (balanced accuracy per LLM and context condition) and the appendix table of the values.

Generated from the cells [2, 3, 6] of the authors' notebook overall_eval/all_eqs_boxplot.ipynb; the cell code is unchanged except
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


# %% Notebook cell 2
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ---------------------------------------------------------------------------------------------
# Shared config for the restyled variants. Nothing above this cell is touched.
# Same source columns and same .iloc[0:14] device rows as the original figure, so every box
# summarizes exactly the same 14 numbers.
# ---------------------------------------------------------------------------------------------

df_all_ba = legacy.all_ba()

# Left-to-right order of the boxes. The legend is vertical and uses legend traceorder "normal",
# so entries read top-to-bottom in this same order.
llms_style = [
    ('Llama 3.1 8b', 'llama318b'),
    ('Llama 3.2 11b', 'llama3211b'),
    ('Llama 4 Maverick', 'llama4maverick'),
    ('Gemini 2.0 Flash', 'gemini2flash'),
    ('Gemini 2.5 Flash', 'gemini25flash'),
    ('Claude 3 Haiku', 'claude3haiku'),
    ('DeepSeek V3', 'deepseekv3'),
    ('GPT-4o mini', 'gpt4omini'),
    ('GPT-5 mini', 'gpt5mini'),
    ('GPT-5', 'gpt5'),
]

CONDITION_COLS = [
    ('Policy', 'policies_3way_wholedoc_temp0_{m}'),
    ('Manual', 'manuals_3way_wholedoc_temp0_{m}'),
    ('Combined', 'combined_3way_wholedoc_temp0_{m}'),
    ('No Context', '{m}_3way_nocontext_new'),
]
CONDITIONS = [c for c, _ in CONDITION_COLS]

# --- Palettes ---------------------------------------------------------------------------------
# Pick one by changing the STYLE assignment at the bottom of this block.
# Entries are (fill, outline, hatch). Nothing in the notebook reads the hatch now that the
# patterned variant has been removed; it is kept so the palettes stay drop-in compatible if
# that variant comes back, and it is identical across all three palettes.
#
# Separation was measured by simulating protanopia and deuteranopia (Machado et al. 2009,
# severity 1.0) and taking CIE Lab distances over all 45 pairs under normal vision and both
# deficiencies:
#
#                              Okabe-Ito    matte   Tol muted   Tol canonical
#   worst ADJACENT pair             16.5     20.4        16.5            26.9
#   worst pair anywhere             16.5     13.8        15.8            15.8
#   min greyscale gap              0.003    0.039       0.015           0.020
#
# Adjacent boxes are the ones actually compared by eye, so that row matters most. Note what
# vendor grouping costs: the same Tol colours drop from 26.9 to 16.5 once same-vendor models are
# forced to be both adjacent and similar in hue. That is inherent to grouping, not to Tol.

# Saturated Okabe-Ito. One hue per model family, lightness ramp inside the family.
#                      fill       outline    hatch
PALETTE_OKABE = {
    'Llama 3.1 8b':     ('#9ED2F0', '#2E6E92', ''),
    'Llama 3.2 11b':    ('#56B4E9', '#1B6E9C', '/'),
    'Llama 4 Maverick': ('#0072B2', '#00466E', '\\'),
    'Gemini 2.0 Flash': ('#F2C75C', '#A87C10', ''),
    'Gemini 2.5 Flash': ('#E69F00', '#8F6400', '/'),
    'Claude 3 Haiku':   ('#D55E00', '#8A3D00', '\\'),
    'DeepSeek V3':      ('#CC79A7', '#8C4A72', '.'),
    'GPT-4o mini':      ('#8FDCC4', '#2E8A72', ''),
    'GPT-5 mini':       ('#009E73', '#00614A', '/'),
    'GPT-5':            ('#00614A', '#00301F', '\\'),
}

# Matte. Same family structure as Okabe-Ito, but the hues are desaturated and each colour is
# placed at a deliberate greyscale luminance instead of wherever desaturation happened to land
# it. Desaturating on its own costs separability, so the luminance of every box buys it back.
# DeepSeek V3 is the constrained one: it is a singleton family, and under red-green deficiency
# any mauve or rose collapses onto the muted blues of the Llama family. It is therefore an
# indigo (hue 255) rather than a desaturated pink, the only hue left that survives. A neutral
# taupe was also tried and rejected: it lands on top of the CVD-greyed teals (dE 1.3).
#                      fill       outline    hatch
PALETTE_MATTE = {
    'Llama 3.1 8b':     ('#B9C9DB', '#264569', ''),    # pale slate blue,  grey 0.78
    'Llama 3.2 11b':    ('#7092B8', '#1A324C', '/'),   # steel blue,       grey 0.56
    'Llama 4 Maverick': ('#365885', '#0D1E34', '\\'),  # deep slate blue,  grey 0.34
    'Gemini 2.0 Flash': ('#E1D5B6', '#584615', ''),    # pale sand,        grey 0.84
    'Gemini 2.5 Flash': ('#BB9A57', '#443311', '/'),   # muted ochre,      grey 0.62
    'Claude 3 Haiku':   ('#9C5A3D', '#3C1C0D', '\\'),  # terracotta,       grey 0.42
    'DeepSeek V3':      ('#7C6AB5', '#2C1D57', '.'),   # muted indigo,     grey 0.46
    'GPT-4o mini':      ('#92C1B0', '#1D4537', ''),    # sage,             grey 0.72
    'GPT-5 mini':       ('#428C7D', '#0F312A', '/'),   # muted teal,       grey 0.50
    'GPT-5':            ('#204F46', '#071B17', '\\'),  # deep pine,        grey 0.28
}

# Paul Tol "muted" qualitative colorset, https://tol-colors.readthedocs.io/, arranged into
# vendor families like the two palettes above: one hue per vendor, lightness ramp inside it.
#
# Tol's muted scheme cannot do this on its own. It has no three blues and no three greens, so
# two slots are filled from outside it:
#   Llama 3.2 11b  #4477AA  blue from Tol's *bright* scheme, to sit between muted cyan and indigo
#   GPT-4o mini    #92D4C9  a tint of muted teal at greyscale luminance 0.78
# The other eight are muted as published. This also removes the 10-colour problem the canonical
# ordering had: nothing falls through to pale_grey any more.
#
# DeepSeek V3 is wine rather than purple. Purple #AA4499 keeps too much blue and lands 10.6 from
# Llama 3.2 11b under protanopia; wine measures 15.8 at its worst.
#                      fill       outline    hatch
PALETTE_TOL_MUTED = {
    'Llama 3.1 8b':     ('#88CCEE', '#0B6592', ''),    # muted cyan,     grey 0.76
    'Llama 3.2 11b':    ('#4477AA', '#19324B', '/'),   # bright blue,    grey 0.42
    'Llama 4 Maverick': ('#332288', '#130B3C', '\\'),  # muted indigo,   grey 0.21
    'Gemini 2.0 Flash': ('#DDCC77', '#796816', ''),    # muted sand,     grey 0.80
    'Gemini 2.5 Flash': ('#999933', '#434312', '/'),   # muted olive,    grey 0.58
    'Claude 3 Haiku':   ('#CC6677', '#651B28', '\\'),  # muted rose,     grey 0.52
    'DeepSeek V3':      ('#882255', '#3C0B24', '.'),   # muted wine,     grey 0.29
    'GPT-4o mini':      ('#92D4C9', '#267164', ''),    # teal tint,      grey 0.78
    'GPT-5 mini':       ('#44AA99', '#194B42', '/'),   # muted teal,     grey 0.60
    'GPT-5':            ('#117733', '#043514', '\\'),  # muted green,    grey 0.40
}

# The same colorset in Tol's canonical publication order, kept for reference. It separates far
# better (worst adjacent 26.9 vs 16.5) precisely because it ignores vendor grouping and never
# puts two related hues side by side. Not part of the comparison below; swap it in if the
# grouping turns out to matter less than the separation.
PALETTE_TOL_MUTED_CANONICAL = {
    'Llama 3.1 8b':     ('#CC6677', '#6C1D2A', ''),    # rose
    'Llama 3.2 11b':    ('#332288', '#150C41', '/'),   # indigo
    'Llama 4 Maverick': ('#DDCC77', '#817018', '\\'),  # sand
    'Gemini 2.0 Flash': ('#117733', '#043916', ''),    # green
    'Gemini 2.5 Flash': ('#88CCEE', '#0C6C9D', '/'),   # cyan
    'Claude 3 Haiku':   ('#882255', '#410C26', '\\'),  # wine
    'DeepSeek V3':      ('#44AA99', '#1B5047', '.'),   # teal
    'GPT-4o mini':      ('#999933', '#484814', ''),    # olive
    'GPT-5 mini':       ('#AA4499', '#501B47', '/'),   # purple
    'GPT-5':            ('#DDDDDD', '#636363', '\\'),  # pale_grey, Tol's bad-data colour
}

# <<< switch the active palette here >>>
STYLE = PALETTE_MATTE

# Wider and shorter than the original 1300x500, which is the point of the restyle.
FIG_WIDTH, FIG_HEIGHT = 1500, 460

Y_AXIS = dict(
    range=[0.2, 1],
    tickvals=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
    showline=True, linecolor='#e8eef7', showgrid=True,
    ticks='outside', tickcolor='#e8eef7', tickfont_size=22,
)
X_AXIS = dict(
    showline=True, linecolor='#e8eef7', showgrid=False,
    ticks='outside', tickcolor='#e8eef7', tickfont_size=22,
)
# Font sizes are kept at the original values. The canvas is 15% wider, so shrinking them here
# too would make the printed labels noticeably smaller than in the current figure.
LEGEND_RIGHT = dict(
    font=dict(size=20), orientation="v",
    yanchor="middle", y=0.5, xanchor="left", x=1.01,
    tracegroupgap=0, itemsizing='constant',
)


def llm_series(key):
    """The four 14-device arrays for one LLM, in CONDITIONS order."""
    return [df_all_ba[tmpl.format(m=key)].iloc[0:14].astype(float).to_numpy()
            for _, tmpl in CONDITION_COLS]


# ---------------------------------------------------------------------------------------------
# Variant A: native go.Box, colour only. Legend moved from the top to the right.
# ---------------------------------------------------------------------------------------------

fig_a = go.Figure()
x_cat = sum(([c] * 14 for c in CONDITIONS), [])

for name, key in llms_style:
    fill, edge, _ = STYLE[name]
    fig_a.add_trace(go.Box(
        y=np.concatenate(llm_series(key)),
        x=x_cat,
        name=name,
        fillcolor=fill,
        line=dict(color=edge, width=1.4),
        marker=dict(color=edge, size=4),
        showlegend=True,
        offsetgroup=name,
    ))

fig_a.update_yaxes(**Y_AXIS)
fig_a.update_xaxes(tickmode='array', tickvals=CONDITIONS, **X_AXIS)
fig_a.update_layout(
    boxmode='group',
    height=FIG_HEIGHT, width=FIG_WIDTH,
    boxgroupgap=0.18, boxgap=0.15,
    template="plotly_white",
    showlegend=True, legend_title="LLMs", legend=LEGEND_RIGHT,
    yaxis=dict(title=dict(text='Balanced Accuracy')),
    margin=dict(l=0, r=0, t=15, b=45),
    font=dict(size=21),
)

fig_a.show()


# %% Notebook cell 3
from datetime import datetime
timestamp = datetime.now().strftime("%Y%m%d%H%M")

rc.save_fig(fig_a, OUT / "figure3_context_conditions.pdf", scale=2)


# %% Notebook cell 6
import numpy as np

# Generates the LaTeX (ACM + booktabs) appendix table listing the numbers behind the box plot above.
# Leftmost column is the context document type, merged over its 11 rows (10 LLMs + Across LLMs);
# then one column per device, plus Median / Mean / SD over the 14 devices.
# Same columns and same trace order as the figure.

llms = [
    ('Llama 3.1 8b', 'llama318b'),
    ('Llama 3.2 11b', 'llama3211b'),
    ('Llama 4 Maverick', 'llama4maverick'),
    ('Gemini 2.0 Flash', 'gemini2flash'),
    ('Gemini 2.5 Flash', 'gemini25flash'),
    ('Claude 3 Haiku', 'claude3haiku'),
    ('Deepseek v3', 'deepseekv3'),
    ('GPT-4o mini', 'gpt4omini'),
    ('GPT-5 mini', 'gpt5mini'),
    ('GPT-5', 'gpt5'),
]

conditions = [
    ('Policy', 'policies_3way_wholedoc_temp0_{m}'),
    ('Manual', 'manuals_3way_wholedoc_temp0_{m}'),
    ('Combined', 'combined_3way_wholedoc_temp0_{m}'),
    ('No Context', '{m}_3way_nocontext_new'),
]

# Column headers, in the row order of all_ba.csv (= the order of Table "devicestats" in the paper).
devices = ['Amazon', 'Apple', 'Aqara', 'Arlo', 'Blink', 'Bose', 'Denon',
           'Eufy', 'Eve', 'Google', 'Kasa', 'Tapo', 'Treatlife', 'Yale']
assert len(df_all_ba['device'].iloc[0:14]) == len(devices)

fmt = lambda v: f"{v:.3f}"
nd = len(devices)
ncol = 2 + nd + 3            # Context + LLM + 14 devices + Median + Mean + SD
nrows_block = len(llms) + 1  # 10 LLM rows + the "Across LLMs" row

head = " & ".join(r"\rotatebox{90}{\textbf{" + d + r"}}" for d in devices)
head += (r" & \rotatebox{90}{\textbf{Median}} & \rotatebox{90}{\textbf{Mean}}"
         r" & \rotatebox{90}{\textbf{SD}}")

lines = [
    r"\begin{table*}[tbp]",
    r"\centering",
    r"\caption{Per-device balanced accuracy for every context document condition and LLM, "
    r"listing the individual values that the box plots in \figref{all_eqs} summarize.}",
    r"\tablabel{all_eqs_boxplot_values}",
    r"\begin{threeparttable}",
    r"\setlength{\tabcolsep}{1.2pt}",
    r"\scriptsize",
    r"\begin{tabular}{@{}l@{\hspace{6pt}}l" + "r" * nd + r"@{\hspace{5pt}}rrr@{}}",
    r"\toprule",
    r"& & \multicolumn{%d}{c}{\textbf{Device}} & \multicolumn{3}{c}{\textbf{Summary}} \\" % nd,
    r"\cmidrule(lr){3-%d} \cmidrule(l){%d-%d}" % (2 + nd, 3 + nd, ncol),
    r"\textbf{Context} & \textbf{LLM} & " + head + r" \\",
]

for cond_label, tmpl in conditions:
    lines.append(r"\midrule")
    block = []
    for i, (llm_label, key) in enumerate(llms):
        v = df_all_ba[tmpl.format(m=key)].iloc[0:14].astype(float)
        row = v.tolist() + [v.median(), v.mean(), v.std(ddof=1)]
        block.append(row)
        # \multirow vertically centers the context label over the whole block
        lead = r"\multirow{%d}{*}{\textbf{%s}}" % (nrows_block, cond_label) if i == 0 else ""
        lines.append(lead + " & " + llm_label + " & "
                     + " & ".join(fmt(x) for x in row) + r" \\")
    agg = np.median(np.array(block), axis=0)
    # rule starts at column 2 so it does not strike through the merged context cell
    lines.append(r"\cmidrule(l{0pt}r{0pt}){2-%d}" % ncol)
    lines.append(r" & \textit{Across LLMs} & "
                 + " & ".join(r"\textit{" + fmt(x) + r"}" for x in agg) + r" \\")

lines += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\begin{tablenotes}[flushleft]",
    r"\footnotesize",
    r"\item Each value is one LLM's balanced accuracy on one device over all 115 EQs under one "
    r"context document condition. Devices are abbreviated by brand and appear in the order of "
    r"\tabref{devicestats}. \textit{Median}, \textit{Mean}, and \textit{SD} are taken over the 14 "
    r"devices of the same row, so every row fully determines the corresponding box in "
    r"\figref{all_eqs}.",
    r"\item \textit{Across LLMs} rows give the column-wise median over the 10 LLMs; the "
    r"\textit{Median} entry of each such row is the condition median reported in \secref{eva_overall}.",
    r"\end{tablenotes}",
    r"\end{threeparttable}",
    r"\end{table*}",
]

latex_table = "\n".join(lines)
print(latex_table)
(rc.LATEX_DIR / "all_eqs_boxplot_values.tex").write_text(latex_table)
