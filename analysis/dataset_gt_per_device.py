"""Appendix figure: distribution of the Combined ground-truth labels for each device.

Generated from the cells [0, 1, 2, 3] of the authors' notebook code/plot/code/analysis_gt_per_device.ipynb; the cell code is unchanged except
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
OUT = rc.out_dir("dataset")
rc.LATEX_DIR.mkdir(parents=True, exist_ok=True)


# %% Notebook cell 0
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


df_source = legacy.results_table()


# df_gt_3way_manual
def get_gt_eq_distribution(col_name):

    if "3way" in col_name:
        rows = ['Yes', 'No', 'Unknown']
    elif "2way" in col_name:
        rows = ['Yes', 'No']
    else:
        print("wrong name")
        exit

    columns = [f'Q{i+1}' for i in range(115)]
    df_new = pd.DataFrame(index=rows, columns=columns)

    for q in range(115):
        yes_count = 0
        no_count = 0
        unknown_count = 0
        start_row = q

        for mult in range(14):  # 0 to 13
            row_index = start_row + mult * 115
            value = df_source.loc[row_index, col_name]
            
            if value == 1:
                yes_count += 1
            elif value == 0:
                no_count += 1
            elif value == 2:
                unknown_count += 1

        df_new.loc['Yes', f'Q{q+1}'] = yes_count
        df_new.loc['No', f'Q{q+1}'] = no_count
        if "3way" in col_name:
            df_new.loc['Unknown', f'Q{q+1}'] = unknown_count
        
    return df_new

colname = "GT_3way_manual"

df_new = get_gt_eq_distribution(colname)

selected_gr_eq_dfs = {"GT_2way_manual":get_gt_eq_distribution("GT_2way_manual"), "GT_2way_policy":get_gt_eq_distribution("GT_2way_policy"), "GT_3way_manual":get_gt_eq_distribution("GT_3way_manual"), "GT_3way_policy":get_gt_eq_distribution("GT_3way_policy")}

selected_gr_eq_dfs["GT_3way_manual"].shape


# %% Notebook cell 1

# for start in range(0, len(df_source), 115):
#     end = start + 115
#     counts = df_source.iloc[start:end]['GT_3way_manual'].value_counts().reindex([0, 1, 2], fill_value=0)
#     print(f"Rows {df_source.iloc[start]["device"]} {start} - {end-1}: 0s = {counts[0]}, 1s = {counts[1]}, 2s = {counts[2]}")
# print()
# for start in range(0, len(df_source), 115):
#     end = start + 115
#     counts = df_source.iloc[start:end]['GT_3way_policy'].value_counts().reindex([0, 1, 2], fill_value=0)
#     print(f"Rows {df_source.iloc[start]["device"]} {start} - {end-1}: 0s = {counts[0]}, 1s = {counts[1]}, 2s = {counts[2]}")
# print()

chunk_data = []

for start in range(0, len(df_source), 115):
    end = start + 115
    counts = df_source.iloc[start:end]['GT_3way_combined'].value_counts().reindex([0, 1, 2], fill_value=0)

    print(f"Rows {df_source.iloc[start]["device"]} {start} - {end-1}: 0s = {counts[0]}, 1s = {counts[1]}, 2s = {counts[2]}")
    chunk_name = df_source.iloc[start]["device"]
    chunk_data.append({'device': chunk_name, '0': counts[0], '1': counts[1], '2': counts[2]})

chunk_df = pd.DataFrame(chunk_data)

chunk_df

chunk_df['device'].to_list()

device_name_list = ['Amazon Echo Dot 5th Gen', 'Apple HomePod', 'Aqara Presence Sensor FP2', 'Arlo Pro 5S', 'Blink Mini 2', 'Bose Portable Speaker', 'Denon Home 150', 'Eufy Entry Sensor', 'Eve Cam', 'Google Nest Cam', 'Kasa Dimmer', 'Tapo S500', 'Treatlife SS01S', 'Yale Assure Lock 2']

chunk_df['device'] = device_name_list

chunk_df


# %% Notebook cell 2
fig = go.Figure()


# [2026-12-04 camera-ready palette] Previous colors (Okabe-Ito blue, bluish green, grey), kept for rollback.
# To go back: uncomment these three lines and comment out the block below.
# fig.add_trace(go.Bar(x=chunk_df['device'], y=chunk_df['1'], name="Yes", marker_color = "#0072B2", marker_pattern_shape="/"))
# fig.add_trace(go.Bar(x=chunk_df['device'], y=chunk_df['0'], name="No", marker_color = "#009E73", marker_pattern_shape="\\"))
# fig.add_trace(go.Bar(x=chunk_df['device'], y=chunk_df['2'], name="Unknown", marker_color="#D9D9D9"))

# [2026-12-04 camera-ready palette]
# This figure shows the Combined ground truth, so the known labels use the Combined teal of the
# paper-wide palette (same teal as "Combined" in Figure 9, "Both known, same answer" in Figure 8,
# and the "Combined GT" box suggested for Figure 1). Unknown uses the shared neutral grey
# (same grey as "Both unknown" in Figure 8). Hatches as before; hatch style and the thin white
# gap between stacked segments match Figure 8.
# Validator (Machado 2009 simulation, OKLab x100): Yes vs No dE 20.9 (deuteranopia), 21.3 (normal vision).
# GT_LABEL_COLORS_2026DEC = {
#     "Yes": "#2E9A87",      # Combined teal
#     "No": "#17564C",       # dark teal
#     "Unknown": "#D9DDE3",  # neutral grey (unknown / no information)
# }
# GT_PATTERN_2026DEC = dict(fillmode="overlay", fgcolor="rgba(255,255,255,0.55)", size=7, solidity=0.22)
# GT_GAP_2026DEC = dict(color="white", width=0.8)
# fig.add_trace(go.Bar(x=chunk_df['device'], y=chunk_df['1'], name="Yes", marker_color=GT_LABEL_COLORS_2026DEC["Yes"],
#                      marker_pattern=dict(shape="/", **GT_PATTERN_2026DEC), marker_line=GT_GAP_2026DEC))
# fig.add_trace(go.Bar(x=chunk_df['device'], y=chunk_df['0'], name="No", marker_color=GT_LABEL_COLORS_2026DEC["No"],
#                      marker_pattern=dict(shape="\\", **GT_PATTERN_2026DEC), marker_line=GT_GAP_2026DEC))
# fig.add_trace(go.Bar(x=chunk_df['device'], y=chunk_df['2'], name="Unknown", marker_color=GT_LABEL_COLORS_2026DEC["Unknown"],
#                      marker_line=GT_GAP_2026DEC))

# [2026-12-04 round 2: Okabe-Ito, option B]
# Back to the original Okabe-Ito colors (author's choice). The only change from the paper version is that
# the hatch style is written out, so that Figures 7, 8 and 9 use exactly the same hatch:
# blue = "/", bluish green = "\\", grey = no hatch. Figure 8 uses the same color -> hatch pairs.
OKABE_HATCH = dict(fillmode="overlay", fgcolor="rgba(255,255,255,0.62)", size=7, solidity=0.18)
fig.add_trace(go.Bar(x=chunk_df['device'], y=chunk_df['1'], name="Yes", marker_color="#0072B2",
                     marker_pattern=dict(shape="/", **OKABE_HATCH)))
fig.add_trace(go.Bar(x=chunk_df['device'], y=chunk_df['0'], name="No", marker_color="#009E73",
                     marker_pattern=dict(shape="\\", **OKABE_HATCH)))
fig.add_trace(go.Bar(x=chunk_df['device'], y=chunk_df['2'], name="Unknown", marker_color="#D9D9D9"))

fig.update_layout(
    barmode='stack',
    # barmode='group',
    xaxis_title='Devices',
    yaxis_title='Count of Each Label',
    legend_title='Labels',
    height=400, width=900,
    bargap=0.6,
    showlegend=True,
    legend=dict(
        font=dict(size=15)
    ),
    template="plotly_white",
    margin=dict(l=0, r=0, t=10, b=40),
    # xaxis=dict(tickmode='array', tickvals=matrix.index.astype(str), ticktext=matrix.index.astype(str), type='llms'),
    yaxis=dict(
        # range=[0, 1]
    ),
    font=dict(
            # family="Courier New, monospace",
            size=15,
            # color="RebeccaPurple"
        ),
)

fig.update_yaxes(
    range=[0, 115], 
    tickvals=[0, 20, 40, 60, 80, 100, 115],
    showline=True, 
    linecolor='#e8eef7',
    showgrid=True,
    ticks='outside',
    tickcolor= '#e8eef7',
    #  title='Average Balanced Accuracy'
    tickfont_size=15, 
    # tickfont_color="black"
)


fig.update_xaxes(
    # range=[0, 115], 
    # tickvals=[0, 20, 40, 60, 80, 100, 115],
    showline=True, 
    linecolor='#e8eef7',
    showgrid=False,
    ticks='outside',
    tickcolor= '#e8eef7',
    #  title='Average Balanced Accuracy'
    tickfont_size=15, 
    # tickfont_color="black"
)

fig.show()


# %% Notebook cell 3
# rc.save_fig(fig, OUT / "analysis_gt_per_device_260806.pdf", scale=2)  # previous palette (file in the paper before 2026-12-04)
# rc.save_fig(fig, OUT / "analysis_gt_per_device_261204.pdf", scale=2)  # [2026-12-04 camera-ready palette] first proposal
rc.save_fig(fig, OUT / "analysis_gt_per_device_261204_okabe.pdf", scale=2)  # [2026-12-04 round 2: Okabe-Ito, option B]
