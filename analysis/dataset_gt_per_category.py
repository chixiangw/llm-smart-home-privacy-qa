"""Appendix figure: distribution of the ground-truth labels for each EQ category."""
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
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


category_column = "question_category"

df = pd.read_csv(rc.DATA_DIR / "questions.csv").rename(columns={"category": "question_category"})
counts = df.groupby(category_column).size()

ordered_categories = df[category_column].unique()
ordered_counts = counts.reindex(ordered_categories)

# reverse the rows
# ordered_counts = ordered_counts.iloc[::-1]

list_of_eq_categories = list(ordered_counts.index)

print(list_of_eq_categories)
# len(list_of_eq_categories)



# %% Notebook cell 1
eq_category_counts = [3,5,11,2,9,9,16,8,6,6,7,2,11,1,2,1,5,1,2,5,3]

len_eq_category = len(eq_category_counts)

# print(len_eq_category)


df_source = legacy.results_table()


# df_gt_3way_manual
def get_gt_eq_distribution(col_name):

    if "3way" in col_name:
        columns = ['c1', 'c2', 'c3', 'c4', 'c5']
    elif "2way" in col_name:
        columns = ['Yes', 'No']
    else:
        print("wrong name")
        exit

    rows = list_of_eq_categories
    df_new = pd.DataFrame(index=rows, columns=columns)

    # print(df_new)

    for i in range(len_eq_category):
        previous_rows = 0
        if i>0:
            for j in range(i):
                previous_rows += eq_category_counts[j]
        
        start_row = previous_rows


        this_eq_category = list_of_eq_categories[i]
        c1_in_this_eq_category = 0
        c2_in_this_eq_category = 0
        c3_in_this_eq_category = 0
        c4_in_this_eq_category = 0
        c5_in_this_eq_category = 0

        # print(start_row)

        for k in range(eq_category_counts[i]):
            for mult in range(14):
                row_index = start_row + k + mult * 115
                value_manual = df_source.loc[row_index, "GT_3way_manual"]
                value_policy = df_source.loc[row_index, "GT_3way_policy"]
                
                if value_manual == value_policy and value_manual!=2 and value_policy!=2:
                    # c1: Both known, same answer
                    c1_in_this_eq_category += 1
                elif value_manual != value_policy and value_manual!=2 and value_policy!=2:
                    # c2: Both known, different answer
                    c2_in_this_eq_category += 1
                elif value_manual != 2 and value_policy == 2:
                    # c3: manual-based known, policy-based unknown
                    c3_in_this_eq_category += 1
                elif value_manual == 2 and value_policy != 2:
                    # c4: manual-based unknonw, policy-based known
                    c4_in_this_eq_category += 1
                elif value_manual == 2 and value_policy == 2:
                    # c5: Both unknown
                    c5_in_this_eq_category += 1

                # if k == 3:
                    # print(row_index)
        total_eq_in_this_catrgory = c1_in_this_eq_category+c2_in_this_eq_category+c3_in_this_eq_category+c4_in_this_eq_category+c5_in_this_eq_category

        df_new.loc[f'{this_eq_category}', 'c1'] = round(c1_in_this_eq_category/total_eq_in_this_catrgory, 3)
        df_new.loc[f'{this_eq_category}', 'c2'] = round(c2_in_this_eq_category/total_eq_in_this_catrgory, 3)
        df_new.loc[f'{this_eq_category}', 'c3'] = round(c3_in_this_eq_category/total_eq_in_this_catrgory, 3)
        df_new.loc[f'{this_eq_category}', 'c4'] = round(c4_in_this_eq_category/total_eq_in_this_catrgory, 3)
        df_new.loc[f'{this_eq_category}', 'c5'] = round(c5_in_this_eq_category/total_eq_in_this_catrgory, 3)

        print(f"{c1_in_this_eq_category}, {c2_in_this_eq_category}, {c3_in_this_eq_category}, {c4_in_this_eq_category}, {c5_in_this_eq_category}")

        # df_new.loc[f'EQ_type_1', 'c1'] = round(c1_in_this_eq_category/total_eq_in_this_catrgory, 1)



    # for q in range(115):
    #     c1_count, c2_count, c3_count, c4_count, c5_count = 0, 0, 0, 0, 0

    #     start_row = q

    #     for mult in range(14):  # 0 to 13
    #         row_index = start_row + mult * 115
    #         value_manual = df_source.loc[row_index, "GT_3way_manual"]
    #         value_policy = df_source.loc[row_index, "GT_3way_policy"]
            
    #         if value_manual == value_policy and value_manual!=2 and value_policy!=2:
    #             c1_count += 1
    #         elif value_manual != value_policy and value_manual!=2 and value_policy!=2:
    #             c2_count += 1
    #         elif value_manual != 2 and value_policy == 2:
    #             c3_count += 1
    #         elif value_manual == 2 and value_policy != 2:
    #             c4_count += 1
    #         elif value_manual == 2 and value_policy == 2:
    #             c5_count += 1

    #     df_new.loc[f'EQ{q+1}', 'c1'] = c1_count
    #     df_new.loc[f'EQ{q+1}', 'c2'] = c2_count
    #     df_new.loc[f'EQ{q+1}', 'c3'] = c3_count
    #     df_new.loc[f'EQ{q+1}', 'c4'] = c4_count
    #     df_new.loc[f'EQ{q+1}', 'c5'] = c5_count

    #     print(f"{c1_count}, {c2_count}, {c3_count}, {c4_count}, {c5_count}")
    #     # df_new.loc['No', f'Q{q+1}'] = no_count
        # if "3way" in col_name:
            # df_new.loc['Unknown', f'Q{q+1}'] = unknown_count
        
    return df_new



df_3way_manvspol = get_gt_eq_distribution("3way")
# df_3way_man = get_gt_eq_distribution(colname)

df_3way_manvspol.head()


# %% Notebook cell 2

df_test = df_3way_manvspol


fig = go.Figure()

category_labels = ['c1', 'c2', 'c3', 'c4', 'c5']
# c1: Both known, same answer                
# c2: Both known, different answer
# c3: manual-based known, policy-based unknown
# c4: manual-based unknonw, policy-based known                
# c5: Both unknown

# Hatches distinguish categories with similar colors.
color_map = {
    "c1": "#0072B2",  # Both known, same answer: blue (as Yes in Figure 7, Combined in Figure 9).
    "c4": "#009E73",  # Policy known, manual unknown: bluish green (as Policy in Figure 9).
    "c3": "#CC79A7",  # Manual known, policy unknown: reddish purple (as Manual in Figure 9).
    "c2": "#D55E00",  # Both known, different answer: vermillion.
    "c5": "#D9D9D9",  # Both unknown: light grey (as Unknown in Figure 7).
}

pattern_map = {
    "c1": "/",
    "c4": "\\",
    "c3": "x",
    "c2": ".",
    "c5": "",
}


rows = list_of_eq_categories
display_label_map = {"Manufacturer Contact Information": "Manufacturer Contact Info"}
display_rows = [display_label_map.get(row, row) for row in rows]
bar_width = 0.02
num_questions = 115

for category in ['c1', 'c4', 'c3', 'c2', 'c5']:

    fig.add_trace(go.Bar(
        
        x = display_rows,
        y = df_test[category],
        name=category,
        marker_color=color_map[category],
        marker_pattern_shape=pattern_map[category],
        marker_pattern_fillmode="overlay",
        marker_pattern_fgcolor="rgba(255,255,255,0.62)",
        marker_pattern_size=7,
        marker_pattern_solidity=0.18,
        # control if to show the value of bar, and the text's position
        # text = df_test[category],
        # textposition="auto",
        # color_discrete_sequence=px.colors.qualitative.G10,
        # width=[bar_width] * num_questions,
        # marker=dict(color='cyan')
    ))

# fig.data[0].name = 'Manual-based is known, policy-based is unknown'
# fig.data[1].name = 'Manual-based is unknown, policy-based is known'
# fig.data[2].name = 'Both known, but different answer'
# fig.data[3].name = 'Both known, same answer'
# fig.data[4].name = 'Both unknown'

scenario_names = {
    'c1': 'Both known, same answer',
    'c2': 'Both known, but different answer',
    'c3': 'Manual-based is known, policy-based is unknown',
    'c4': 'Manual-based is unknown, policy-based is known',
    'c5': 'Both unknown',
}
for trace in fig.data:
    trace.name = scenario_names[trace.name]


fig.update_layout(
    barmode='stack',  # Stacking mode
    # barmode = 'group',
    # title="Stacked Bar Plot of Yes, No, Unknown for Each Question",
    xaxis_title="Categories of Essential Questions",
    yaxis_title="Fraction of Each Scenario",
    legend_title="Scenarios",
    template="plotly_white",
    margin=dict(l=0, r=0, t=0, b=180),
    bargap=0.5,
    width = 1600,
    height = 700,
    font=dict(
            # family="Courier New, monospace",
            size=20,  # Set the font size here
            # color="Black"
        ),
    xaxis=dict(
        # tickangle=45,
        # dtick=2,  # Ensure x-axis ticks for each bar
        tickfont=dict(size=17),
    ),
    yaxis=dict(
        showline=True, 
        linecolor='#e8eef7',
        showgrid=True,
        ticks='outside',
        tickcolor= '#e8eef7',
        tickfont_size=16
    ),
    legend=dict(
        font=dict(size=19),
        orientation="h",
        traceorder="normal",
        # entrywidth=150,
        yanchor="bottom",
        y=1,
        xanchor="right",
        x=0.9
    )
)

fig.show()


# %% Notebook cell 3
rc.save_fig(fig, OUT / "analysis_distribution_of_gt_per_eq_category_261204_okabe.pdf", scale=2)
