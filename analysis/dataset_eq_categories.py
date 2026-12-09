"""Appendix figure: number of Essential Questions in each category.

Generated from the cells [0, 1] of the authors' notebook code_new/plot/code/analysis_eq_categories.ipynb; the cell code is unchanged except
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
import plotly.express as px

category_column = "question_category"

df = pd.read_csv(rc.DATA_DIR / "questions.csv").rename(columns={"category": "question_category"})
counts = df.groupby(category_column).size()

ordered_categories = df[category_column].unique()
ordered_counts = counts.reindex(ordered_categories)

ordered_counts = ordered_counts.iloc[::-1]

print(ordered_counts)


# %% Notebook cell 1
# ordered_counts.columns = ["question_category", "value"]

import plotly


fig = px.bar(ordered_counts,
             y=ordered_counts.index,
             x=ordered_counts.values,
             orientation='h')
            #  color_discrete_sequence=px.colors.qualitative.Safe)

# fig.update_traces(marker_color="#3a5a40")
fig.update_traces(marker_color="#415a77")
# fig.update_traces(marker_color=plotly.colors.qualitative.Plotly)




fig.update_layout(
    # xaxis=dict(
    #     title=dict(
    #         text="Number of Essential Questions in Each Category",
    #         font=dict(size=18),
    #         standoff=20
    #     )
    # ),
    xaxis_title="Number of EQs in Each Category", 
    yaxis_title="Category of Essential Questions",
    template="plotly_white",
    # template="simple_white",
    margin=dict(l=0, r=0, t=0, b=10),
    width = 820, height = 600,
    bargap=0.5,
    font=dict(
        # family="Source Sans Pro, sans-serif",
        # family="SF Pro Text, sans-serif",
        size=18,  # Set the font size here
        # color="RebeccaPurple"
        color="Black"  # Set the font color here
    )
)
# fig.update_layout(automargin=True)


fig.update_xaxes(
    showline=True, 
    linecolor='#e8eef7',
    showgrid=True,
    ticks='outside',
    tickcolor= '#e8eef7',
    # tickvals=[0, 20, 40, 60, 80, 100, 115],
    # title='', 
    tickvals=[0, 5, 10, 16],
    # ticktext=["<b>Cat</b><br>n = 15", "<b>Dog</b><br>n = 15",
                # "<b>Cat</b><br>n = 15", "<b>Dog</b><br>n = 15",
                # "<b>Cat</b><br>n = 15", "<b>Dog</b><br>n = 15"],
    tickfont_size=17, 
    linewidth=1,
) 

fig.update_yaxes(
    showline=True, 
    linecolor='#e8eef7',
    showgrid=False,
    ticks='outside',
    tickcolor= '#e8eef7',
    # linewidth=0.5, 
    # title='<b>Percent</b>', titlefont=dict(size=24), title_standoff=30,
    # dtick=2,
    # ticklen=10,
    tickfont=dict(size=19),
    # range=[0,20]
)


fig.show()

rc.save_fig(fig, OUT / "analysis_eq_categories.pdf", scale=2)

# plotly.io.write_image(fig, "../figures/analysis_eq_categories_plotlyio.pdf", "pdf", width=800, height=600)
