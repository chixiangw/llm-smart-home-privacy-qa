"""Quick environment check (run by test.sh): versions, data files, one result, and one figure file."""
import importlib.metadata as md
import platform
import sys

import numpy as np
import plotly.graph_objects as go

from iotqa import common as rc
from iotqa import legacy

print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
for p in ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "plotly", "kaleido"]:
    print(f"  {p:13s} {md.version(p)}")

df = rc.load_cases()
n_resp = len(rc.load_llm_responses())
print(f"Data: {len(df)} cases, {df.device.nunique()} devices, {df.q_idx.nunique()} questions, {n_resp} LLM answers")
assert (len(df), n_resp) == (1610, 64400), "unexpected data size"

ba = legacy.all_ba()
med = np.median([ba[legacy.wc_col("policy", m)].median() for m in rc.MODELS])
print(f"Median balanced accuracy with the privacy policy as context: {med:.3f} (paper, Section 6.2: 0.742)")
assert round(med, 3) == 0.742

out = rc.out_dir("check")
fig = go.Figure(go.Bar(x=["Policy", "Manual", "Combined", "No Context"], y=[0.742, 0.642, 0.629, 0.465]))
path = rc.save_fig(fig, out / "test_figure.pdf")
if path.suffix != ".pdf":
    sys.exit("Figure export failed: Kaleido needs Chrome or Chromium (see README, 'Set up the environment').")
print(f"Figure written: {path.relative_to(rc.REPO_ROOT)}")
print("Environment OK")
