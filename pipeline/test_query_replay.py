"""[ARTIFACT-DUMMY] Replay test: the paper's query code turns the recorded replies into the released answers.

For each model, with-context condition (Policy, Manual, Combined), and device, this script runs
query() and aggregate_results() from pipeline/query_llm.py, the paper's query script, with the dummy
model in replay mode: each query returns one of the three replies that the real model gave in the
paper's experiment. For all 48,300 cases, the reply counts and the final answer must equal the
released data (data/llm_responses/llm_responses.csv). The documents are not released, so a
placeholder document fills the prompt; the dummy model does not read the prompt.
The No Context run stored only the reply counts, not the reply texts, so it cannot be replayed.
Takes about one minute.
"""
import contextlib
import io
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import query_llm as q  # noqa: E402  (the paper's query script, artifact copy)
from dummy_model import MODEL_ID  # noqa: E402

released = pd.read_csv(ROOT / "data/llm_responses/llm_responses.csv", keep_default_na=False)
released = released.set_index(["model", "condition", "device_id", "eq_id"])
devices = pd.read_csv(ROOT / "data/devices.csv")["device_id"].tolist()
template = str(ROOT / "data/prompts/with_context_prompt_3wayans.txt")
questions = str(ROOT / "data/questions.txt")
placeholder = str(ROOT / "pipeline/demo/document_not_included.md")

checked, different = 0, []
for model_name, model_id in MODEL_ID.items():
    for condition in ("policy", "manual", "combined"):
        os.environ["IOTQA_DUMMY_CONDITION"] = condition
        with contextlib.redirect_stdout(io.StringIO()):  # the query script prints its progress
            data = q.query(model_name, devices, template, questions, placeholder, "wholedoc", 0, 3, "3way")
            data = q.aggregate_results(data, "3way")
        for device in devices:
            for key, v in data["devices"][device].items():
                st = v["result"]["statistics"]
                r = released.loc[(model_id, condition, device, int(key.replace("question", "")))]
                counts = (st["Yes"], st["No"], st["Unknown"], st["Others"])
                checked += 1
                if st["aggregated_result"] != r["answer"] or counts != (r["n_yes"], r["n_no"], r["n_unknown"], r["n_other"]):
                    different.append((model_id, condition, device, key))
    print(f"{model_name:24s} done")

print(f"\nReplay test: {checked} cases; {len(different)} differ from the released answers {different[:5]}")
sys.exit(1 if different or checked != 48300 else 0)
