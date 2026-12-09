"""[ARTIFACT-DUMMY] Dummy model: a stand-in for the online LLMs, used only in the artifact.

The query scripts (query_llm.py, query_llm_no_context.py) are the scripts used for the paper. In the
artifact copies, the lines that call the online LLMs are commented out ([ARTIFACT-OFF]) and the
scripts ask this dummy model instead ([ARTIFACT-DUMMY]). The dummy model makes no network call and
does not read the prompt. It answers in one of two modes, set by an environment variable:

  IOTQA_DUMMY_REPLIES=<file.json>   Demo mode: replies written in advance for each question key,
                                    e.g. {"question1": ["Yes", "Yes", "Yes"], ...}.
  IOTQA_DUMMY_CONDITION=<condition> Replay mode: the three replies that the real model gave for a
                                    real device in the paper's experiment (policy, manual, or
                                    combined), from data/llm_responses/llm_responses.csv.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

RESPONSES = Path(__file__).resolve().parents[1] / "data" / "llm_responses" / "llm_responses.csv"
# Model names used by the query scripts -> model IDs in the released data (data/models.csv).
MODEL_ID = {"claude-3-haiku-20240307": "claude3haiku", "deepseek-chat": "deepseekv3",
            "gemini-2.0-flash": "gemini2flash", "gemini-2.5-flash": "gemini25flash",
            "gpt-4o-mini": "gpt4omini", "gpt-5": "gpt5", "gpt-5-mini": "gpt5mini",
            "llama-4-maverick": "llama4maverick", "llama_31_8b": "llama318b",
            "llama_32_11b_vision": "llama3211b"}


@lru_cache(maxsize=None)
def _recorded(model_id: str, condition: str) -> dict:
    """(device ID, question key) -> the three recorded replies."""
    import pandas as pd
    r = pd.read_csv(RESPONSES, keep_default_na=False)
    r = r[(r["model"] == model_id) & (r["condition"] == condition)]
    return {(d, f"question{e}"): json.loads(x) for d, e, x in zip(r["device_id"], r["eq_id"], r["responses"])}


class DummyModel:
    def __init__(self, model_name):
        self.model_name = model_name
        if os.environ.get("IOTQA_DUMMY_REPLIES"):
            self.replies = json.loads(Path(os.environ["IOTQA_DUMMY_REPLIES"]).read_text(encoding="utf-8"))
            self.mode = "demo"
        elif os.environ.get("IOTQA_DUMMY_CONDITION"):
            self.replies = _recorded(MODEL_ID[model_name], os.environ["IOTQA_DUMMY_CONDITION"])
            self.mode = "replay"
        else:
            raise SystemExit("Dummy model: set IOTQA_DUMMY_REPLIES (demo) or IOTQA_DUMMY_CONDITION (replay).")

    def respond(self, device, question, i):
        """Reply number i (0, 1, 2) to one question about one device."""
        key = question if self.mode == "demo" else (device, question)
        return self.replies[key][i]
