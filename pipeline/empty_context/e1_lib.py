# ARTIFACT COPY of the script used for the paper; all lines are unchanged. This script queries online
# LLMs, needs API keys, and is not run in the artifact. File paths refer to the original project layout.
"""E1 prompt-only control: prompts, model adapters, parsers, and aggregation.

The request parameters copy the original scripts (do not edit those scripts):
  code_new/basic_llm_query/query_llm.py             (with-context conditions)
  code_new/basic_llm_query/query_llm_no_context.py  (No Context condition)
See paper/PoPETs_202702_submission/review_revision/revision_experiment_plan.md, section E1.

Differences from the original code are in response handling and transport only:
  - GPT-5 text is read with `response.output_text` (the original used `output[1].content[0].text`).
  - Gemini: google-genai 3.x sends requests to API version v1 by default, which rejects
    `thinking_config`. We set `api_version="v1beta"`, the default of the google-genai versions
    used for the original runs. Model, contents, and config are unchanged.
  - Llama 3.2 11B Vision: the original Dartmouth AI API route now fails (404), so we use the
    Dartmouth Chat API (OpenAI-compatible) with the same model and temperature 0 (host change).
  - SDK-internal retries are switched off; run_e1.py retries with back-off and logs every attempt.
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
TEMPLATE_DIR = REPO_ROOT / "data/task_info/prompt_templates/boolean_questions_3wayans"
WITH_CONTEXT_TEMPLATE = TEMPLATE_DIR / "with_context_prompt_3wayans.txt"
NO_CONTEXT_TEMPLATE = TEMPLATE_DIR / "no_context_prompt_3wayans.txt"
ADD_DEVICE_TEMPLATE = HERE / "empty_context_adding_device_template.txt"
QUESTION_LIST = REPO_ROOT / "data/task_info/boolean_question_list.txt"
DEVICE_LIST = REPO_ROOT / "data/task_info/device_list.txt"
DERIVED_ROOT = REPO_ROOT / "code_new/derived_data/revision_2026nov/e1"

DEVICE_LINE = "\nDevice: <device>{device}</device>"


# --------------------------------------------------------------------------- inputs
def read_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_questions() -> list[str]:
    # Same reading as the original scripts: [line.strip() for line in file]
    with open(QUESTION_LIST, "r", encoding="utf-8") as f:
        qs = [line.strip() for line in f]
    assert len(qs) == 115, len(qs)
    return qs


def load_devices() -> list[str]:
    with open(DEVICE_LIST, "r", encoding="utf-8") as f:
        devs = [line.strip() for line in f if line.strip()]
    assert len(devs) == 14, len(devs)
    return devs


def device_key(device: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", device.lower()).strip("_")


def build_adding_device_template() -> str:
    """With-context instructions byte for byte, then Device line, empty context, question."""
    wc = read_text(WITH_CONTEXT_TEMPLATE)
    instructions, rest = wc.split("\nContext:", 1)
    assert rest == " <context>{chunk}</context>\nQuestion: <question>{question}</question>\nAnswer (Yes/No/Unknown):", repr(rest)
    return (instructions + DEVICE_LINE
            + "\nContext: <context></context>\nQuestion: <question>{question}</question>\nAnswer (Yes/No/Unknown):")


# Conditions. Each entry: template file, render function.
CONDITIONS: dict[str, dict] = {
    # "Empty context, adding device": with-context template, Device line added, empty context.
    "empty_context_adding_device": {"template": ADD_DEVICE_TEMPLATE,
                    "render": lambda tpl, device, question: tpl.format(device=device, question=question)},
    # "Empty context, no device": the with-context template unchanged, empty context (chunk="").
    "empty_context_no_device": {"template": WITH_CONTEXT_TEMPLATE,
                             "render": lambda tpl, device, question: tpl.format(chunk="", question=question)},
    # Runner check: the original No Context template, unchanged.
    "nc_check": {"template": NO_CONTEXT_TEMPLATE,
                 "render": lambda tpl, device, question: tpl.format(device=device, question=question)},
}


def load_template(condition: str) -> str:
    tpl = read_text(CONDITIONS[condition]["template"])
    if condition == "empty_context_adding_device":
        assert tpl == build_adding_device_template(), "empty_context_adding_device_template.txt is out of date"
    return tpl


def render(condition: str, template: str, device: str, question: str) -> str:
    return CONDITIONS[condition]["render"](template, device, question)


# --------------------------------------------------------------------------- parsers
def parse_orig(text: str) -> str:
    """P-orig: the original rule (substring test in the order Yes, No, Unknown)."""
    text = text or ""
    for w in ("Yes", "No", "Unknown"):
        if w in text:
            return w
    return "Others"


def parse_strict(text: str) -> str:
    """P-strict: leading word after removing whitespace and Markdown symbols, else a unique whole word."""
    text = text or ""
    s = re.sub(r"^[\s*_#`>\"'\-]+", "", text)
    m = re.match(r"(yes|no|unknown)\b", s, re.I)
    if m:
        return m.group(1).capitalize()
    hits = {w for w in ("yes", "no", "unknown") if re.search(rf"\b{w}\b", text, re.I)}
    return hits.pop().capitalize() if len(hits) == 1 else "Others"


def aggregate_wc(yes: int, no: int, unk: int) -> str:
    """R-wc (query_llm.py): Yes if yes > no and yes >= unk; No if no > yes and no > unk; else Unknown."""
    if yes > no and yes >= unk:
        return "Yes"
    if no > yes and no > unk:
        return "No"
    return "Unknown"


def aggregate_nc(yes: int, no: int, unk: int) -> str:
    """R-nc (query_llm_no_context.py): Yes if yes >= no and yes >= unk; No if no >= yes and no >= unk."""
    if yes >= no and yes >= unk:
        return "Yes"
    if no >= yes and no >= unk:
        return "No"
    return "Unknown"


# --------------------------------------------------------------------------- errors
class FatalAPIError(RuntimeError):
    """Authentication, billing, permission, or missing-model errors: stop the run."""


class RetryableAPIError(RuntimeError):
    pass


def status_of(exc: Exception) -> int | None:
    for attr in ("status_code", "code", "status"):
        v = getattr(exc, attr, None)
        if isinstance(v, int):
            return v
    resp = getattr(exc, "response", None)
    v = getattr(resp, "status_code", None)
    return v if isinstance(v, int) else None


FATAL_STATUS = {401, 402, 403, 404}


def classify(exc: Exception) -> str:
    """Return 'fatal', 'retry', or 'fail' (record and continue without retry)."""
    if isinstance(exc, FatalAPIError):
        return "fatal"
    if isinstance(exc, RetryableAPIError):
        return "retry"
    code = status_of(exc)
    if code in FATAL_STATUS:
        return "fatal"
    if code == 429 or (code is not None and code >= 500) or code == 408:
        return "retry"
    name = type(exc).__name__.lower()
    if any(k in name for k in ("timeout", "connection", "ratelimit", "servererror", "unavailable")):
        return "retry"
    if code is None and "429" in str(exc)[:200]:
        return "retry"
    return "fail"


# --------------------------------------------------------------------------- adapters
@dataclass
class Reply:
    text: str
    returned_model: str | None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    extra: dict = field(default_factory=dict)  # finish reason, status, etc.


@dataclass
class ModelSpec:
    folder: str              # folder name used in the original results
    csv_key: str             # model key in the main CSV
    requested: str           # model name sent to the API
    host: str
    key_env: tuple[str, ...]  # environment variables for the key (first one that is set)
    request_params: dict     # documented in the manifest
    default_workers: int
    make_client: Callable[[], object]
    send: Callable[[object, str], Reply]


REQUEST_TIMEOUT = 300  # seconds
DARTMOUTH_TIMEOUT = 240  # seconds (Llama 3.1 8B; longest successful response so far: 171 s)


def _env(*names: str) -> str | None:
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    return None


def key_source(spec: ModelSpec) -> str | None:
    for n in spec.key_env:
        if os.environ.get(n):
            return n
    return None


# OpenAI ---------------------------------------------------------------
def _openai_client():
    from openai import OpenAI
    return OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), max_retries=0, timeout=REQUEST_TIMEOUT)


def send_gpt4omini(client, prompt: str) -> Reply:
    r = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    u = r.usage
    return Reply(r.choices[0].message.content or "", r.model,
                 getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None),
                 getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None),
                 {"finish_reason": r.choices[0].finish_reason})


def _send_responses(model: str):
    def send(client, prompt: str) -> Reply:
        r = client.responses.create(model=model, input=prompt)
        u = r.usage
        return Reply(r.output_text or "", r.model,
                     getattr(u, "input_tokens", None), getattr(u, "output_tokens", None),
                     getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", None),
                     {"status": r.status,
                      "incomplete_details": r.incomplete_details.model_dump() if r.incomplete_details else None})
    return send


# Gemini ---------------------------------------------------------------
def _gemini_client():
    from google import genai
    from google.genai import types
    return genai.Client(api_key=_env("GEMINI_NEW_API_KEY", "GEMINI_API_KEY"),
                        http_options=types.HttpOptions(api_version="v1beta", timeout=REQUEST_TIMEOUT * 1000))


def send_gemini25flash(client, prompt: str) -> Reply:
    from google.genai import types
    r = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0, thinking_config=types.ThinkingConfig(thinking_budget=0)),
    )
    u = r.usage_metadata
    fr = r.candidates[0].finish_reason if r.candidates else None
    return Reply(r.text or "", r.model_version,
                 getattr(u, "prompt_token_count", None), getattr(u, "candidates_token_count", None),
                 getattr(u, "thoughts_token_count", None),
                 {"finish_reason": str(fr) if fr is not None else None})


# Dartmouth --------------------------------------------------------------
def _chat_dartmouth_client():
    from langchain_dartmouth.llms import ChatDartmouth
    import httpx
    # Same constructor arguments as the original (model, temperature 0; other values are the
    # library defaults, e.g. max_tokens=512). ChatDartmouth.__init__ silently drops
    # request_timeout and max_retries, so the OpenAI client underneath has no timeout. On
    # 2026-11-08 two requests hung for 45+ minutes on a read with no timeout. We set the timeout
    # on the underlying client; run_e1.py retries timed-out requests (APITimeoutError).
    c = ChatDartmouth(model_name="llama-3-1-8b-instruct", temperature=0)
    c.root_client.timeout = httpx.Timeout(DARTMOUTH_TIMEOUT)
    c.root_client.max_retries = 0
    return c


def send_llama318b(client, prompt: str) -> Reply:
    r = client.invoke(prompt)
    md = r.response_metadata or {}
    tu = md.get("token_usage") or {}
    return Reply(r.content or "", md.get("model_name") or md.get("model"),
                 tu.get("prompt_tokens"), tu.get("completion_tokens"), None,
                 {"finish_reason": md.get("finish_reason")})


DARTMOUTH_CHAT_URL = "https://chat.dartmouth.edu/api/chat/completions"


def _dartmouth_chat_client():
    import requests
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {os.environ.get('DARTMOUTH_CHAT_API_KEY')}"
    return s


def send_llama3211b(client, prompt: str) -> Reply:
    import requests
    try:
        resp = client.post(DARTMOUTH_CHAT_URL, timeout=REQUEST_TIMEOUT, json={
            "model": "meta.llama-3.2-11b-vision-instruct",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        })
    except (requests.Timeout, requests.ConnectionError) as e:
        raise RetryableAPIError(f"{type(e).__name__}: {e}") from e
    if resp.status_code != 200:
        msg = f"HTTP {resp.status_code}: {resp.text[:300]}"
        if resp.status_code in FATAL_STATUS:
            raise FatalAPIError(msg)
        if resp.status_code == 429 or resp.status_code >= 500:
            raise RetryableAPIError(msg)
        raise RuntimeError(msg)
    j = resp.json()
    u = j.get("usage") or {}
    ch = j["choices"][0]
    return Reply(ch["message"]["content"] or "", j.get("model"),
                 u.get("prompt_tokens"), u.get("completion_tokens"), None,
                 {"finish_reason": ch.get("finish_reason")})


MODELS: dict[str, ModelSpec] = {s.folder: s for s in [
    ModelSpec("gpt-4o-mini", "gpt4omini", "gpt-4o-mini", "openai", ("OPENAI_API_KEY",),
              {"api": "chat.completions.create", "model": "gpt-4o-mini", "temperature": 0},
              14, _openai_client, send_gpt4omini),
    ModelSpec("gpt-5", "gpt5", "gpt-5", "openai", ("OPENAI_API_KEY",),
              {"api": "responses.create", "model": "gpt-5", "other": "defaults (no temperature, default reasoning effort)"},
              14, _openai_client, _send_responses("gpt-5")),
    ModelSpec("gpt-5-mini", "gpt5mini", "gpt-5-mini", "openai", ("OPENAI_API_KEY",),
              {"api": "responses.create", "model": "gpt-5-mini", "other": "defaults (no temperature, default reasoning effort)"},
              14, _openai_client, _send_responses("gpt-5-mini")),
    ModelSpec("gemini-2.5-flash", "gemini25flash", "gemini-2.5-flash", "gemini_api_v1beta",
              ("GEMINI_NEW_API_KEY", "GEMINI_API_KEY"),
              {"api": "models.generate_content", "model": "gemini-2.5-flash", "temperature": 0,
               "thinking_budget": 0, "api_version": "v1beta"},
              8, _gemini_client, send_gemini25flash),
    ModelSpec("llama_31_8b", "llama318b", "llama-3-1-8b-instruct", "dartmouth_ai_api", ("DARTMOUTH_API_KEY",),
              {"api": "langchain_dartmouth ChatDartmouth.invoke", "model_name": "llama-3-1-8b-instruct", "temperature": 0},
              4, _chat_dartmouth_client, send_llama318b),
    ModelSpec("llama_32_11b_vision", "llama3211b", "meta.llama-3.2-11b-vision-instruct", "dartmouth_chat_api",
              ("DARTMOUTH_CHAT_API_KEY",),
              {"api": "POST " + DARTMOUTH_CHAT_URL, "model": "meta.llama-3.2-11b-vision-instruct", "temperature": 0},
              4, _dartmouth_chat_client, send_llama3211b),
]}


class ThreadClients:
    """One client per worker thread (avoids sharing HTTP sessions across threads)."""

    def __init__(self, factory: Callable[[], object]):
        self.factory = factory
        self.local = threading.local()

    def get(self):
        c = getattr(self.local, "client", None)
        if c is None:
            c = self.local.client = self.factory()
        return c
