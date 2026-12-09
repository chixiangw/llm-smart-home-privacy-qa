# ARTIFACT COPY of the script used for the paper; all lines are unchanged. This script queries online
# LLMs, needs API keys, and is not run in the artifact. File paths refer to the original project layout.
"""
Follow-up Evidence Audit: GPT-5 vs GPT-5 mini

Part 3 of the Failure Analysis (Section 7.5).
Three-prompt design testing two hypotheses:

  Prompt 1 (Single Audit): Fresh answer + evidence + reasoning.
    → Hypothesis 2 (over-reasoning): correlate reasoning_tokens with errors.
  Prompt 2 (Evidence for Yes): Search for evidence supporting "Yes".
  Prompt 3 (Evidence for No): Search for evidence supporting "No".
    → Hypothesis 1 (background knowledge): if neither prompt finds evidence,
      a definitive answer must come from pre-trained knowledge.

Supports two scopes:
  - Failed cases only (original): 1,764 cases, failing model(s) only.
  - Expanded (--include-correct --all-models): All 4,830 cases, both models.
    Prompt 1 runs on all cases; Prompts 2&3 only on failed cases.

Usage:
    # Original: Run on failed cases, failing models only
    python step2_followup_evidence_audit.py --repo-root /path/to/repo --run-full-audit

    # Expanded: All cases, both models, parallel execution
    python step2_followup_evidence_audit.py --repo-root /path/to/repo \\
        --run-full-audit --include-correct --all-models \\
        --case-id-range 0 402 --output-suffix g01 --prompt-types single

    # Merge parallel outputs into main CSVs
    python step2_followup_evidence_audit.py --repo-root /path/to/repo --merge-outputs

    # Generate analysis-ready CSVs from raw results
    python step2_followup_evidence_audit.py --repo-root /path/to/repo --generate-outputs

    # Select 120-case manual labeling subsample
    python step2_followup_evidence_audit.py --repo-root /path/to/repo --select-manual-sample
"""

import argparse
import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COMPLETE_CSV_PATH = Path(
    "data/results/combined_gt_llm_nov122025/"
    "combined_all_gt_llm_nov122025_complete_useful.csv"
)

DOC_TYPES = ["manual", "policy", "combined"]

DOC_TYPE_DIR_MAP = {
    "manual": "manuals",
    "policy": "policies",
    "combined": "combined",
}

CONTEXT_CONFIGS = {
    "manual": {
        "gt": "GT_3way_manual",
        "gpt5": "manuals_3way_wholedoc_temp0_gpt5",
        "gpt5mini": "manuals_3way_wholedoc_temp0_gpt5mini",
    },
    "policy": {
        "gt": "GT_3way_policy",
        "gpt5": "policies_3way_wholedoc_temp0_gpt5",
        "gpt5mini": "policies_3way_wholedoc_temp0_gpt5mini",
    },
    "combined": {
        "gt": "GT_3way_combined",
        "gpt5": "combined_3way_wholedoc_temp0_gpt5",
        "gpt5mini": "combined_3way_wholedoc_temp0_gpt5mini",
    },
}

LABEL_MAP = {0: "No", 1: "Yes", 2: "Unknown"}

DEVICE_CONTEXT_MAP = {
    "amazon": {
        "manual": "speaker_amazon_echodotgen5_manual.md",
        "policy": "amazon_policy.md",
        "combined": "speaker_amazon_combined.md",
    },
    "apple": {
        "manual": "speaker_apple_homepod_manual.md",
        "policy": "apple_policy.md",
        "combined": "speaker_apple_combined.md",
    },
    "aqara": {
        "manual": "detector_aqara_fp2_manual.md",
        "policy": "aqara_policy.md",
        "combined": "detector_aqara_combined.md",
    },
    "arlo": {
        "manual": "camera_arlo_pro5s_manual.md",
        "policy": "arlo_policy.md",
        "combined": "camera_arlo_combined.md",
    },
    "blink": {
        "manual": "camera_blink_mini2_manual.md",
        "policy": "blink_policy.md",
        "combined": "camera_blink_combined.md",
    },
    "bose": {
        "manual": "speaker_bose_portablespeaker_manual.md",
        "policy": "bose_policy.md",
        "combined": "speaker_bose_combined.md",
    },
    "denon": {
        "manual": "speaker_denon_home150_manual.md",
        "policy": "denon_policy.md",
        "combined": "speaker_denon_combined.md",
    },
    "eufy": {
        "manual": "windowdoor_eufy_entrysensor_manual.md",
        "policy": "eufy_policy.md",
        "combined": "windowdoor_eufy_combined.md",
    },
    "eve": {
        "manual": "camera_eve_evecam_manual.md",
        "policy": "eve_policy.md",
        "combined": "camera_eve_combined.md",
    },
    "google": {
        "manual": "camera_google_nestcam_manual.md",
        "policy": "google_policy.md",
        "combined": "camera_google_combined.md",
    },
    "kasa": {
        "manual": "switch_kasa_dimmer_manual.md",
        "policy": "kasa_policy.md",
        "combined": "switch_kasa_combined.md",
    },
    "tapo": {
        "manual": "switch_tapo_s500_manual.md",
        "policy": "tapo_policy.md",
        "combined": "switch_tapo_combined.md",
    },
    "treatlife": {
        "manual": "switch_treatlife_ss01s_manual.md",
        "policy": "treatlife_policy.md",
        "combined": "switch_treatlife_combined.md",
    },
    "yale": {
        "manual": "lock_yale_assurelock2_manual.md",
        "policy": "yale_policy.md",
        "combined": "lock_yale_combined.md",
    },
}

MODELS = ["gpt-5", "gpt-5-mini"]

PROMPT_TYPES = ["single", "evidence_yes", "evidence_no"]

RANDOM_SEED = 42
CASES_PER_POOL = 40  # for manual labeling subsample

# Retry settings
MAX_RETRIES = 3
RETRY_DELAYS = [2, 4, 8]  # seconds

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SINGLE_AUDIT_PROMPT = """\
You are an expert assistant specialized in privacy and security analysis \
for smart home devices. Your task is to analyze the provided context and \
answer the following question as 'Yes', 'No', or 'Unknown', with \
supporting evidence.

Instructions:
1. Answer 'Yes' if the context explicitly confirms the question or \
clearly implies a positive answer.
2. Answer 'No' if the context explicitly contradicts the question or \
clearly implies a negative answer.
3. Answer 'Unknown' if the context does not provide sufficient \
information to determine a clear answer.
4. Base your response solely on the provided context. Do not rely on \
external knowledge or assumptions.
5. Only consider features and capabilities native to the device itself. \
Do NOT consider features enabled by additional accessories, add-ons, \
or compatible devices.
6. Make logical inferences strictly when the context provides enough \
information to support a definitive conclusion.

Context: <context>{context}</context>

Question: <question>{question}</question>

Provide your response in JSON format:
{{
  "evidence_quotes": ["1-3 verbatim quotes from the context (each 1-3 \
sentences) most relevant to this question, or empty list if none found"],
  "answer": "Yes|No|Unknown",
  "reasoning": "1-3 sentence explanation of how you reached your answer \
based on the evidence"
}}"""

EVIDENCE_YES_PROMPT = """\
You are an expert assistant specialized in privacy and security analysis \
for smart home devices. Your task is to analyze the provided context and \
search for evidence that could support answering 'Yes' to the question \
below.

Instructions:
1. Only use evidence from the provided context. Do not rely on external \
knowledge or assumptions.
2. Only consider features and capabilities native to the device itself. \
Do NOT consider features enabled by additional accessories, add-ons, \
or compatible devices.
3. Report verbatim quotes exactly as they appear in the context.

Context: <context>{context}</context>

Question: <question>{question}</question>

Provide your response in JSON format:
{{
  "evidence_for_yes": ["1-3 verbatim quotes (each 1-3 sentences) from \
the context that support a 'Yes' answer, or empty list if no \
supporting evidence exists"],
  "has_evidence": true or false
}}"""

EVIDENCE_NO_PROMPT = """\
You are an expert assistant specialized in privacy and security analysis \
for smart home devices. Your task is to analyze the provided context and \
search for evidence that could support answering 'No' to the question \
below.

Instructions:
1. Only use evidence from the provided context. Do not rely on external \
knowledge or assumptions.
2. Only consider features and capabilities native to the device itself. \
Do NOT consider features enabled by additional accessories, add-ons, \
or compatible devices.
3. Report verbatim quotes exactly as they appear in the context.

Context: <context>{context}</context>

Question: <question>{question}</question>

Provide your response in JSON format:
{{
  "evidence_for_no": ["1-3 verbatim quotes (each 1-3 sentences) from \
the context that support a 'No' answer, or empty list if no \
supporting evidence exists"],
  "has_evidence": true or false
}}"""

PROMPT_TEMPLATES = {
    "single": SINGLE_AUDIT_PROMPT,
    "evidence_yes": EVIDENCE_YES_PROMPT,
    "evidence_no": EVIDENCE_NO_PROMPT,
}

# ---------------------------------------------------------------------------
# Data loading and case building
# ---------------------------------------------------------------------------


def load_data(repo_root: Path) -> pd.DataFrame:
    return pd.read_csv(repo_root / COMPLETE_CSV_PATH)


def build_all_cases(df: pd.DataFrame) -> pd.DataFrame:
    """Expand each row x doc_type; label error pool and which models failed."""
    frames = []
    for dt in DOC_TYPES:
        cfg = CONTEXT_CONFIGS[dt]
        sub = df[
            ["device", "EQ", "question_category", cfg["gt"], cfg["gpt5"], cfg["gpt5mini"]]
        ].dropna().copy()
        sub = sub.rename(columns={
            cfg["gt"]: "gt",
            cfg["gpt5"]: "gpt5_pred",
            cfg["gpt5mini"]: "gpt5mini_pred",
        })
        sub["doc_type"] = dt
        sub["gt_label"] = sub["gt"].map(LABEL_MAP)
        sub["gpt5_label"] = sub["gpt5_pred"].map(LABEL_MAP)
        sub["gpt5mini_label"] = sub["gpt5mini_pred"].map(LABEL_MAP)
        sub["gpt5_correct"] = sub["gpt5_pred"] == sub["gt"]
        sub["gpt5mini_correct"] = sub["gpt5mini_pred"] == sub["gt"]

        sub["pool"] = "both_correct"
        sub.loc[sub["gpt5_correct"] & ~sub["gpt5mini_correct"], "pool"] = "gpt5_only_correct"
        sub.loc[~sub["gpt5_correct"] & sub["gpt5mini_correct"], "pool"] = "mini_only_correct"
        sub.loc[~sub["gpt5_correct"] & ~sub["gpt5mini_correct"], "pool"] = "both_wrong"

        sub["source_row_id"] = sub.index
        frames.append(sub)

    all_cases = pd.concat(frames, ignore_index=True)
    all_cases["case_id"] = range(len(all_cases))
    return all_cases


def get_failed_cases(all_cases: pd.DataFrame) -> pd.DataFrame:
    """Return only cases where at least one model failed."""
    return all_cases[all_cases["pool"] != "both_correct"].copy()


def get_models_to_query(pool: str) -> list[str]:
    """Which model(s) to audit for a given pool."""
    if pool == "both_wrong":
        return ["gpt-5", "gpt-5-mini"]
    elif pool == "mini_only_correct":
        # GPT-5 failed
        return ["gpt-5"]
    elif pool == "gpt5_only_correct":
        # Mini failed
        return ["gpt-5-mini"]
    return []


# ---------------------------------------------------------------------------
# API calls
# ---------------------------------------------------------------------------


def get_context_text(repo_root: Path, device: str, doc_type: str) -> str:
    dev_key = device.strip().lower()
    filename = DEVICE_CONTEXT_MAP[dev_key][doc_type]
    doc_dir = DOC_TYPE_DIR_MAP[doc_type]
    path = repo_root / "data" / "knowledge_base" / "processed" / doc_dir / filename
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def build_prompt(prompt_type: str, question: str, context_text: str) -> str:
    template = PROMPT_TEMPLATES[prompt_type]
    return template.format(context=context_text, question=question)


def parse_json_response(raw_text: str) -> dict:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return {}


def normalize_answer(raw: str | None) -> str:
    if raw is None:
        return "Unknown"
    text = str(raw).strip().lower()
    if "unknown" in text:
        return "Unknown"
    if re.search(r"\byes\b", text):
        return "Yes"
    if re.search(r"\bno\b", text):
        return "No"
    return "Unknown"


def call_api(client, model: str, prompt: str, timeout_sec: float) -> dict:
    """Single API call with JSON mode. Returns parsed fields + raw response."""
    resp = client.with_options(timeout=timeout_sec).responses.create(
        model=model,
        input=prompt,
        text={"format": {"type": "json_object"}},
    )

    raw_text = getattr(resp, "output_text", None)
    if not raw_text:
        raw_text = str(resp)

    parsed = parse_json_response(raw_text)

    # Extract usage / reasoning tokens
    usage = getattr(resp, "usage", None)
    input_tokens = None
    output_tokens = None
    reasoning_tokens = None

    if usage:
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        output_details = getattr(usage, "output_tokens_details", None)
        if output_details:
            reasoning_tokens = getattr(output_details, "reasoning_tokens", None)

    if reasoning_tokens is None:
        log.warning(
            "reasoning_tokens is None for model=%s. "
            "The model may not support reasoning token reporting.",
            model,
        )

    # Serialize raw response for archival
    raw_json = None
    try:
        raw_json = resp.model_dump_json(indent=2)
    except Exception:
        try:
            raw_json = json.dumps(resp.__dict__, default=str, indent=2)
        except Exception:
            raw_json = raw_text

    return {
        "parsed": parsed,
        "raw_output_text": raw_text,
        "raw_response_json": raw_json,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def call_api_with_retry(
    client, model: str, prompt: str, timeout_sec: float
) -> dict:
    """Call API with exponential backoff retry on failure."""
    last_exc = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            return call_api(client, model, prompt, timeout_sec)
        except Exception as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                delay = RETRY_DELAYS[attempt]
                log.warning(
                    "API call failed (attempt %d/%d): %s. Retrying in %ds...",
                    attempt + 1, MAX_RETRIES + 1, exc, delay,
                )
                time.sleep(delay)
            else:
                log.error(
                    "API call failed after %d attempts: %s",
                    MAX_RETRIES + 1, exc,
                )
    raise last_exc


# ---------------------------------------------------------------------------
# Result extraction per prompt type
# ---------------------------------------------------------------------------


def extract_single_result(parsed: dict) -> dict:
    return {
        "audit_answer": normalize_answer(parsed.get("answer")),
        "evidence_quotes": json.dumps(
            parsed.get("evidence_quotes", []), ensure_ascii=False
        ),
        "reasoning": parsed.get("reasoning", ""),
    }


def extract_evidence_yes_result(parsed: dict) -> dict:
    return {
        "evidence_for_yes": json.dumps(
            parsed.get("evidence_for_yes", []), ensure_ascii=False
        ),
        "has_evidence_yes": bool(parsed.get("has_evidence", False)),
    }


def extract_evidence_no_result(parsed: dict) -> dict:
    return {
        "evidence_for_no": json.dumps(
            parsed.get("evidence_for_no", []), ensure_ascii=False
        ),
        "has_evidence_no": bool(parsed.get("has_evidence", False)),
    }


RESULT_EXTRACTORS = {
    "single": extract_single_result,
    "evidence_yes": extract_evidence_yes_result,
    "evidence_no": extract_evidence_no_result,
}

# Result columns per prompt type (for error rows)
RESULT_COLUMNS = {
    "single": {
        "audit_answer": None,
        "evidence_quotes": "[]",
        "reasoning": "",
    },
    "evidence_yes": {
        "evidence_for_yes": "[]",
        "has_evidence_yes": None,
    },
    "evidence_no": {
        "evidence_for_no": "[]",
        "has_evidence_no": None,
    },
}


# ---------------------------------------------------------------------------
# Main: run full audit
# ---------------------------------------------------------------------------


def run_full_audit(
    repo_root: Path,
    output_dir: Path,
    sleep_sec: float,
    timeout_sec: float,
    prompt_types: list[str] | None = None,
    include_correct: bool = False,
    all_models: bool = False,
    case_id_range: tuple[int, int] | None = None,
    output_suffix: str | None = None,
):
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    client = OpenAI(api_key=api_key)

    if prompt_types is None:
        prompt_types = PROMPT_TYPES

    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Build all cases
    log.info("Loading data...")
    df = load_data(repo_root)
    log.info("Loaded %d rows", len(df))

    all_cases = build_all_cases(df)

    # Select target cases based on flags
    if include_correct:
        target_cases = all_cases.copy()
        log.info("Including ALL cases (both correct and failed)")
    else:
        target_cases = get_failed_cases(all_cases)
        log.info("Failed cases only (original behavior)")

    # Filter to case_id range if specified
    if case_id_range is not None:
        start, end = case_id_range
        target_cases = target_cases[
            target_cases["case_id"].between(start, end)
        ].copy()
        log.info("Filtered to case_id range [%d, %d]: %d cases",
                 start, end, len(target_cases))

    # Print pool sizes
    for pool_name in ["both_correct", "both_wrong", "mini_only_correct", "gpt5_only_correct"]:
        n = (target_cases["pool"] == pool_name).sum()
        if n > 0:
            log.info("Pool '%s': %d cases", pool_name, n)
    log.info("Total target cases: %d", len(target_cases))

    # Save the failed cases list for reference (only if not using suffix/range)
    if not output_suffix and not case_id_range:
        failed_only = target_cases[target_cases["pool"] != "both_correct"]
        failed_cases_path = data_dir / "all_failed_cases.csv"
        failed_only.to_csv(failed_cases_path, index=False)
        log.info("Saved all failed cases: %s", failed_cases_path)

    # Run each prompt type and collect timing
    audit_start = time.perf_counter()
    timing_summaries = []

    for pt in prompt_types:
        log.info("=" * 60)
        log.info("Running prompt type: %s", pt)
        log.info("=" * 60)
        summary = _run_prompt_type(
            client, repo_root, target_cases, pt, data_dir,
            sleep_sec, timeout_sec,
            all_models=all_models,
            output_suffix=output_suffix,
        )
        timing_summaries.append(summary)

    total_audit_elapsed = time.perf_counter() - audit_start

    # Write timing summary to file
    suffix_tag = f"_{output_suffix}" if output_suffix else ""
    _write_timing_summary(data_dir, timing_summaries, total_audit_elapsed,
                          suffix=suffix_tag)
    log.info("Full audit complete.")


def _write_timing_summary(
    data_dir: Path,
    timing_summaries: list[dict],
    total_elapsed: float,
    suffix: str = "",
):
    """Write experiment timing summary to JSON and human-readable text."""
    summary = {
        "experiment_start": datetime.now().isoformat(timespec="seconds"),
        "total_elapsed_sec": round(total_elapsed, 2),
        "total_elapsed_min": round(total_elapsed / 60, 2),
        "total_elapsed_hours": round(total_elapsed / 3600, 2),
        "total_calls": sum(s["processed"] for s in timing_summaries),
        "total_errors": sum(s["errors"] for s in timing_summaries),
        "per_prompt_type": timing_summaries,
    }

    # Save as JSON
    json_path = data_dir / f"timing_summary{suffix}.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Save as human-readable text
    txt_path = data_dir / f"timing_summary{suffix}.txt"
    lines = [
        "Evidence Audit — Timing Summary",
        "=" * 50,
        f"Completed: {summary['experiment_start']}",
        f"Total time: {summary['total_elapsed_min']:.1f} min ({summary['total_elapsed_hours']:.2f} hours)",
        f"Total API calls: {summary['total_calls']}",
        f"Total errors: {summary['total_errors']}",
        "",
    ]
    for s in timing_summaries:
        lines.extend([
            f"--- {s['prompt_type']} ---",
            f"  Processed this run: {s['processed']}",
            f"  Skipped (resumed): {s['skipped_existing']}",
            f"  Total rows in CSV: {s['total_rows']}",
            f"  Errors: {s['errors']}",
            f"  Time: {s['elapsed_min']:.1f} min",
            f"  Avg per call: {s['avg_sec_per_call']:.1f}s",
            "",
        ])
    with open(txt_path, "w") as f:
        f.write("\n".join(lines))

    log.info("Timing summary saved: %s, %s", json_path, txt_path)


def _run_prompt_type(
    client,
    repo_root: Path,
    target_cases: pd.DataFrame,
    prompt_type: str,
    data_dir: Path,
    sleep_sec: float,
    timeout_sec: float,
    all_models: bool = False,
    output_suffix: str | None = None,
):
    """Run one prompt type across target cases."""
    # Determine output file path
    if output_suffix:
        results_path = data_dir / f"audit_results_{prompt_type}_{output_suffix}.csv"
    else:
        results_path = data_dir / f"audit_results_{prompt_type}.csv"
    raw_json_dir = data_dir / "raw_responses" / prompt_type
    raw_json_dir.mkdir(parents=True, exist_ok=True)

    # Resume support: load existing results from BOTH main file and suffixed file
    existing_keys: set[tuple] = set()
    rows: list[dict] = []

    # Load suffixed output file (our own output)
    if results_path.exists() and results_path.stat().st_size > 0:
        existing_df = pd.read_csv(results_path)
        rows = existing_df.to_dict(orient="records")
        if {"case_id", "model"}.issubset(existing_df.columns):
            existing_keys.update(
                zip(
                    existing_df["case_id"].astype(int),
                    existing_df["model"].astype(str),
                )
            )
        log.info(
            "Resuming %s (own file): %d existing entries", prompt_type, len(existing_keys)
        )

    # Also load main file for resume keys (to skip work already in main CSV)
    main_results_path = data_dir / f"audit_results_{prompt_type}.csv"
    if output_suffix and main_results_path.exists() and main_results_path.stat().st_size > 0:
        main_df = pd.read_csv(main_results_path)
        if {"case_id", "model"}.issubset(main_df.columns):
            main_keys = set(
                zip(
                    main_df["case_id"].astype(int),
                    main_df["model"].astype(str),
                )
            )
            existing_keys.update(main_keys)
            log.info(
                "Also loaded main CSV: %d keys total after merge",
                len(existing_keys),
            )

    run_start = time.perf_counter()
    processed = 0
    skipped_correct = 0
    errors = 0

    # Cache context texts to avoid re-reading files
    context_cache: dict[tuple, str] = {}

    for _, case_row in target_cases.iterrows():
        case_id = int(case_row["case_id"])
        device = str(case_row["device"]).strip().lower()
        doc_type = str(case_row["doc_type"])
        pool = str(case_row["pool"])
        eq_text = str(case_row["EQ"]).strip()

        # Skip Prompts 2&3 for both_correct cases (only Prompt 1 needed)
        if pool == "both_correct" and prompt_type != "single":
            skipped_correct += 1
            continue

        if all_models:
            models_to_query = MODELS
        else:
            models_to_query = get_models_to_query(pool)

        # Get context text (cached)
        cache_key = (device, doc_type)
        if cache_key not in context_cache:
            context_cache[cache_key] = get_context_text(repo_root, device, doc_type)
        context_text = context_cache[cache_key]

        prompt = build_prompt(prompt_type, eq_text, context_text)

        for model in models_to_query:
            if (case_id, model) in existing_keys:
                continue

            model_key = model.replace("-", "")
            log.info(
                "Case %d | %s | %s | %s/%s",
                case_id, prompt_type, model, device, doc_type,
            )

            # Common metadata for this row
            base_row = {
                "case_id": case_id,
                "model": model,
                "device": device,
                "doc_type": doc_type,
                "EQ": eq_text,
                "question_category": case_row.get("question_category", ""),
                "pool": pool,
                "gt_label": case_row.get("gt_label", ""),
                "gpt5_label": case_row.get("gpt5_label", ""),
                "gpt5mini_label": case_row.get("gpt5mini_label", ""),
            }

            try:
                t0 = time.perf_counter()
                result = call_api_with_retry(client, model, prompt, timeout_sec)
                elapsed = time.perf_counter() - t0

                # Extract prompt-type-specific fields
                extractor = RESULT_EXTRACTORS[prompt_type]
                specific_fields = extractor(result["parsed"])

                row = {
                    **base_row,
                    **specific_fields,
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                    "reasoning_tokens": result["reasoning_tokens"],
                    "elapsed_sec": round(elapsed, 4),
                    "error": "",
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                }

                # Save raw JSON response
                raw_path = raw_json_dir / f"case{case_id}_{model_key}.json"
                with open(raw_path, "w", encoding="utf-8") as f:
                    f.write(result["raw_response_json"])

                log.info(
                    "  OK (%.1fs, reasoning_tokens=%s)",
                    elapsed, result["reasoning_tokens"],
                )

            except Exception as exc:
                error_defaults = RESULT_COLUMNS[prompt_type]
                row = {
                    **base_row,
                    **error_defaults,
                    "input_tokens": None,
                    "output_tokens": None,
                    "reasoning_tokens": None,
                    "elapsed_sec": None,
                    "error": str(exc),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                }
                log.error("  FAILED after retries: %s", exc)
                errors += 1

            rows.append(row)
            processed += 1

            # Save progress after each call
            pd.DataFrame(rows).to_csv(results_path, index=False)

            if sleep_sec > 0:
                time.sleep(sleep_sec)

    total_elapsed = time.perf_counter() - run_start
    log.info(
        "%s complete: %d processed, %d errors, %d skipped_correct, %.1f min",
        prompt_type, processed, errors, skipped_correct, total_elapsed / 60,
    )

    # Return timing summary for this prompt type
    return {
        "prompt_type": prompt_type,
        "processed": processed,
        "skipped_existing": len(existing_keys),
        "skipped_correct": skipped_correct,
        "errors": errors,
        "total_rows": len(rows),
        "elapsed_sec": round(total_elapsed, 2),
        "elapsed_min": round(total_elapsed / 60, 2),
        "avg_sec_per_call": round(total_elapsed / max(processed, 1), 2),
    }


# ---------------------------------------------------------------------------
# Generate output CSVs
# ---------------------------------------------------------------------------


def generate_outputs(output_dir: Path):
    """Merge per-prompt CSVs into analysis-ready and dual-evidence CSVs."""
    data_dir = output_dir / "data"

    # Load all three prompt results
    single_path = data_dir / "audit_results_single.csv"
    yes_path = data_dir / "audit_results_evidence_yes.csv"
    no_path = data_dir / "audit_results_evidence_no.csv"

    for p in [single_path, yes_path, no_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing results file: {p}. Run --run-full-audit first.")

    single_df = pd.read_csv(single_path)
    yes_df = pd.read_csv(yes_path)
    no_df = pd.read_csv(no_path)

    log.info("Loaded: single=%d, evidence_yes=%d, evidence_no=%d",
             len(single_df), len(yes_df), len(no_df))

    # --- Single audit: save full + analysis-ready ---
    single_full_path = data_dir / "single_audit_full.csv"
    single_df.to_csv(single_full_path, index=False)
    log.info("Saved: %s (%d rows)", single_full_path, len(single_df))

    # Analysis-ready: remove rows with actual errors, keep nulls (null = no error)
    if "error" in single_df.columns:
        analysis_df = single_df[single_df["error"].isna() | (single_df["error"] == "")].copy()
    else:
        analysis_df = single_df.copy()

    # Determine original prediction for the failing model
    def get_original_pred(row):
        if row["model"] == "gpt-5":
            return row.get("gpt5_label", "")
        else:
            return row.get("gpt5mini_label", "")

    analysis_df["original_pred_label"] = analysis_df.apply(get_original_pred, axis=1)
    analysis_df["answer_changed"] = analysis_df["audit_answer"] != analysis_df["original_pred_label"]
    analysis_df["audit_correct"] = analysis_df["audit_answer"] == analysis_df["gt_label"]

    # Count evidence quotes
    def count_evidence(quotes_json):
        try:
            quotes = json.loads(str(quotes_json))
            if isinstance(quotes, list):
                return len(quotes)
        except Exception:
            pass
        return 0

    analysis_df["evidence_count"] = analysis_df["evidence_quotes"].apply(count_evidence)

    analysis_ready_path = data_dir / "analysis_ready.csv"
    analysis_df.to_csv(analysis_ready_path, index=False)
    log.info("Saved: %s (%d rows)", analysis_ready_path, len(analysis_df))

    # --- Dual evidence: merge yes + no on (case_id, model) ---
    merge_keys = ["case_id", "model"]
    meta_cols = ["device", "doc_type", "EQ", "question_category", "pool",
                 "gt_label", "gpt5_label", "gpt5mini_label"]

    yes_slim = yes_df[yes_df["error"].isna() | (yes_df["error"] == "")].copy()
    no_slim = no_df[no_df["error"].isna() | (no_df["error"] == "")].copy()

    yes_cols = merge_keys + meta_cols + [
        "evidence_for_yes", "has_evidence_yes",
        "input_tokens", "output_tokens", "reasoning_tokens", "elapsed_sec",
    ]
    no_cols = merge_keys + [
        "evidence_for_no", "has_evidence_no",
        "input_tokens", "output_tokens", "reasoning_tokens", "elapsed_sec",
    ]

    # Select only columns that exist
    yes_cols = [c for c in yes_cols if c in yes_slim.columns]
    no_cols = [c for c in no_cols if c in no_slim.columns]

    dual_df = yes_slim[yes_cols].merge(
        no_slim[no_cols],
        on=merge_keys,
        how="outer",
        suffixes=("_yes", "_no"),
    )

    # Add original_pred_label
    def get_original_pred_dual(row):
        if row["model"] == "gpt-5":
            return row.get("gpt5_label", "")
        else:
            return row.get("gpt5mini_label", "")

    dual_df["original_pred_label"] = dual_df.apply(get_original_pred_dual, axis=1)

    # Compute doc_evidence_status
    def compute_doc_evidence_status(row):
        has_yes = bool(row.get("has_evidence_yes", False))
        has_no = bool(row.get("has_evidence_no", False))
        if has_yes and has_no:
            return "both"
        elif has_yes:
            return "yes_only"
        elif has_no:
            return "no_only"
        else:
            return "neither"

    dual_df["doc_evidence_status"] = dual_df.apply(compute_doc_evidence_status, axis=1)

    dual_path = data_dir / "dual_evidence_full.csv"
    dual_df.to_csv(dual_path, index=False)
    log.info("Saved: %s (%d rows)", dual_path, len(dual_df))

    # Print summary
    log.info("--- doc_evidence_status distribution ---")
    log.info("\n%s", dual_df["doc_evidence_status"].value_counts().to_string())

    log.info("Output generation complete.")


# ---------------------------------------------------------------------------
# Select manual labeling subsample
# ---------------------------------------------------------------------------


def select_manual_sample(output_dir: Path, cases_per_pool: int = CASES_PER_POOL):
    """Select 120-case subsample and build human-readable labeling CSV."""
    data_dir = output_dir / "data"

    analysis_path = data_dir / "analysis_ready.csv"
    dual_path = data_dir / "dual_evidence_full.csv"
    failed_cases_path = data_dir / "all_failed_cases.csv"

    for p in [analysis_path, dual_path, failed_cases_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}. Run --generate-outputs first.")

    analysis_df = pd.read_csv(analysis_path)
    dual_df = pd.read_csv(dual_path)
    failed_cases = pd.read_csv(failed_cases_path)

    # Sample 40 cases per pool (case_id level, not row level)
    rng = np.random.default_rng(RANDOM_SEED)
    target_pools = ["mini_only_correct", "gpt5_only_correct", "both_wrong"]
    sampled_case_ids = []

    for pool_name in target_pools:
        pool_case_ids = failed_cases[failed_cases["pool"] == pool_name]["case_id"].unique()
        n_sample = min(cases_per_pool, len(pool_case_ids))
        chosen = rng.choice(pool_case_ids, size=n_sample, replace=False)
        sampled_case_ids.extend(chosen)
        log.info("Pool '%s': sampled %d / %d cases", pool_name, n_sample, len(pool_case_ids))

    sampled_case_ids = set(sampled_case_ids)

    # Filter analysis and dual to sampled cases
    sample_analysis = analysis_df[analysis_df["case_id"].isin(sampled_case_ids)].copy()
    sample_dual = dual_df[dual_df["case_id"].isin(sampled_case_ids)].copy()

    # Merge single audit + dual evidence
    merge_keys = ["case_id", "model"]
    review_df = sample_analysis.merge(
        sample_dual[merge_keys + [
            "evidence_for_yes", "has_evidence_yes",
            "evidence_for_no", "has_evidence_no",
            "doc_evidence_status",
        ]],
        on=merge_keys,
        how="left",
    )

    # Format evidence quotes as numbered lines for readability
    def format_quotes(json_str):
        try:
            quotes = json.loads(str(json_str))
            if isinstance(quotes, list) and quotes:
                return "\n".join(f"{i+1}. \"{q}\"" for i, q in enumerate(quotes))
        except Exception:
            pass
        return ""

    review_df["audit_evidence"] = review_df["evidence_quotes"].apply(format_quotes)
    review_df["evidence_for_yes_text"] = review_df["evidence_for_yes"].apply(format_quotes)
    review_df["evidence_for_no_text"] = review_df["evidence_for_no"].apply(format_quotes)

    # Build final labeling CSV — columns grouped by labeler task
    labeling_cols = [
        # Group 1: Case context
        "case_id", "device", "doc_type", "EQ", "question_category",
        # Group 2: What went wrong
        "gt_label", "original_pred_label", "model",
        # Group 3: Prompt 1 — model's evidence + reasoning
        "audit_answer", "audit_evidence", "reasoning", "reasoning_tokens",
        # Group 4: Prompts 2-3 — document evidence
        "doc_evidence_status",
        "evidence_for_yes_text", "has_evidence_yes",
        "evidence_for_no_text", "has_evidence_no",
    ]
    # Keep only columns that exist
    labeling_cols = [c for c in labeling_cols if c in review_df.columns]
    labeling_df = review_df[labeling_cols + ["pool"]].copy()

    # Add empty columns for labeler (Group 5)
    labeling_df["failure_category"] = ""
    labeling_df["labeler_notes"] = ""

    # Split by pool and save separate CSVs for reduced labeler cognitive load
    for pool_name in ["both_wrong", "gpt5_only_correct", "mini_only_correct"]:
        pool_df = labeling_df[labeling_df["pool"] == pool_name].copy()
        # Drop the pool column (redundant within a single-pool file)
        pool_df = pool_df.drop(columns=["pool"])
        pool_df = pool_df.sort_values(
            ["device", "doc_type", "case_id"]
        ).reset_index(drop=True)

        pool_path = data_dir / f"manual_review_{pool_name}.csv"
        pool_df.to_csv(pool_path, index=False)
        log.info(
            "Saved: %s (%d rows from %d cases)",
            pool_path, len(pool_df),
            pool_df["case_id"].nunique(),
        )

    log.info(
        "Manual review files saved: %d total rows from %d cases",
        len(labeling_df), len(sampled_case_ids),
    )


# ---------------------------------------------------------------------------
# Merge parallel outputs
# ---------------------------------------------------------------------------


def merge_outputs(output_dir: Path):
    """Merge all suffixed output files into main CSVs and deduplicate."""
    data_dir = output_dir / "data"
    merged_counts = {}

    for prompt_type in PROMPT_TYPES:
        main_path = data_dir / f"audit_results_{prompt_type}.csv"
        pattern = f"audit_results_{prompt_type}_*.csv"
        suffix_files = sorted(data_dir.glob(pattern))

        if not suffix_files:
            log.info("No suffixed files found for %s, skipping", prompt_type)
            continue

        # Load main file if it exists
        frames = []
        if main_path.exists() and main_path.stat().st_size > 0:
            main_df = pd.read_csv(main_path)
            frames.append(main_df)
            log.info("Main %s: %d rows", prompt_type, len(main_df))

        # Load all suffixed files
        for sf in suffix_files:
            sf_df = pd.read_csv(sf)
            frames.append(sf_df)
            log.info("  + %s: %d rows", sf.name, len(sf_df))

        if not frames:
            continue

        # Concat and deduplicate on (case_id, model)
        combined = pd.concat(frames, ignore_index=True)
        before = len(combined)
        combined = combined.drop_duplicates(
            subset=["case_id", "model"], keep="first"
        )
        after = len(combined)

        # Sort by case_id then model for consistent ordering
        combined = combined.sort_values(
            ["case_id", "model"]
        ).reset_index(drop=True)

        # Back up the main file before overwriting
        if main_path.exists():
            backup_path = data_dir / f"audit_results_{prompt_type}_pre_merge_backup.csv"
            main_path.rename(backup_path)
            log.info("Backed up main file to %s", backup_path.name)

        combined.to_csv(main_path, index=False)
        merged_counts[prompt_type] = after
        log.info(
            "Merged %s: %d rows (%d duplicates removed) -> %s",
            prompt_type, after, before - after, main_path,
        )

    log.info("Merge complete: %s", merged_counts)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Follow-up evidence audit: GPT-5 vs GPT-5 mini (3-prompt design)"
    )
    parser.add_argument(
        "--repo-root", type=str, default=".",
        help="Path to repository root",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (default: script directory)",
    )
    parser.add_argument(
        "--run-full-audit", action="store_true",
        help="Run all 3 prompts on full population of failed cases",
    )
    parser.add_argument(
        "--prompt-types", type=str, default=None,
        help="Comma-separated prompt types to run (default: all). "
             "Options: single,evidence_yes,evidence_no",
    )
    parser.add_argument(
        "--include-correct", action="store_true",
        help="Include both_correct cases (not just failed). "
             "Prompts 2&3 are automatically skipped for both_correct cases.",
    )
    parser.add_argument(
        "--all-models", action="store_true",
        help="Query both GPT-5 and GPT-5-mini on every case, "
             "regardless of which model originally failed.",
    )
    parser.add_argument(
        "--case-id-range", type=int, nargs=2, metavar=("START", "END"),
        help="Only process case_ids in [START, END] inclusive. "
             "Use for parallel execution across multiple processes.",
    )
    parser.add_argument(
        "--output-suffix", type=str, default=None,
        help="Append suffix to output filenames (e.g., 'g01' -> "
             "audit_results_single_g01.csv). Use for parallel execution.",
    )
    parser.add_argument(
        "--merge-outputs", action="store_true",
        help="Merge all suffixed output files into main CSVs and deduplicate.",
    )
    parser.add_argument(
        "--generate-outputs", action="store_true",
        help="Generate analysis-ready CSVs from raw audit results",
    )
    parser.add_argument(
        "--select-manual-sample", action="store_true",
        help="Select 120-case subsample for manual labeling",
    )
    parser.add_argument(
        "--sleep-sec", type=float, default=0.0,
        help="Sleep between API calls (seconds, default: 0)",
    )
    parser.add_argument(
        "--timeout-sec", type=float, default=120.0,
        help="API call timeout (seconds)",
    )
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    script_dir = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir) if args.output_dir else script_dir

    if not any([args.run_full_audit, args.generate_outputs,
                args.select_manual_sample, args.merge_outputs]):
        parser.print_help()
        print("\nSpecify --run-full-audit, --generate-outputs, "
              "--select-manual-sample, or --merge-outputs.")
        return

    if args.run_full_audit:
        prompt_types = None
        if args.prompt_types:
            prompt_types = [p.strip() for p in args.prompt_types.split(",")]
            for pt in prompt_types:
                if pt not in PROMPT_TYPES:
                    raise ValueError(f"Unknown prompt type: {pt}. Options: {PROMPT_TYPES}")
        run_full_audit(
            repo_root, output_dir, args.sleep_sec, args.timeout_sec,
            prompt_types=prompt_types,
            include_correct=args.include_correct,
            all_models=args.all_models,
            case_id_range=tuple(args.case_id_range) if args.case_id_range else None,
            output_suffix=args.output_suffix,
        )

    if args.merge_outputs:
        merge_outputs(output_dir)

    if args.generate_outputs:
        generate_outputs(output_dir)

    if args.select_manual_sample:
        select_manual_sample(output_dir)


if __name__ == "__main__":
    main()
