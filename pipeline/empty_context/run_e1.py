# ARTIFACT COPY of the script used for the paper; all lines are unchanged. This script queries online
# LLMs, needs API keys, and is not run in the artifact. File paths refer to the original project layout.
"""Run the E1 prompt-only control (parallel, resumable).

Examples (run from the repository root, in a shell where the API keys are loaded):
  .venv/bin/python code_new/revision_2026nov/e1_prompt_only/run_e1.py \
      --condition empty_context_no_device --model gpt-5 --devices "Apple HomePod" --questions 1-10

  # all six models, all devices, all questions, 3 repeats (the full run)
  .venv/bin/python code_new/revision_2026nov/e1_prompt_only/run_e1.py --condition empty_context_no_device --model all

Output (one JSON line per response):
  <out>/<condition>/<model folder>/<device key>.jsonl
  <out>/<condition>/<model folder>/manifest.json
Default <out>: code_new/derived_data/revision_2026nov/e1/raw

Speed: requests are sent in parallel by a thread pool (--max-workers, default per host), with
an optional cap on requests per minute (--rpm). Rate-limit (429), server (5xx), and time-out
errors are retried up to 5 attempts with exponential back-off. Authentication, billing,
permission, and missing-model errors (401/402/403/404) stop the model's run at once.
Resumable: items already stored without error are skipped. Failed items are retried in a
second pass. Keys are read from the environment and never written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_lib as L  # noqa: E402

MAX_ATTEMPTS = 5
PACKAGES = ["openai", "google-genai", "langchain-dartmouth", "langchain-openai", "langchain-core", "requests"]


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def parse_range(spec: str, n: int) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    assert all(1 <= i <= n for i in out), f"index out of range 1..{n}"
    return sorted(set(out))


class RateLimiter:
    """Spaces request starts at least 60/rpm seconds apart (shared by all threads of one model)."""

    def __init__(self, rpm: float | None):
        self.interval = 60.0 / rpm if rpm else 0.0
        self.lock = threading.Lock()
        self.next_t = 0.0

    def wait(self):
        if not self.interval:
            return
        with self.lock:
            t = max(time.monotonic(), self.next_t)
            self.next_t = t + self.interval
        delay = t - time.monotonic()
        if delay > 0:
            time.sleep(delay)


def load_done(path: Path) -> set[tuple[int, int]]:
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not r.get("error"):
                    done.add((r["question_index"], r["repeat"]))
    return done


def git_commit() -> str:
    try:
        c = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=L.REPO_ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "--", "code_new/revision_2026nov/e1_prompt_only"],
                                cwd=L.REPO_ROOT) != 0
        return c + (" (e1 code modified)" if dirty else "")
    except Exception:
        return "unknown"


def pkg_versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    out["python"] = sys.version.split()[0]
    return out


def run_model(args, spec: L.ModelSpec, condition: str, template: str, devices: list[str],
              q_idx: list[int], questions: list[str]) -> dict:
    out_dir = Path(args.out) / condition / spec.folder
    out_dir.mkdir(parents=True, exist_ok=True)
    tpl_sha = L.sha256(template)

    # Work list (skip stored items)
    todo = []
    for dev in devices:
        done = load_done(out_dir / f"{L.device_key(dev)}.jsonl")
        for qi in q_idx:
            for rep in range(1, args.repeats + 1):
                if (qi, rep) not in done:
                    todo.append((dev, qi, rep))
    total = len(devices) * len(q_idx) * args.repeats
    print(f"[{spec.folder}] {condition}: {total} items, {total - len(todo)} already stored, {len(todo)} to send", flush=True)

    if args.dry_run:
        p = out_dir / "dry_run_prompts.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for dev, qi, rep in todo:
                if rep == 1:
                    prompt = L.render(condition, template, dev, questions[qi - 1])
                    f.write(json.dumps({"device": dev, "question_index": qi, "prompt": prompt}, ensure_ascii=False) + "\n")
        print(f"[{spec.folder}] dry run: prompts written to {p}")
        return {}

    ks = L.key_source(spec)
    if ks is None:
        raise SystemExit(f"[{spec.folder}] key missing: set one of {spec.key_env}")

    clients = L.ThreadClients(spec.make_client)
    limiter = RateLimiter(args.rpm)
    write_lock = threading.Lock()
    stop = threading.Event()
    stats = Counter()
    returned_models = Counter()
    fatal_msg = []
    workers = args.max_workers or spec.default_workers
    t_start = now_utc()
    t0 = time.monotonic()

    def one(item):
        dev, qi, rep = item
        question = questions[qi - 1]
        prompt = L.render(condition, template, dev, question)
        rec = {"condition": condition, "model": spec.folder, "csv_model_key": spec.csv_key, "host": spec.host,
               "requested_model": spec.requested, "device": dev, "device_key": L.device_key(dev),
               "question_index": qi, "question": question, "repeat": rep,
               "template_sha256": tpl_sha, "prompt_sha256": L.sha256(prompt)}
        attempts, err, reply, latency = 0, None, None, None
        while attempts < MAX_ATTEMPTS and not stop.is_set():
            attempts += 1
            limiter.wait()
            ts = time.monotonic()
            try:
                reply = spec.send(clients.get(), prompt)
                latency = round(time.monotonic() - ts, 3)
                err = None
                break
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:500]}"
                kind = L.classify(e)
                with write_lock:
                    stats[f"error_{kind}"] += 1
                if kind == "fatal":
                    fatal_msg.append(err)
                    stop.set()
                    break
                if kind != "retry":
                    break
                time.sleep(min(60.0, 2.0 * 2 ** (attempts - 1)) + random.uniform(0, 1.5))
        rec.update({"raw_text": reply.text if reply else None,
                    "p_orig": L.parse_orig(reply.text) if reply else None,
                    "p_strict": L.parse_strict(reply.text) if reply else None,
                    "returned_model": reply.returned_model if reply else None,
                    "input_tokens": reply.input_tokens if reply else None,
                    "output_tokens": reply.output_tokens if reply else None,
                    "reasoning_tokens": reply.reasoning_tokens if reply else None,
                    "response_info": reply.extra if reply else None,
                    "latency_s": latency, "timestamp_utc": now_utc(), "attempts": attempts,
                    "error": err if reply is None else None})
        if reply is None and stop.is_set() and not err:
            return  # cancelled before sending; nothing to store
        with write_lock:
            with open(out_dir / f"{rec['device_key']}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["stored"] += 1
            stats["ok" if reply else "failed"] += 1
            stats[f"retries"] += max(0, attempts - 1) if reply else 0
            if reply:
                stats[f"label_{rec['p_orig']}"] += 1
                returned_models[str(reply.returned_model)] += 1
                for k in ("input_tokens", "output_tokens", "reasoning_tokens"):
                    stats[k] += rec[k] or 0
            n = stats["stored"]
            if n % max(1, args.progress_every) == 0:
                el = time.monotonic() - t0
                print(f"[{spec.folder}] {n}/{len(todo)} stored, {stats['failed']} failed, "
                      f"{n / el:.2f} req/s", flush=True)

    passes = 0
    remaining = todo
    while remaining and passes < 2 and not stop.is_set():
        passes += 1
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(one, it) for it in remaining]
            for fu in as_completed(futs):
                fu.result()
        # second pass: items that are still not stored without error
        done_now = {}
        for dev in devices:
            done_now[dev] = load_done(out_dir / f"{L.device_key(dev)}.jsonl")
        remaining = [(d, qi, r) for (d, qi, r) in todo if (qi, r) not in done_now[d]]
        if remaining and not stop.is_set():
            print(f"[{spec.folder}] pass {passes}: {len(remaining)} items without a valid response; retrying", flush=True)

    elapsed = round(time.monotonic() - t0, 1)
    run_info = {"start_utc": t_start, "end_utc": now_utc(), "elapsed_s": elapsed, "workers": workers,
                "rpm_cap": args.rpm, "devices": devices, "question_indices": f"{q_idx[0]}-{q_idx[-1]}" if q_idx == list(range(q_idx[0], q_idx[-1] + 1)) else q_idx,
                "repeats": args.repeats, "items_requested": len(todo), "passes": passes,
                "stats": dict(stats), "returned_models": dict(returned_models),
                "key_env_used": ks, "stopped_by_fatal_error": fatal_msg[:1] or None,
                "items_still_missing": len(remaining)}
    mpath = out_dir / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"runs": []}
    manifest.update({"condition": condition, "model": spec.folder, "csv_model_key": spec.csv_key,
                     "host": spec.host, "requested_model": spec.requested, "request_params": spec.request_params,
                     "template_file": str(L.CONDITIONS[condition]["template"].relative_to(L.REPO_ROOT)),
                     "template_sha256": tpl_sha, "packages": pkg_versions(), "git_commit": git_commit()})
    manifest["runs"].append(run_info)
    mpath.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    rate = f"{len(todo) / elapsed:.2f} req/s" if elapsed else "-"
    print(f"[{spec.folder}] finished in {elapsed}s ({rate}); stats {dict(stats)}; "
          f"returned models {dict(returned_models)}; still missing {len(remaining)}", flush=True)
    if fatal_msg:
        print(f"[{spec.folder}] STOPPED by error: {fatal_msg[0]}", flush=True)
    return run_info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, choices=list(L.CONDITIONS))
    ap.add_argument("--model", required=True, nargs="+", help=f"'all' or any of {list(L.MODELS)}")
    ap.add_argument("--devices", nargs="+", default=None, help="device strings from device_list.txt (default: all 14)")
    ap.add_argument("--questions", default="1-115", help="question indices, e.g. 1-115 or 1-10,20")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-workers", type=int, default=None, help="parallel requests per model (default per host)")
    ap.add_argument("--rpm", type=float, default=None, help="optional cap on requests per minute per model")
    ap.add_argument("--parallel-models", action="store_true", help="run the selected models at the same time")
    ap.add_argument("--out", default=str(L.DERIVED_ROOT / "raw"))
    ap.add_argument("--progress-every", type=int, default=50)
    ap.add_argument("--dry-run", action="store_true", help="write rendered prompts; send nothing")
    args = ap.parse_args()

    models = list(L.MODELS) if args.model == ["all"] else args.model
    for m in models:
        if m not in L.MODELS:
            ap.error(f"unknown model {m}")
    all_devices = L.load_devices()
    devices = args.devices or all_devices
    for d in devices:
        if d not in all_devices:
            ap.error(f"unknown device {d!r}")
    devices = [d for d in all_devices if d in devices]  # file order
    questions = L.load_questions()
    q_idx = parse_range(args.questions, len(questions))
    template = L.load_template(args.condition)

    jobs = [(L.MODELS[m],) for m in models]
    if args.parallel_models and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            futs = [ex.submit(run_model, args, s, args.condition, template, devices, q_idx, questions) for (s,) in jobs]
            for fu in futs:
                fu.result()
    else:
        for (s,) in jobs:
            run_model(args, s, args.condition, template, devices, q_idx, questions)


if __name__ == "__main__":
    main()
