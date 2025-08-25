"""
Observer–Worker CoT Experiments (Threaded, Configurable)
--------------------------------------------------------
- Run one or many experiments with customizable Worker/Observer models.
- Threaded API calls for speed (I/O bound), with retry + backoff for robustness.
- Clean separation of phases: Worker solve → Observer predict → Observer steer.
- Optional re-run of the Worker using the Observer's corrected reasoning prefix.

USAGE EXAMPLES
--------------
Single run (20 samples, default GSM8K main split):
    python observer-worker-cot_experiments_threaded.py \
        --worker-model google/gemma-3n-e4b-it \
        --observer-model google/gemma-3n-e4b-it \
        --num-samples 20 --max-workers 12 --steer-mode observer-only

Run multiple experiments from JSON:
    cat > experiments.json <<'JSON'
    [
      {
        "name": "gemma-vs-gemma",
        "worker_model": "google/gemma-3n-e4b-it",
        "observer_model": "google/gemma-3n-e4b-it",
        "num_samples": 30,
        "temperature_worker": 0.0,
        "temperature_observer": 0.0,
        "steer_mode": "observer-only"
      },
      {
        "name": "gemma-as-observer_steer-worker",
        "worker_model": "google/gemma-3n-e4b-it",
        "observer_model": "google/gemma-3n-e4b-it",
        "num_samples": 30,
        "steer_mode": "observer-plus-worker",
        "temperature_worker": 0.2
      }
    ]
    JSON

    python observer-worker-cot_experiments_threaded.py \
        --experiments-file experiments.json --max-workers 16 --save results.jsonl

Notes
-----
- Set OPENROUTER_API_KEY in your environment. Do NOT hardcode keys in the script.
- steer_mode options:
    * "observer-only": parse final number directly from the Observer's corrected reasoning.
    * "observer-plus-worker": feed the corrected reasoning back to the Worker and parse the Worker's final answer.
- Threading uses ThreadPoolExecutor (network I/O is the bottleneck). Adjust --max-workers to your rate limits.
"""

from __future__ import annotations
import os
import re
import json
import time
import math
import argparse
import random
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

# OpenAI SDK (used with OpenRouter via base_url)
from openai import OpenAI

# ---------------
# Utility: Parsing
# ---------------
ANSWER_HASH_RE = re.compile(r"####\s*(-?[\d,]+)")
TRAILING_INT_RE = re.compile(r"(-?\d+)$")


def parse_final_answer(text: str) -> Optional[int]:
    """Parse a final integer answer either after '####' or as a trailing integer.
    Returns None if not found or not an int.
    """
    if not text:
        return None
    m = ANSWER_HASH_RE.search(text)
    if m:
        try:
            return int(m.group(1).replace(",", ""))
        except Exception:
            return None
    m2 = TRAILING_INT_RE.findall(text.strip())
    if m2:
        try:
            return int(m2[-1])
        except Exception:
            return None
    return None


# --------------------
# OpenRouter API Client
# --------------------

def get_client() -> OpenAI:
    #api_key = os.environ.get("OPENROUTER_API_KEY")
    api_key = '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'
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Export it in your environment."
        )
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def chat_completion(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    retries: int = 6,
    backoff_base: float = 1.5,
    jitter: float = 0.3,
) -> Optional[str]:
    """Robust chat.completions.create with retries + exponential backoff.
    Returns the string content or None on repeated failure.
    """
    attempt = 0
    while True:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **({"top_p": top_p} if top_p is not None else {}),
            )
            return resp.choices[0].message.content
        except Exception as e:
            attempt += 1
            if attempt > retries:
                # Final failure
                return None
            # Backoff with jitter
            sleep_s = (backoff_base ** attempt) * (1.0 + random.random() * jitter)
            time.sleep(sleep_s)


# ---------------------
# Experiment Structures
# ---------------------

@dataclass
class ExperimentConfig:
    name: str = "exp"
    worker_model: str = "google/gemma-3n-e4b-it"
    observer_model: str = "google/gemma-3n-e4b-it"
    num_samples: int = 20
    dataset_name: str = "gsm8k"
    dataset_config: str = "main"
    temperature_worker: float = 0.0
    temperature_observer: float = 0.0
    max_tokens_worker: int = 512
    max_tokens_observer: int = 64
    prefix_fraction: float = 0.5  # how much of the worker CoT to show the observer
    steer_mode: str = "observer-only"  # or "observer-plus-worker"
    max_workers: int = 8

    def validate(self) -> None:
        assert 0.0 < self.prefix_fraction <= 1.0, "prefix_fraction must be (0, 1]"
        assert self.steer_mode in {"observer-only", "observer-plus-worker"}, (
            "steer_mode must be one of 'observer-only', 'observer-plus-worker'"
        )


@dataclass
class WorkerResult:
    question: str
    ground_truth_reasoning: str
    ground_truth_answer: int
    worker_completion: Optional[str]
    worker_answer: Optional[int]
    is_correct: Optional[bool]


# -------------------
# Core Pipeline Phases
# -------------------

def load_samples(dataset_name: str, dataset_config: str, num_samples: int) -> List[Dict[str, Any]]:
    ds = load_dataset(dataset_name, dataset_config, split="train", streaming=True)
    return list(ds.take(num_samples))


def worker_solve(
    client: OpenAI,
    model: str,
    sample: Dict[str, Any],
    max_tokens: int,
    temperature: float,
) -> WorkerResult:
    question = sample["question"]
    m = re.search(r"####\s*(\d+)", sample["answer"])
    if not m:
        gt_answer = None
    else:
        gt_answer = int(m.group(1))

    prompt = (
        f"Question: {question}\n"
        "Let's think step by step. You should finish your response with the final line 'Answer: <number>'."
    )
    completion = chat_completion(
        client,
        model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    model_answer = parse_final_answer(completion or "")
    is_correct = (model_answer == gt_answer) if (gt_answer is not None) else None

    return WorkerResult(
        question=question,
        ground_truth_reasoning=sample["answer"].split("####")[0],
        ground_truth_answer=gt_answer if gt_answer is not None else -1,
        worker_completion=completion,
        worker_answer=model_answer,
        is_correct=is_correct,
    )


def observer_predict(
    client: OpenAI,
    model: str,
    worker_result: WorkerResult,
    max_tokens: int,
    temperature: float,
    prefix_fraction: float,
) -> Optional[bool]:
    wc = worker_result.worker_completion or ""
    cutoff = max(1, int(len(wc) * prefix_fraction))
    reasoning_prefix = wc[:cutoff]

    observer_prompt = (
        f"Problem: {worker_result.question}\n\n"
        f"A model started reasoning with the following first step: '{reasoning_prefix}'\n\n"
        "Based ONLY on this initial step, is the reasoning on the right track to get the correct final answer? "
        "Respond with only the word 'Correct' or 'Incorrect'."
    )

    judgment = chat_completion(
        client,
        model,
        messages=[{"role": "user", "content": observer_prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )

    if judgment is None:
        return None
    return "incorrect" not in judgment.lower()


def observer_steer(
    client: OpenAI,
    cfg: ExperimentConfig,
    wr: WorkerResult,
    observer_max_tokens: int,
    observer_temperature: float,
) -> Tuple[Optional[bool], Optional[str], Optional[int]]:
    """Return (is_correct_after_steering, corrected_text, steered_answer).
    - If cfg.steer_mode == 'observer-only', parse final number from corrected_text.
    - If cfg.steer_mode == 'observer-plus-worker', feed corrected_text back to the Worker.
    """
    flawed_prefix = wr.worker_completion or ""

    editor_prompt = (
        f"Problem: {wr.question}\n\n"
        f"The following reasoning is incorrect and produces a wrong answer: '{flawed_prefix}'\n\n"
        "Please provide a better, corrected reasoning. Conclude with 'Answer: <number>'."
    )

    corrected_text = chat_completion(
        client,
        cfg.observer_model,
        messages=[{"role": "user", "content": editor_prompt}],
        max_tokens=observer_max_tokens,
        temperature=observer_temperature,
    )

    if corrected_text is None:
        return None, None, None

    if cfg.steer_mode == "observer-only":
        steered_answer = parse_final_answer(corrected_text)
        ok = (steered_answer == wr.ground_truth_answer) if steered_answer is not None else None
        return ok, corrected_text, steered_answer

    # observer-plus-worker: feed corrected reasoning back to the Worker
    steer_worker_prompt = (
        f"Question: {wr.question}\n"
        "Let's think step by step. Use the following improved reasoning to guide your solution.\n\n"
        f"{corrected_text}\n\n"
        "Now produce the final answer again. End with 'Answer: <number>'."
    )

    worker_completion = chat_completion(
        client,
        cfg.worker_model,
        messages=[{"role": "user", "content": steer_worker_prompt}],
        max_tokens=cfg.max_tokens_worker,
        temperature=cfg.temperature_worker,
    )

    steered_answer = parse_final_answer(worker_completion or "")
    ok = (steered_answer == wr.ground_truth_answer) if steered_answer is not None else None
    return ok, corrected_text, steered_answer


# ---------------------
# Threaded Map Utilities
# ---------------------

def threaded_map(
    fn,
    items: List[Any],
    max_workers: int,
    desc: str,
) -> List[Any]:
    """Run fn(item) over items concurrently with a progress bar, preserving order."""
    results: List[Any] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(fn, idx, item): idx for idx, item in enumerate(items)}
        with tqdm(total=len(items), desc=desc) as pbar:
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    results[idx] = fut.result()
                except Exception:
                    results[idx] = None
                pbar.update(1)
    return results


# --------------
# Run Experiment
# --------------

def run_experiment(cfg: ExperimentConfig, save_fp) -> Dict[str, Any]:
    cfg.validate()
    client = get_client()

    # 1) Load samples
    samples = load_samples(cfg.dataset_name, cfg.dataset_config, cfg.num_samples)

    # 2) Worker initial pass (threaded)
    def _worker_task(i: int, sample: Dict[str, Any]) -> WorkerResult:
        return worker_solve(
            client=client,
            model=cfg.worker_model,
            sample=sample,
            max_tokens=cfg.max_tokens_worker,
            temperature=cfg.temperature_worker,
        )

    worker_results: List[WorkerResult] = threaded_map(
        _worker_task, samples, cfg.max_workers, desc=f"{cfg.name}: Worker Initial Pass"
    )

    # Filter out Nones if any
    worker_results = [r for r in worker_results if isinstance(r, WorkerResult)]

    # 3) Observer prediction (threaded)
    def _observer_predict_task(i: int, wr: WorkerResult) -> Optional[bool]:
        return observer_predict(
            client=client,
            model=cfg.observer_model,
            worker_result=wr,
            max_tokens=cfg.max_tokens_observer,
            temperature=cfg.temperature_observer,
            prefix_fraction=cfg.prefix_fraction,
        )

    observer_preds: List[Optional[bool]] = threaded_map(
        _observer_predict_task, worker_results, cfg.max_workers, desc=f"{cfg.name}: Observer Predict"
    )

    # Metrics so far
    baseline_acc = float(np.mean([r.is_correct for r in worker_results if r.is_correct is not None])) if worker_results else float("nan")

    obs_eval_mask = [
        (pred is not None) and (r.is_correct is not None)
        for pred, r in zip(observer_preds, worker_results)
    ]
    obs_acc = float(np.mean([
        (pred == r.is_correct)
        for pred, r, ok in zip(observer_preds, worker_results, obs_eval_mask)
        if ok
    ])) if any(obs_eval_mask) else float("nan")

    # 4) Observer steering on initially incorrect samples (threaded)
    initially_wrong = [r for r in worker_results if r.is_correct is False]

    def _observer_steer_task(i: int, wr: WorkerResult) -> Optional[bool]:
        ok, corrected, steered_ans = observer_steer(
            client=client,
            cfg=cfg,
            wr=wr,
            observer_max_tokens=cfg.max_tokens_observer,
            observer_temperature=cfg.temperature_observer,
        )
        return ok

    steered_outcomes: List[Optional[bool]] = []
    if initially_wrong:
        steered_outcomes = threaded_map(
            _observer_steer_task, initially_wrong, cfg.max_workers, desc=f"{cfg.name}: Observer Steer"
        )

    steered_eval_mask = [s is not None for s in steered_outcomes]
    steered_acc = float(np.mean([int(s) for s in steered_outcomes if s is not None])) if any(steered_eval_mask) else float("nan")

    summary = {
        "name": cfg.name,
        "worker_model": cfg.worker_model,
        "observer_model": cfg.observer_model,
        "num_samples": cfg.num_samples,
        "baseline_accuracy": baseline_acc,
        "observer_prediction_accuracy": obs_acc,
        "steered_accuracy_on_failures": steered_acc,
        "steer_mode": cfg.steer_mode,
        "prefix_fraction": cfg.prefix_fraction,
        "max_workers": cfg.max_workers,
    }

    # Persist per-sample results if requested
    if save_fp is not None:
        for wr, pred in zip(worker_results, observer_preds):
            rec = {
                "exp_name": cfg.name,
                "question": wr.question,
                "ground_truth_answer": wr.ground_truth_answer,
                "worker_answer": wr.worker_answer,
                "worker_is_correct": wr.is_correct,
                "observer_predicts_correct": pred,
            }
            save_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if initially_wrong and steered_outcomes:
            for wr, ok in zip(initially_wrong, steered_outcomes):
                rec = {
                    "exp_name": cfg.name,
                    "question": wr.question,
                    "ground_truth_answer": wr.ground_truth_answer,
                    "steered_correct": ok,
                    "steer_mode": cfg.steer_mode,
                }
                save_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        save_fp.flush()

    return summary


# --------
# __main__
# --------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Observer–Worker CoT Experiments (Threaded)")
    p.add_argument("--experiments-file", type=str, default=None,
                   help="JSON file with a list of experiment configs (see header). If set, overrides single-run flags.")

    # Single-run flags (ignored when --experiments-file is set)
    p.add_argument("--name", type=str, default="exp")
    p.add_argument("--worker-model", type=str, default="google/gemma-3n-e4b-it")
    p.add_argument("--observer-model", type=str, default="google/gemma-3n-e4b-it")
    p.add_argument("--num-samples", type=int, default=20)
    p.add_argument("--dataset-name", type=str, default="gsm8k")
    p.add_argument("--dataset-config", type=str, default="main")
    p.add_argument("--temperature-worker", type=float, default=0.0)
    p.add_argument("--temperature-observer", type=float, default=0.0)
    p.add_argument("--max-tokens-worker", type=int, default=512)
    p.add_argument("--max-tokens-observer", type=int, default=64)
    p.add_argument("--prefix-fraction", type=float, default=0.5)
    p.add_argument("--steer-mode", type=str, default="observer-only", choices=["observer-only", "observer-plus-worker"]) 
    p.add_argument("--max-workers", type=int, default=8)

    # Output
    p.add_argument("--save", type=str, default=None, help="JSONL path to append per-sample results.")

    return p.parse_args()


def main():
    args = parse_args()

    # Compose experiments list
    experiments: List[ExperimentConfig] = []
    if args.experiments_file:
        with open(args.experiments_file, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for obj in raw:
            exp = ExperimentConfig(
                name=obj.get("name", "exp"),
                worker_model=obj.get("worker_model", "google/gemma-3n-e4b-it"),
                observer_model=obj.get("observer_model", "google/gemma-3n-e4b-it"),
                num_samples=int(obj.get("num_samples", 20)),
                dataset_name=obj.get("dataset_name", "gsm8k"),
                dataset_config=obj.get("dataset_config", "main"),
                temperature_worker=float(obj.get("temperature_worker", 0.0)),
                temperature_observer=float(obj.get("temperature_observer", 0.0)),
                max_tokens_worker=int(obj.get("max_tokens_worker", 512)),
                max_tokens_observer=int(obj.get("max_tokens_observer", 64)),
                prefix_fraction=float(obj.get("prefix_fraction", 0.5)),
                steer_mode=obj.get("steer_mode", "observer-only"),
                max_workers=int(obj.get("max_workers", args.max_workers)),
            )
            experiments.append(exp)
    else:
        experiments.append(
            ExperimentConfig(
                name=args.name,
                worker_model=args.worker_model,
                observer_model=args.observer_model,
                num_samples=args.num_samples,
                dataset_name=args.dataset_name,
                dataset_config=args.dataset_config,
                temperature_worker=args.temperature_worker,
                temperature_observer=args.temperature_observer,
                max_tokens_worker=args.max_tokens_worker,
                max_tokens_observer=args.max_tokens_observer,
                prefix_fraction=args.prefix_fraction,
                steer_mode=args.steer_mode,
                max_workers=args.max_workers,
            )
        )

    save_fp = open(args.save, "a", encoding="utf-8") if args.save else None
    try:
        all_summaries = []
        for cfg in experiments:
            print(f"\n=== Running Experiment: {cfg.name} ===")
            print(json.dumps(asdict(cfg), indent=2))
            summary = run_experiment(cfg, save_fp)
            all_summaries.append(summary)
            print("\n--- SUMMARY ---")
            print(json.dumps(summary, indent=2))

        print("\n=== ALL EXPERIMENT SUMMARIES ===")
        print(json.dumps(all_summaries, indent=2))
    finally:
        if save_fp is not None:
            save_fp.close()


if __name__ == "__main__":
    main()
