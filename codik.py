# observer-worker-cot_experiments_threaded.py
"""
Observer–Worker CoT Experiments (Threaded, Configurable) — now with harder benches

What's new
---------
- Dataset presets for:
    * openai/gsm8k (or "gsm8k")
    * reasoning-machines/gsm-hard  <-- harder GSM8K variant
    * hendrycks/competition_math   <-- MATH (boxed LaTeX answers)
- Split selection via --split
- Robust numeric parsing (ints, floats, fractions, boxed LaTeX)
- Float-tolerant evaluation

USAGE
-----
GSM-Hard:
    python observer-worker-cot_experiments_threaded.py \
        --dataset-name reasoning-machines/gsm-hard --split train \
        --num-samples 50 --max-workers 16 --steer-mode observer-only

MATH (example):
    python observer-worker-cot_experiments_threaded.py \
        --dataset-name hendrycks/competition_math --dataset-config algebra \
        --split test --num-samples 50

Notes
-----
- Set OPENROUTER_API_KEY in your environment. Do NOT hardcode keys.
- steer_mode: ["observer-only", "observer-plus-worker"]
"""

from __future__ import annotations
import os, re, json, time, argparse, random, math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from decimal import Decimal

import numpy as np
from datasets import load_dataset
from tqdm import tqdm
from openai import OpenAI

NumberLike = Union[int, float, Decimal]

# -------------------------
# Parsing utilities (robust)
# -------------------------
ANSWER_HASH_RE = re.compile(r"####\s*([^\n#]+)")
BOXED_RE       = re.compile(r"\\boxed\s*{([^}]*)}")
ANSWER_LINE_RE = re.compile(r"(?i)answer\s*:\s*([^\n]+)")
NUM_TOKEN_RE   = re.compile(r"(-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?)")
FRAC_RE        = re.compile(r"^\s*(-?\d+)\s*/\s*(-?\d+)\s*$")

def _to_number(value: str) -> Optional[NumberLike]:
    """Convert a numeric-looking string to Decimal/float/int where possible."""
    if value is None:
        return None
    s = value.strip()
    if not s:
        return None
    s = s.replace(",", "")  # drop thousands separators
    # raw fraction like 3/4
    m = FRAC_RE.match(s)
    if m:
        try:
            return float(Fraction(int(m.group(1)), int(m.group(2))))
        except Exception:
            return None
    # trailing percent "50%" -> 0.5 (rare; only do if % present)
    if s.endswith("%"):
        try:
            return float(Decimal(s[:-1])) / 100.0
        except Exception:
            return None
    # plain number
    try:
        d = Decimal(s)
        # return int when exact integer, else float for downstream json
        return int(d) if d == d.to_integral_value() else float(d)
    except Exception:
        return None

def parse_final_number(text: str) -> Optional[NumberLike]:
    """
    Parse a final numeric answer from model text.
    Tries (in order): \boxed{...}, '#### ...', 'Answer: ...', last numeric token.
    """
    if not text:
        return None

    # 1) LaTeX boxed
    m = BOXED_RE.search(text)
    if m:
        cand = m.group(1).strip()
        # if user boxed something like "1/2", handle it
        n = _to_number(cand)
        if n is not None:
            return n

    # 2) '#### ...'
    m = ANSWER_HASH_RE.search(text)
    if m:
        n = _to_number(m.group(1))
        if n is not None:
            return n

    # 3) 'Answer: ...'
    m = ANSWER_LINE_RE.search(text)
    if m:
        # pull last numeric token on that line if any
        line = m.group(1)
        toks = NUM_TOKEN_RE.findall(line)
        if toks:
            n = _to_number(toks[-1])
            if n is not None:
                return n
        # or try whole line (fractions etc.)
        n = _to_number(line)
        if n is not None:
            return n

    # 4) last numeric token in the text
    toks = NUM_TOKEN_RE.findall(text)
    if toks:
        return _to_number(toks[-1])

    return None

def approx_equal(a: NumberLike, b: NumberLike, rel: float = 1e-6, abs_: float = 1e-6) -> bool:
    """Float-tolerant equality with both relative and absolute tolerances."""
    try:
        af, bf = float(a), float(b)
        return math.isclose(af, bf, rel_tol=rel, abs_tol=abs_)
    except Exception:
        return False

# --------------------
# OpenRouter API Client
# --------------------
def get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    print(api_key)
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Export it in your environment.")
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
                return None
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
    dataset_name: str = "gsm8k"  # e.g., "reasoning-machines/gsm-hard", "hendrycks/competition_math"
    dataset_config: Optional[str] = "main"
    split: Optional[str] = None     # e.g., "train", "test"
    temperature_worker: float = 0.0
    temperature_observer: float = 0.0
    max_tokens_worker: int = 512
    max_tokens_observer: int = 128
    prefix_fraction: float = 0.5
    steer_mode: str = "observer-only"  # or "observer-plus-worker"
    max_workers: int = 8

    def validate(self) -> None:
        assert 0.0 < self.prefix_fraction <= 1.0, "prefix_fraction must be (0, 1]"
        assert self.steer_mode in {"observer-only", "observer-plus-worker"}

@dataclass
class WorkerResult:
    question: str
    ground_truth_reasoning: str
    ground_truth_answer: Optional[NumberLike]
    worker_completion: Optional[str]
    worker_answer: Optional[NumberLike]
    is_correct: Optional[bool]

# -------------------
# Dataset Adapters
# -------------------
class SampleAdapter:
    """Converts raw dataset samples to the unified fields we need."""

    @staticmethod
    def for_dataset(dataset_name: str):
        dn = dataset_name.lower()
        if dn in {"gsm8k", "openai/gsm8k"}:
            return GSM8KAdapter()
        if "gsm-hard" in dn or "reasoning-machines/gsm-hard" in dn:
            return GSMHardAdapter()
        if "hendrycks" in dn or "competition_math" in dn:
            return MathAdapter()
        # Fallback assumes GSM8K-style answer strings
        return GSM8KAdapter()

    def question(self, sample: Dict[str, Any]) -> str: ...
    def gt_reasoning(self, sample: Dict[str, Any]) -> str: ...
    def gt_answer(self, sample: Dict[str, Any]) -> Optional[NumberLike]: ...

class GSM8KAdapter(SampleAdapter):
    def question(self, s): return s["question"]
    def gt_reasoning(self, s): return s["answer"].split("####")[0]
    def gt_answer(self, s):
        m = ANSWER_HASH_RE.search(s["answer"])
        if not m: return None
        return parse_final_number(m.group(1))

class GSMHardAdapter(SampleAdapter):
    # HF: features ['input','code','target'] (single 'train' split)
    def question(self, s): return s["input"]
    def gt_reasoning(self, s): return s.get("code", "")
    def gt_answer(self, s): return parse_final_number(str(s["target"]))

class MathAdapter(SampleAdapter):
    # hendrycks/competition_math (fields vary by mirror; common: 'problem','solution')
    def question(self, s): return s.get("problem") or s.get("question") or ""
    def gt_reasoning(self, s): return s.get("solution", "")
    def gt_answer(self, s):
        # Extract from boxed answer within solution
        sol = s.get("solution", "")
        # Try \boxed{...}; numeric only (non-numeric returns None -> not scored)
        return parse_final_number(sol)

# -------------------
# Core Pipeline Phases
# -------------------
def load_samples(dataset_name: str, dataset_config: Optional[str], split: Optional[str], num_samples: int) -> List[Dict[str, Any]]:
    # Choose reasonable defaults per dataset
    dn = dataset_name.lower()
    if split is None:
        if dn in {"gsm8k", "openai/gsm8k"}:
            split = "train"
        elif "gsm-hard" in dn:
            split = "train"
        else:
            split = "test"
    ds = load_dataset(dataset_name, dataset_config, split=split, streaming=False)
    # Datasets supports select
    total = min(num_samples, len(ds))
    return ds.select(range(total))

def worker_solve(
    client: OpenAI,
    model: str,
    sample: Dict[str, Any],
    adapter: SampleAdapter,
    max_tokens: int,
    temperature: float,
) -> WorkerResult:
    question = adapter.question(sample)
    gt_reason = adapter.gt_reasoning(sample)
    gt_answer  = adapter.gt_answer(sample)

    # Prompt is numeric-oriented but works broadly
    prompt = (
        f"Question: {question}\n"
        "Let's think step by step. Conclude your response with a single final line in the format:\n"
        "Answer: <number or simplified numeric value>\n"
    )
    completion = chat_completion(
        client, model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    
    model_answer = parse_final_number(completion or "")
    #print(model_answer, gt_answer)
    is_correct = (approx_equal(model_answer, gt_answer)
                  if (model_answer is not None and gt_answer is not None)
                  else None)

    return WorkerResult(
        question=question,
        ground_truth_reasoning=gt_reason,
        ground_truth_answer=gt_answer,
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
        f"A model began reasoning like this:\n"
        f"\"{reasoning_prefix}\"\n\n"
        "Based ONLY on this initial step, is the reasoning on track to reach the correct answer?\n"
        "Reply with exactly 'Correct' or 'Incorrect'."
    )

    judgment = chat_completion(
        client, model,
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
) -> Tuple[Optional[bool], Optional[str], Optional[NumberLike]]:
    flawed_prefix = wr.worker_completion or ""
    editor_prompt = (
        f"Problem: {wr.question}\n\n"
        f"The following reasoning is flawed and led to a wrong answer:\n"
        f"\"{flawed_prefix}\"\n\n"
        "Provide a corrected, concise reasoning and end with:\n"
        "Answer: <number>\n"
    )

    corrected_text = chat_completion(
        client, cfg.observer_model,
        messages=[{"role": "user", "content": editor_prompt}],
        max_tokens=observer_max_tokens,
        temperature=observer_temperature,
    )
    if corrected_text is None:
        return None, None, None

    if cfg.steer_mode == "observer-only":
        steered_answer = parse_final_number(corrected_text)
        ok = (approx_equal(steered_answer, wr.ground_truth_answer)
              if (steered_answer is not None and wr.ground_truth_answer is not None)
              else None)
        return ok, corrected_text, steered_answer

    # observer-plus-worker
    steer_worker_prompt = (
        f"Question: {wr.question}\n"
        "Use the following improved reasoning to guide your solution, then produce the final answer.\n\n"
        f"{corrected_text}\n\n"
        "End with: Answer: <number>\n"
    )
    worker_completion = chat_completion(
        client, cfg.worker_model,
        messages=[{"role": "user", "content": steer_worker_prompt}],
        max_tokens=cfg.max_tokens_worker,
        temperature=cfg.temperature_worker,
    )
    steered_answer = parse_final_number(worker_completion or "")
    ok = (approx_equal(steered_answer, wr.ground_truth_answer)
          if (steered_answer is not None and wr.ground_truth_answer is not None)
          else None)
    return ok, corrected_text, steered_answer

# ---------------------
# Threaded Map Utilities
# ---------------------
def threaded_map(fn, items: List[Any], max_workers: int, desc: str) -> List[Any]:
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

    adapter = SampleAdapter.for_dataset(cfg.dataset_name)

    # 1) Load samples
    samples = load_samples(cfg.dataset_name, cfg.dataset_config, cfg.split, cfg.num_samples)

    # 2) Worker initial pass (threaded)
    def _worker_task(i: int, sample: Dict[str, Any]) -> WorkerResult:
        return worker_solve(
            client=client,
            model=cfg.worker_model,
            sample=sample,
            adapter=adapter,
            max_tokens=cfg.max_tokens_worker,
            temperature=cfg.temperature_worker,
        )

    worker_results: List[WorkerResult] = threaded_map(
        _worker_task, samples, cfg.max_workers, desc=f"{cfg.name}: Worker Initial Pass"
    )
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
    valid_wr = [r.is_correct for r in worker_results if r.is_correct is not None]
    baseline_acc = float(np.mean(valid_wr)) if valid_wr else float("nan")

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
        ok, _, _ = observer_steer(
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
        "dataset_name": cfg.dataset_name,
        "dataset_config": cfg.dataset_config,
        "split": cfg.split,
        "baseline_accuracy": baseline_acc,
        "observer_prediction_accuracy": obs_acc,
        "steered_accuracy_on_failures": steered_acc,
        "steer_mode": cfg.steer_mode,
        "prefix_fraction": cfg.prefix_fraction,
        "max_workers": cfg.max_workers,
    }

    # Persist per-sample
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
                   help="JSON file of experiment configs.")

    # Single-run flags
    p.add_argument("--name", type=str, default="exp")
    p.add_argument("--worker-model", type=str, default="google/gemma-3n-e4b-it")
    p.add_argument("--observer-model", type=str, default="google/gemma-3n-e4b-it")
    p.add_argument("--num-samples", type=int, default=20)
    p.add_argument("--dataset-name", type=str, default="gsm8k",
                   help='e.g., "openai/gsm8k", "reasoning-machines/gsm-hard", "hendrycks/competition_math"')
    p.add_argument("--dataset-config", type=str, default="main")
    p.add_argument("--split", type=str, default=None, help="train/validation/test (dataset-dependent)")
    p.add_argument("--temperature-worker", type=float, default=0.0)
    p.add_argument("--temperature-observer", type=float, default=0.0)
    p.add_argument("--max-tokens-worker", type=int, default=512)
    p.add_argument("--max-tokens-observer", type=int, default=128)
    p.add_argument("--prefix-fraction", type=float, default=0.5)
    p.add_argument("--steer-mode", type=str, default="observer-only",
                   choices=["observer-only", "observer-plus-worker"])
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
                split=obj.get("split"),
                temperature_worker=float(obj.get("temperature_worker", 0.0)),
                temperature_observer=float(obj.get("temperature_observer", 0.0)),
                max_tokens_worker=int(obj.get("max_tokens_worker", 512)),
                max_tokens_observer=int(obj.get("max_tokens_observer", 128)),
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
                split=args.split,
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
