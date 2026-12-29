"""Run the 50-question benchmark on a machine with two CUDA GPUs.

Usage: python run_all.py [--limit 50] [--no-resume]
Results are checkpointed after each problem. The four required output files are
written only after all 50 problems have completed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from src.generation import compute_majority_vote, run_greedy, run_self_consistency
from src.prm_judge import score_path
from src.search import run_compute_matched_self_consistency, select_best_path
from src.utils import load_models, save_aggregation_ablation, save_results_summary, save_sc_scaling_curve, set_seed_for_problem


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "gsm8k_test_50.jsonl"
OUTPUT = ROOT / "outputs"
PER_PROBLEM = OUTPUT / "per_problem.jsonl"
METHODS = [
    ("Greedy (N=1)", "greedy"),
    ("Self-Consistency (N=5)", "sc5"),
    ("Compute-Matched SC (N=15)", "sc15"),
    ("PRM Best-of-5 (min)", "min"),
    ("PRM Best-of-5 (product)", "product"),
    ("PRM Best-of-5 (step_penalty, lambda=2.0)", "step_penalty_2.0"),
]
STRATEGIES = [("min", None), ("product", None)] + [("step_penalty", x) for x in (0.0, 0.5, 2.0)]


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def evaluate_problem(problem: dict, index: int, models: tuple) -> dict:
    gen_model, gen_tokenizer, judge_model, judge_tokenizer = models
    set_seed_for_problem(index)
    question = problem["question"]
    greedy = run_greedy(gen_model, gen_tokenizer, question)
    sc5 = run_self_consistency(gen_model, gen_tokenizer, question, n=5)

    scored = []
    judge_calls = judge_tokens = 0
    judge_time = 0.0
    for candidate in sc5["candidates"]:
        started = perf_counter()
        result = score_path(judge_model, judge_tokenizer, question, candidate)
        judge_time += perf_counter() - started
        judge_calls += result["judge_calls"]
        judge_tokens += result["judge_tokens"]
        scored.append({**candidate, "step_scores": result["step_scores"],
                       "rationales": result["rationales"]})

    selected = {}
    selection_times = {}
    for strategy, lam in STRATEGIES:
        key = strategy if lam is None else f"step_penalty_{lam:.1f}"
        started = perf_counter()
        selected[key] = select_best_path(scored, strategy, 2.0 if lam is None else lam)
        selection_times[key] = perf_counter() - started

    sc15_extra = run_compute_matched_self_consistency(
        gen_model, gen_tokenizer, question, target_calls=15,
        existing_candidates=sc5["candidates"])
    all_candidates = sc15_extra["candidates"]
    if len(all_candidates) != 15:
        raise RuntimeError("Expected exactly 15 candidates")
    predictions = {"greedy": greedy["answer"], "sc5": sc5["answer"],
                   "sc15": sc15_extra["answer"]}
    predictions.update({key: path["answer"] for key, path in selected.items()})

    return {
        "id": problem["id"], "question": question,
        "ground_truth_answer": problem["ground_truth_answer"],
        "greedy": {key: greedy[key] for key in ("completion", "steps", "answer", "generated_tokens")},
        "candidates": [scored[i] if i < 5 else all_candidates[i] for i in range(15)],
        "selected": {key: {"answer": path["answer"], "path_score": path["path_score"],
                            "num_tied": path["num_tied"]} for key, path in selected.items()},
        "predictions": predictions,
        "cost": {"greedy_gen_tokens": greedy["generated_tokens"],
                 "sc5_gen_tokens": sc5["generated_tokens"],
                 "sc15_extra_gen_tokens": sc15_extra["generated_tokens"],
                 "judge_calls": judge_calls, "judge_tokens": judge_tokens,
                 "greedy_time_seconds": greedy["time_seconds"],
                 "sc5_time_seconds": sc5["time_seconds"],
                 "sc15_extra_time_seconds": sc15_extra["time_seconds"],
                 "judge_time_seconds": judge_time,
                 "selection_time_seconds": selection_times},
    }


def summarize(rows: list[dict]) -> None:
    count = len(rows)
    if count != 50:
        raise ValueError("The final benchmark artifacts require all 50 problems")
    truth = [row["ground_truth_answer"] for row in rows]
    summary = []
    for method, key in METHODS:
        prm = key in {"min", "product", "step_penalty_2.0"}
        generation_calls = count * (1 if key == "greedy" else 15 if key == "sc15" else 5)
        judge_calls = sum(row["cost"]["judge_calls"] for row in rows) if prm else 0
        gen_tokens = sum(
            row["cost"]["greedy_gen_tokens"] if key == "greedy" else
            row["cost"]["sc5_gen_tokens"] + (row["cost"]["sc15_extra_gen_tokens"] if key == "sc15" else 0)
            for row in rows)
        judge_tokens = sum(row["cost"]["judge_tokens"] for row in rows) if prm else 0
        elapsed = sum(
            row["cost"]["greedy_time_seconds"] if key == "greedy" else
            row["cost"]["sc5_time_seconds"] +
            (row["cost"]["sc15_extra_time_seconds"] if key == "sc15" else 0) +
            (row["cost"]["judge_time_seconds"] + row["cost"]["selection_time_seconds"][key] if prm else 0)
            for row in rows)
        summary.append({"Method": method,
                        "Accuracy (%)": 100 * sum(row["predictions"][key] == gold for row, gold in zip(rows, truth)) / count,
                        "Generation Calls": generation_calls, "Judge Calls": judge_calls,
                        "Total LLM Calls": generation_calls + judge_calls,
                        "Avg Gen Tokens / Problem": gen_tokens / count,
                        "Avg Judge Tokens / Problem": judge_tokens / count,
                        "Total Time (s)": elapsed})

    ablation = []
    for strategy, lam in STRATEGIES:
        key = strategy if lam is None else f"step_penalty_{lam:.1f}"
        ablation.append({"Strategy": strategy, "Lambda": lam,
                         "Accuracy (%)": 100 * sum(row["predictions"][key] == gold for row, gold in zip(rows, truth)) / count,
                         "Tie Rate (%)": 100 * sum(row["selected"][key]["num_tied"] > 1 for row in rows) / count})

    curve = []
    for n in range(1, 16):
        answers = [compute_majority_vote([c["answer"] for c in row["candidates"][:n]]) for row in rows]
        curve.append({"N": n, "Accuracy (%)": 100 * sum(a == g for a, g in zip(answers, truth)) / count,
                      "Avg Gen Tokens / Problem": sum(sum(c["num_tokens"] for c in row["candidates"][:n]) for row in rows) / count})
    assert curve[4]["Accuracy (%)"] == summary[1]["Accuracy (%)"]
    assert curve[14]["Accuracy (%)"] == summary[2]["Accuracy (%)"]
    save_results_summary(summary, str(OUTPUT / "results_summary.json"))
    save_aggregation_ablation(ablation, str(OUTPUT / "aggregation_ablation.json"))
    save_sc_scaling_curve(curve, str(OUTPUT / "sc_scaling_curve.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=50, help="Number of problems to run (for debugging)")
    parser.add_argument("--no-resume", action="store_true", help="Start a fresh run")
    args = parser.parse_args()
    problems = _read_jsonl(DATA)
    if len(problems) != 50:
        raise ValueError("Expected the fixed 50-problem dataset")
    OUTPUT.mkdir(exist_ok=True)
    if args.no_resume:
        PER_PROBLEM.unlink(missing_ok=True)
    rows = _read_jsonl(PER_PROBLEM) if PER_PROBLEM.exists() else []
    completed = {row["id"] for row in rows}
    pending = [(i, p) for i, p in enumerate(problems[:args.limit]) if p["id"] not in completed]
    if pending:
        try:
            import torch
        except ImportError as exc:
            raise SystemExit("PyTorch is required. Run this script in the Kaggle GPU environment.") from exc
        gpu_gib = [torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
                   for i in range(torch.cuda.device_count())]
        enough_dual = len(gpu_gib) >= 2 and gpu_gib[0] >= 4 and gpu_gib[1] >= 7
        enough_single = len(gpu_gib) == 1 and gpu_gib[0] >= 12
        if not (enough_dual or enough_single):
            raise SystemExit(f"Insufficient GPU memory for the prescribed models: {gpu_gib} GiB. "
                             "Use Kaggle GPU T4x2 or an equivalent accelerator.")
        models = load_models()
        with PER_PROBLEM.open("a", encoding="utf-8") as output:
            for index, problem in pending:
                row = evaluate_problem(problem, index, models)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                rows.append(row)
                print(f"Completed {index + 1}/50: {problem['id']}", flush=True)
    indexed = {row["id"]: row for row in rows}
    if all(problem["id"] in indexed for problem in problems):
        summarize([indexed[problem["id"]] for problem in problems])
        print("Wrote all four benchmark artifacts.")
    else:
        print(f"Checkpointed {len(indexed)}/50 problems; rerun to finish.")


if __name__ == "__main__":
    main()
