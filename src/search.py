"""
src/search.py - Path aggregation, Best-of-N search, and compute-matched search.
"""
from typing import Any, Callable
from time import perf_counter

from .generation import compute_majority_vote, run_self_consistency
from .prm_judge import score_path

GenerateFn = Callable[[str, int, dict], list[dict]]
JudgeFn = Callable[[str], dict]


def aggregate_path_score(
    step_scores: list[float], 
    strategy: str = "min", 
    penalty_lambda: float = 2.0
) -> float:
    """
    Aggregates a list of step scores (+1.0 or -1.0) into a scalar trajectory score.
    
    Rules:
      - An empty list returns -1.0 for every strategy.
      - 'min': min(step_scores).
      - 'product': p_t = clamp((r_t + 1)/2, 0.01, 0.99); returns the raw product.
      - 'step_penalty': mean(step_scores) - penalty_lambda * count(r_t == -1.0).
      - An unknown strategy raises ValueError.
    """
    if strategy not in {"min", "product", "step_penalty"}:
        raise ValueError(f"Unknown aggregation strategy: {strategy}")
    if not step_scores:
        return -1.0
    if strategy == "min":
        return float(min(step_scores))
    if strategy == "product":
        product = 1.0
        for score in step_scores:
            product *= max(0.01, min(0.99, (score + 1.0) / 2.0))
        return product
    return sum(step_scores) / len(step_scores) - penalty_lambda * sum(s == -1.0 for s in step_scores)


def select_best_path(
    candidate_paths: list[dict[str, Any]], 
    aggregation_strategy: str = "min", 
    penalty_lambda: float = 2.0
) -> dict[str, Any]:
    """
    Selects the winning candidate path from candidate_paths.
    
    Input Dictionary Contract:
      Each candidate dictionary in candidate_paths must contain 'step_scores' (list[float])
      and 'answer' (int | None). Any other keys present in the candidate dictionary
      are passed through unchanged in the returned copy.
    
    Selection & Tie-Breaking Rules:
      1. Compute path_score for each candidate with aggregate_path_score.
         A candidate with an empty step_scores list gets -1.0.
      2. Eligibility: if at least one candidate has a non-None answer, candidates
         with answer=None are excluded. If all answers are None, all remain eligible.
      3. Find maximum path_score among eligible candidates (tolerance 1e-9).
         The tied set is all eligible candidates within tolerance of the maximum.
      4. If the tied set has more than one candidate, compute compute_majority_vote
         over their answers. Return the lowest-index candidate in the tied set whose
         answer equals the vote. If the vote is None, return the lowest-index tied candidate.
      5. Returns a shallow COPY of the chosen dict with two added keys:
         'path_score' (float) and 'num_tied' (int, size of the tied set).
         Does not mutate the inputs.
    """
    if not candidate_paths:
        raise ValueError("candidate_paths must not be empty")
    eligible = [(i, path, aggregate_path_score(path["step_scores"], aggregation_strategy, penalty_lambda))
                for i, path in enumerate(candidate_paths)]
    if any(path.get("answer") is not None for _, path, _ in eligible):
        eligible = [entry for entry in eligible if entry[1].get("answer") is not None]
    best = max(score for _, _, score in eligible)
    tied = [entry for entry in eligible if abs(entry[2] - best) <= 1e-9]
    vote = compute_majority_vote([path.get("answer") for _, path, _ in tied])
    chosen = next((entry for entry in tied if entry[1].get("answer") == vote), tied[0])
    return {**chosen[1], "path_score": chosen[2], "num_tied": len(tied)}


def run_prm_best_of_n(
    model: Any = None, 
    judge_model: Any = None, 
    gen_tokenizer: Any = None, 
    judge_tokenizer: Any = None, 
    question: str = "", 
    n: int = 5, 
    aggregation_strategy: str = "min", 
    penalty_lambda: float = 2.0, 
    candidates: list[dict[str, Any]] | None = None, 
    generate_fn: GenerateFn | None = None, 
    judge_fn: JudgeFn | None = None
) -> dict[str, Any]:
    """
    Executes PRM-guided Best-of-N search over reasoning trajectories.
    
    If candidates is provided (shared candidate pool), does NOT sample new candidates
    (generation_calls = 0, generated_tokens = 0). Provided candidates use the
    run_self_consistency candidate format (at minimum 'steps' and 'answer').
    Otherwise, samples n candidates using run_self_consistency.
    
    Scores each candidate's steps using score_path.
    Selects the winning candidate via select_best_path.
    
    Returns:
      selected, answer, candidates [each augmented with step_scores, rationales],
      generation_calls, judge_calls, generated_tokens, judge_tokens, time_seconds
    """
    started = perf_counter()
    sampled = (run_self_consistency(model, gen_tokenizer, question, n, generate_fn=generate_fn)
               if candidates is None else None)
    pool = sampled["candidates"] if sampled is not None else candidates
    scored, judge_calls, judge_tokens = [], 0, 0
    for candidate in pool:
        verdicts = score_path(judge_model, judge_tokenizer, question, candidate, judge_fn)
        scored.append({**candidate, "step_scores": verdicts["step_scores"],
                       "rationales": verdicts["rationales"]})
        judge_calls += verdicts["judge_calls"]
        judge_tokens += verdicts["judge_tokens"]
    selected = select_best_path(scored, aggregation_strategy, penalty_lambda)
    return {"selected": selected, "answer": selected.get("answer"), "candidates": scored,
            "generation_calls": sampled["generation_calls"] if sampled else 0,
            "judge_calls": judge_calls,
            "generated_tokens": sampled["generated_tokens"] if sampled else 0,
            "judge_tokens": judge_tokens, "time_seconds": perf_counter() - started}


def run_compute_matched_self_consistency(
    model: Any = None, 
    tokenizer: Any = None, 
    question: str = "", 
    target_calls: int = 15, 
    temperature: float = 0.7, 
    existing_candidates: list[dict[str, Any]] | None = None, 
    generate_fn: GenerateFn | None = None
) -> dict[str, Any]:
    """
    Executes compute-matched Self-Consistency aggregating target_calls paths.
    If existing_candidates are supplied, samples only the deficit:
    target_calls - len(existing_candidates). Returned candidates = existing_candidates followed by new samples, in sampling order.
    
    Returns:
      candidates, answer, generation_calls (new samples only), total_samples,
      generated_tokens (new samples only), time_seconds
    """
    if target_calls < 0:
        raise ValueError("target_calls must be nonnegative")
    started = perf_counter()
    existing = list(existing_candidates or [])
    if len(existing) > target_calls:
        raise ValueError("existing_candidates exceeds target_calls")
    deficit = max(0, target_calls - len(existing))
    new = (run_self_consistency(model, tokenizer, question, deficit, temperature, generate_fn)
           if deficit else {"candidates": [], "generated_tokens": 0})
    all_candidates = existing + new["candidates"]
    return {"candidates": all_candidates,
            "answer": compute_majority_vote([c.get("answer") for c in all_candidates]),
            "generation_calls": deficit, "total_samples": len(all_candidates),
            "generated_tokens": new["generated_tokens"],
            "time_seconds": perf_counter() - started}
