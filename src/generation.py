"""
src/generation.py - Prompt formatting and baseline generation routines.
"""
from typing import Any, Callable
from time import perf_counter

from .extraction import extract_answer, parse_steps
from .utils import GREEDY_GEN_KWARGS, SAMPLING_GEN_KWARGS, make_hf_generate_fn

GenerateFn = Callable[[str, int, dict], list[dict]]
# generate_fn(raw_prompt, num_samples, gen_kwargs) -> list of {"text": str, "num_tokens": int}
# gen_kwargs carries do_sample/temperature/top_p/top_k/repetition_penalty/max_new_tokens


def format_step_prompt(question: str) -> str:
    """
    Formats the raw problem question into a prompt that instructs the 
    model to emit numbered steps ('Step 1: ...') and 'Final Answer: <int>'.
    
    Returns a raw instruction string (no chat template applied).
    """
    return ("Solve the math problem. Write one deduction per numbered line using exactly "
            "'Step 1: ...', 'Step 2: ...', and so on. Show arithmetic explicitly. "
            "End with exactly one line 'Final Answer: <integer>'. "
            "Use plain text, no markdown, LaTeX, boxes, or extra text after the final answer.\n\n"
            f"Question: {question}\n\nSolution:\n")


def compute_majority_vote(answers: list[int | None]) -> int | None:
    """
    Given a list of extracted answers, returns the majority answer.
    Ignores None values. Breaks ties deterministically in favor of the answer
    that appeared earliest in the list.
    """
    counts = {}
    for answer in answers:
        if answer is not None:
            counts[answer] = counts.get(answer, 0) + 1
    return max(counts, key=counts.get) if counts else None


def run_greedy(
    model: Any = None, 
    tokenizer: Any = None, 
    question: str = "", 
    generate_fn: GenerateFn | None = None
) -> dict[str, Any]:
    """
    Executes greedy decoding for a single question.
    Calls generate_fn with num_samples=1 and gen_kwargs containing do_sample=False,
    temperature=None, top_p=None, top_k=None.
    
    Returns:
      prompt, completion, steps, answer, generation_calls, generated_tokens, time_seconds
    """
    started = perf_counter()
    prompt = format_step_prompt(question)
    generator = generate_fn or make_hf_generate_fn(model, tokenizer)
    result = generator(prompt, 1, dict(GREEDY_GEN_KWARGS))[0]
    completion = result["text"]
    return {"prompt": prompt, "completion": completion, "steps": parse_steps(completion),
            "answer": extract_answer(completion), "generation_calls": 1,
            "generated_tokens": result["num_tokens"], "time_seconds": perf_counter() - started}


def run_self_consistency(
    model: Any = None, 
    tokenizer: Any = None, 
    question: str = "", 
    n: int = 5, 
    temperature: float = 0.7, 
    generate_fn: GenerateFn | None = None
) -> dict[str, Any]:
    """
    Samples n diverse reasoning trajectories and aggregates candidate answers via majority vote.
    
    Returns:
      candidates [each: completion, steps, answer, num_tokens], answer, 
      generation_calls, generated_tokens, time_seconds
    """
    if n < 0:
        raise ValueError("n must be nonnegative")
    started = perf_counter()
    generator = generate_fn or make_hf_generate_fn(model, tokenizer)
    kwargs = dict(SAMPLING_GEN_KWARGS)
    kwargs["temperature"] = temperature
    outputs = generator(format_step_prompt(question), n, kwargs) if n else []
    candidates = [{"completion": out["text"], "steps": parse_steps(out["text"]),
                   "answer": extract_answer(out["text"]), "num_tokens": out["num_tokens"]}
                  for out in outputs]
    return {"candidates": candidates,
            "answer": compute_majority_vote([c["answer"] for c in candidates]),
            "generation_calls": len(candidates),
            "generated_tokens": sum(c["num_tokens"] for c in candidates),
            "time_seconds": perf_counter() - started}
