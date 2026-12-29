"""
src/prm_judge.py - PRM judge prompt construction, parsing, and step scoring.
"""
from typing import Any, Callable
import re

from .utils import make_hf_judge_fn

JudgeFn = Callable[[str], dict]
# judge_fn(judge_prompt) -> {"text": str, "num_tokens": int}


def build_prm_judge_prompt(question: str, preceding_steps: list[str], current_step: str) -> str:
    """
    Builds the verification prompt for the PRM judge to classify current_step
    as VALID or INVALID given the problem question and preceding_steps.
    
    Judge Semantics (Local Validity):
    The judge evaluates current_step ASSUMING ALL PRECEDING STEPS ARE CORRECT.
    A step is VALID if its arithmetic is sound and it follows logically from the
    problem statement plus preceding steps as written. An error in an earlier step
    does NOT make subsequent steps invalid by itself.
    
    Autograder Literal Checks:
    - Preceding steps are rendered as 'Step 1: <text>', 'Step 2: <text>', ... in order.
    - The current step is rendered with the label 'Current Step:'.
    - The prompt contains the phrase 'assume all preceding steps are correct' (case-insensitive).
    - The prompt contains the literal strings 'Verdict: VALID', 'Verdict: INVALID', and 'Rationale:'.
    - With an empty preceding_steps list, the prompt states '(no preceding steps)'.
    """
    prefix = "\n".join(f"Step {i}: {step}" for i, step in enumerate(preceding_steps, 1))
    return ("Check only the Current Step for mathematical and logical validity. "
            "Assume all preceding steps are correct, even if you spot an earlier error. "
            "A current step is valid if it follows from the problem and preceding steps as written. "
            "Do not reject a locally correct step because of an earlier error. "
            "Return exactly one verdict and a brief explanation.\n\n"
            f"Question: {question}\nPreceding Steps:\n{prefix or '(no preceding steps)'}\n"
            f"Current Step: {current_step}\n\n"
            "Your first line must be exactly one of: Verdict: VALID; Verdict: INVALID. "
            "Choose one, do not repeat both. Your second line must start with Rationale: "
            "and give one concise sentence.")


def parse_judge_decision(judge_output: str) -> tuple[float, str]:
    r"""
    Parses the judge model's raw text completion into (score, rationale).
    
    Rules:
      1. If a line matches /verdict\s*:\s*\**\s*(VALID|INVALID)\b/i, use it.
         If several exist, use the first.
      2. Otherwise, if standalone word INVALID or phrase 'NOT VALID' appears
         (case-insensitive, word boundaries) -> -1.0.
      3. Otherwise, if standalone word VALID appears -> +1.0.
      4. Otherwise -> -1.0 (unparseable defaults to INVALID).
      
    Warning: A naive '"VALID" in text' check is wrong because "INVALID" contains "VALID".
    
    Rationale: Text after 'Rationale:' up to the first sentence end (".", "!", or "?"
    followed by whitespace or end of string, so decimals like "2.5" are not split),
    or a newline, whichever comes first, stripped. If absent, returns empty string "".
    """
    output = judge_output if isinstance(judge_output, str) else ""
    verdict = re.search(r"(?im)^\s*verdict\s*:\s*\**\s*(VALID|INVALID)\b", output)
    if verdict:
        score = 1.0 if verdict.group(1).upper() == "VALID" else -1.0
    elif re.search(r"(?i)\bINVALID\b|\bNOT\s+VALID\b", output):
        score = -1.0
    elif re.search(r"(?i)\bVALID\b", output):
        score = 1.0
    else:
        score = -1.0
    rationale_match = re.search(r"(?i)\bRationale\s*:\s*([^\r\n]*)", output)
    rationale = rationale_match.group(1).strip() if rationale_match else ""
    sentence_end = re.search(r"[.!?](?=\s|$)", rationale)
    if sentence_end:
        rationale = rationale[:sentence_end.end()].strip()
    return score, rationale


def score_path(
    judge_model: Any = None, 
    judge_tokenizer: Any = None, 
    question: str = "", 
    candidate: dict[str, Any] | None = None, 
    judge_fn: JudgeFn | None = None
) -> dict[str, Any]:
    """
    Sequentially scores each step in candidate["steps"] using judge_fn.
    Step t is judged with preceding_steps = steps[:t].
    
    The student's code MUST call build_prm_judge_prompt to build the string passed to judge_fn,
    and MUST call parse_judge_decision on the returned text.
    
    Returns:
      step_scores, rationales, judge_calls, judge_tokens
    """
    steps = (candidate or {}).get("steps", [])
    judge = judge_fn or make_hf_judge_fn(judge_model, judge_tokenizer)
    scores, rationales, tokens = [], [], 0
    for index, step in enumerate(steps):
        result = judge(build_prm_judge_prompt(question, steps[:index], step))
        score, rationale = parse_judge_decision(result["text"])
        scores.append(score)
        rationales.append(rationale)
        tokens += result["num_tokens"]
    return {"step_scores": scores, "rationales": rationales,
            "judge_calls": len(steps), "judge_tokens": tokens}
