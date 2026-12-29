"""
src/extraction.py - Step and answer extraction utilities.
"""
import re


def parse_steps(completion_text: str) -> list[str]:
    """
    Parses completion text and returns a list of individual step strings.
    Must tolerate markdown decoration around labels (e.g. '**Step 1:**', '### Step 2:')
    and strip leftover '*' or '#' from captured text.
    """
    if not completion_text or not isinstance(completion_text, str):
        return []

    marker = re.compile(r"(?im)^\s*[#*`\s]*Step\s*\d+\s*[:.]?\s*[*`]*\s*")
    answer = re.compile(r"(?im)^\s*[#*`\s]*Final\s+Answer\b")
    found = list(marker.finditer(completion_text))
    steps = []
    for index, match in enumerate(found):
        end = found[index + 1].start() if index + 1 < len(found) else len(completion_text)
        final = answer.search(completion_text, match.end(), end)
        if final:
            end = final.start()
        value = completion_text[match.end():end].strip().strip("*#` ").strip()
        if value:
            steps.append(value)
    return steps


def extract_answer(completion_text: str) -> int | None:
    """
    Extracts the final numeric integer from the completion.

    Required Behaviors:
      - 'Final Answer: 18' -> 18
      - 'Final Answer: $1,234' -> 1234
      - 'Final Answer: 18.00' -> 18
      - 'Final Answer: 18.5' -> None (non-integer)
      - 'Final Answer: -5' -> -5
      - 'Final Answer: 18 dollars.' -> 18
      - '**Final Answer:** 18' -> 18
      - 'final answer 18' (case-insensitive, colon optional) -> 18
      - Multiple 'Final Answer' lines -> use the LAST one
      - No 'Final Answer' present -> None
      - Empty string or None-like garbage -> None, and never raise
    """
    if not isinstance(completion_text, str):
        return None
    labels = list(re.finditer(r"(?i)\bfinal\s+answer\b\s*\**\s*:?\s*\**\s*", completion_text))
    if not labels:
        return None
    tail = completion_text[labels[-1].end():]
    match = re.match(r"\s*\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?!\d|,|\.\d)", tail)
    if not match:
        return None
    number = match.group(1).replace(",", "")
    try:
        if "." in number:
            whole, fraction = number.split(".", 1)
            if any(ch != "0" for ch in fraction):
                return None
            return int(whole)
        return int(number)
    except ValueError:
        return None
