"""Per-completion scores: STRICT (RandOpt's train rule), TOLERANT (the frozen geometry scorer), parse_ok, truncated.

Both scorers are the copied thicket-coverage files in ``daa/_vendor`` (PROVENANCE.md). As in thicket-coverage's
Countdown runs, neither scorer looks at the finish reason; ``truncated`` (finish_reason == "length") is its own
column. ``parse_ok`` = a non-empty last ``<answer>`` (the geometry study's ``valid``).
"""

from __future__ import annotations

from daa._vendor import countdown_strict, tolerant

FINISH_LENGTH = "length"


def strict(completion: str, numbers, target) -> bool:
    return bool(countdown_strict.is_correct(completion, list(numbers), target))


def tolerant_correct(completion: str, numbers, target) -> bool:
    return bool(tolerant.is_tolerant_correct(completion, list(numbers), target))


def parse_ok(completion: str) -> bool:
    last = countdown_strict.last_answer(completion)
    return bool(last and last.strip())


def score(completion: str, finish_reason: str, numbers, target) -> dict:
    return {"correct_strict": strict(completion, numbers, target),
            "correct_tolerant": tolerant_correct(completion, numbers, target),
            "parse_ok": parse_ok(completion),
            "truncated": finish_reason == FINISH_LENGTH}


def reward_strict(completion: str, numbers, target) -> float:
    """GRPO reward: STRICT, binary, no partial format credit."""
    return 1.0 if strict(completion, numbers, target) else 0.0
