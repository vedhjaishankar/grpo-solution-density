"""Countdown answer checking, ported from RandOpt (``utils/reward_score/countdown.py``,
``answer_reward_function``, commit 4000d34).

A completion is correct when its LAST ``<answer>...</answer>`` holds an arithmetic
expression that uses every given number exactly once and evaluates to the target
(within 1e-5). As in RandOpt:

* only digits, ``+ - * / ( )``, spaces and ``=`` are allowed inside the tags;
* if the answer contains ``=``, exactly one side must use exactly the given numbers,
  and that side is the one evaluated (so ``44 + 19 + 35 = 98`` counts);
* anything that fails to parse or evaluate is incorrect.

One deliberate difference: RandOpt calls ``eval``. Because ``*`` is allowed, ``**`` is
too, and a completion like ``9**9**9**9`` would hang the scorer. Here a small AST
evaluator gives the same result as ``eval`` for ``+ - * / **``, unary signs and
parentheses, but refuses (scores incorrect) a power whose exponent exceeds
``MAX_EXPONENT`` in magnitude or whose base exceeds ``MAX_POWER_BASE``. Results on any
ordinary answer are unchanged; ``tests/test_landscape.py`` checks agreement with
``eval`` on a set of expressions.
"""

from __future__ import annotations

import ast
import operator
import re

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
ALLOWED_CHARS = re.compile(r"^[0-9+\-*/()= ]+$")
FORMULA_CHARS = re.compile(r"^[0-9+\-*/() ]+$")
TOLERANCE = 1e-5
MAX_EXPONENT = 64
MAX_POWER_BASE = 10**6

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class _Refused(ValueError):
    pass


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > MAX_EXPONENT or abs(left) > MAX_POWER_BASE):
            raise _Refused("power too large to evaluate safely")
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    raise _Refused(f"unsupported expression node {type(node).__name__}")


def safe_eval(expression: str):
    """``eval`` restricted to integer arithmetic; raises on anything else.

    Leading spaces and tabs are stripped first, as ``eval`` does for a string (and
    ``ast.parse`` does not): ``<answer> (1 + 2) / 3 </answer>`` is the prompt's own example.
    """
    return _eval(ast.parse(expression.lstrip(" \t"), mode="eval"))


def last_answer(completion: str) -> str | None:
    """Content of the last ``<answer>`` tag pair, or None when there is none."""
    matches = ANSWER_RE.findall(completion or "")
    return matches[-1] if matches else None


def is_correct(completion: str, numbers: list[int], target) -> bool:
    """RandOpt's ``answer_reward_function(...) == 1.0``."""
    answer = last_answer(completion)
    if not answer or not ALLOWED_CHARS.match(answer):
        return False
    if "=" in answer:
        sides = [s.strip() for s in answer.split("=") if s.strip()]
        matching = [s for s in sides if FORMULA_CHARS.match(s)
                    and sorted(int(n) for n in re.findall(r"\d+", s)) == sorted(numbers)]
        if len(matching) != 1:
            return False
        answer = matching[0]
    if sorted(int(n) for n in re.findall(r"\d+", answer)) != sorted(numbers):
        return False
    try:
        return abs(float(safe_eval(answer)) - float(target)) < TOLERANCE
    except Exception:
        return False


# ── RandOpt's TEST-accuracy rule ─────────────────────────────────────────────
# ``is_correct`` above is RandOpt's TRAIN reward (answer_reward_function). Its test
# accuracy goes through another path: randopt.py ``evaluate_base_model`` ->
# ``CountdownHandler.extract_answer_for_voting`` -> ``is_voted_answer_correct``
# (data_handlers/countdown.py, commit 4000d34). It differs from the train rule in that
# the last <answer>'s content is whitespace-stripped before the character check (so a
# leading newline or tab passes), any number above 1000 rejects the answer, and the
# value is rounded to an integer when within 1e-9 of one before the 1e-5 comparison.
# ``safe_eval`` replaces ``eval`` as above.
MAX_FORMULA_NUMBER = 10**3
INTEGER_SNAP = 1e-9


def randopt_test_answer(completion: str, numbers: list[int]) -> tuple[str, bool, str | None]:
    """``extract_answer_for_voting``: (numeric result string, is_valid, reject reason)."""
    matches = ANSWER_RE.findall(completion or "")
    formula = matches[-1].strip() if matches else ""
    if not formula:
        return "", False, "no_answer"
    if not ALLOWED_CHARS.match(formula):
        return "", False, "invalid_chars"
    expected = sorted(numbers)
    if "=" in formula:
        sides = [s.strip() for s in formula.split("=") if s.strip()]
        matching = [s for s in sides if FORMULA_CHARS.match(s)
                    and sorted(int(n) for n in re.findall(r"\d+", s)) == expected]
        if len(matching) != 1:
            return "", False, "invalid_equation"
        formula = matching[0]
    used = [int(n) for n in re.findall(r"\d+", formula)]
    if any(n > MAX_FORMULA_NUMBER for n in used):
        return "", False, "number_too_large"
    valid = sorted(used) == expected
    try:
        result = safe_eval(formula)
        result_str = str(int(round(result))) if abs(result - round(result)) < INTEGER_SNAP else str(result)
    except Exception:
        return "", False, "eval_error"
    return (result_str, True, None) if valid else (result_str, False, "wrong_numbers")


def randopt_test_correct(completion: str, numbers: list[int], target) -> bool:
    """RandOpt's base-model test accuracy for one completion."""
    answer, valid, _ = randopt_test_answer(completion, numbers)
    if not valid or not answer:
        return False
    try:
        return abs(float(answer) - float(target)) < TOLERANCE
    except ValueError:
        return False
