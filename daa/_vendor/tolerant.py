"""Tolerant Countdown scorer (geometry study) -- THE FROZEN DEFINITION. Do not edit.

Its sha256 (``scorer_sha256``) is pinned in ``geometry.tolerant_scorer.sha256`` and checked before
any bank generation and by ``tests/test_geometry_tolerant.py``. Its rules were designed on the
stored 3B slice-A completions only (the base and the 6 stored selected draws), never on B-D.

The user's definition (2026-10-16, replacing the as-written version, which is kept in
``tolerant_aswritten.py`` for sensitivity analysis only). A completion is tolerant-correct if

(a) it has an ``<answer>`` span whose content is a valid expression: each given number exactly
    once, no other numbers, evaluating to the target within 1e-5; or
(b) it has no valid ``<answer>`` span, and the LAST arithmetic expression-with-target in its text
    is valid and evaluates to the target.

A span that states a value different from the expression's real value (``... = 36`` for an
expression that evaluates to 30) never earns credit by itself.

How each phrase is implemented:

* Text is normalised first: ``×`` -> ``*``, ``÷`` -> ``/``, ``−`` -> ``-``, ``x`` between operands
  -> ``*``, and a list marker at the start of a line (``-``/``*``/``+`` bullet or ``3)``, followed
  by a space) is removed: a bullet is not a unary minus (stage 0b: ``- 51 + 68 + 10 + 19 = 148``
  read as arithmetic is 46, the target).
* An *equation* is a run of ``0-9 + - * / ( ) =``, spaces and tabs, split on ``=`` into sides;
  each side's ends are cleaned (surrounding spaces; leading/trailing ``*`` or ``/``, trailing
  ``+``/``-``; unmatched end parentheses). A side is a *stated value* if it is a plain integer,
  and an *expression* if it contains an operator or a parenthesis.
* An equation *earns credit* if one of its expressions uses each given number exactly once and no
  other number and evaluates to the target, AND every stated value in it equals the target.
* ``<answer>`` spans: closed tags, the content running from the LAST ``<answer>`` before each
  ``</answer>`` (so a mention like "in <answer> tags:" before the real answer does not swallow it,
  unlike the strict rule's non-greedy match). The content, after normalisation and with whitespace collapsed and a trailing period dropped, must
  consist only of equation characters; it is then one equation. (a) holds if ANY answer span
  earns credit.
* A *valid* ``<answer>`` span (for (b)'s condition) is one whose content is an equation with an
  expression using each given number exactly once and no other number, whatever its value: a
  committed answer in the right numbers is judged by (a) alone. A completion with no answer span,
  only prose or number-only answers (``<answer>76</answer>``), or wrong-number answers falls to (b).
* (b): the equations of the whole normalised text that contain a stated value equal to the target
  and at least one expression; the last of them (by position) must earn credit.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from daa._vendor.countdown_strict import TOLERANCE, safe_eval

GLYPHS = (("×", "*"), ("÷", "/"), ("−", "-"))
TIMES_X = re.compile(r"(?<=[\d)])(\s*)x(\s*)(?=[\d(])")
LIST_MARKER = re.compile(r"(?m)^([ \t]*)(?:[-*+]|\d+\))([ \t]+)")
SPAN = re.compile(r"[0-9+\-*/()= \t]+")
# The content after the LAST "<answer>" before each "</answer>": "the final answer in <answer> tags:
# <answer>(48 + 41) - 15</answer>" is one span with content "(48 + 41) - 15" (stage 0b; the strict
# rule's non-greedy match starts at the first "<answer>" and fails on such completions).
ANSWER_SPAN = re.compile(r"<answer>((?:(?!<answer>).)*?)</answer>", re.DOTALL)
NUMBER = re.compile(r"\d+")
PLAIN = re.compile(r"^-?\d+$")
OPERATOR = re.compile(r"[+\-*/()]")
_END_JUNK_LEFT = "*/ \t"
_END_JUNK_RIGHT = "*/+- \t"


def normalise(text: str, list_markers: bool = True) -> str:
    """``list_markers=False`` keeps line-start markers (only to count what the rule changes)."""
    for a, b in GLYPHS:
        text = text.replace(a, b)
    if list_markers:
        text = LIST_MARKER.sub(r"\1\2", text)
    return TIMES_X.sub(r"\1*\2", text)


def _trim_parens(piece: str) -> str:
    """Drop unmatched parentheses at the ends (repeatedly), leaving balanced inner ones."""
    while True:
        before = piece
        piece = piece.strip(" \t")
        depth, low = 0, 0
        for ch in piece:
            depth += ch == "("
            depth -= ch == ")"
            low = min(low, depth)
        if low < 0 and piece.startswith(")"):
            piece = piece[1:]
        elif depth > 0 and piece.startswith("("):
            piece = piece[1:]
        elif depth < 0 and piece.endswith(")"):
            piece = piece[:-1]
        elif depth > 0 and piece.endswith("("):
            piece = piece[:-1]
        if piece == before:
            return piece


def clean_piece(piece: str) -> str:
    prev = None
    while piece != prev:
        prev = piece
        piece = piece.lstrip(_END_JUNK_LEFT).rstrip(_END_JUNK_RIGHT)
        piece = _trim_parens(piece)
    return piece


def uses_numbers(piece: str, numbers: list[int]) -> bool:
    return sorted(int(n) for n in NUMBER.findall(piece)) == sorted(int(n) for n in numbers)


def evaluates_to(piece: str, target) -> bool:
    try:
        return abs(float(safe_eval(piece)) - float(target)) < TOLERANCE
    except Exception:
        return False


def sides(equation: str) -> tuple[list[str], list[float]]:
    """(expressions, stated values) of one equation."""
    exprs, stated = [], []
    for raw in equation.split("="):
        piece = clean_piece(raw)
        if not piece:
            continue
        compact = piece.replace(" ", "").replace("\t", "")
        if PLAIN.match(compact):
            stated.append(float(compact))
        elif OPERATOR.search(piece) and NUMBER.search(piece):
            exprs.append(piece)
    return exprs, stated


def earns_credit(equation: str, numbers: list[int], target) -> bool:
    exprs, stated = sides(equation)
    if any(abs(v - float(target)) >= TOLERANCE for v in stated):
        return False                        # states a value other than the target: never credited
    return any(uses_numbers(e, numbers) and evaluates_to(e, target) for e in exprs)


def answer_equations(text: str) -> list[str | None]:
    """Each closed <answer> span's content as one equation, or None if it is not one."""
    out = []
    for content in ANSWER_SPAN.findall(text or ""):
        c = " ".join(normalise(content).split()).rstrip(".").strip()
        out.append(c if c and SPAN.fullmatch(c) else None)
    return out


def is_valid_answer(equation: str | None, numbers: list[int]) -> bool:
    return equation is not None and any(uses_numbers(e, numbers) for e in sides(equation)[0])


def equations_with_target(text: str, target) -> list[str]:
    out = []
    for span in SPAN.findall(normalise(text or "")):
        exprs, stated = sides(span)
        if exprs and any(abs(v - float(target)) < TOLERANCE for v in stated):
            out.append(span)
    return out


def credit(text: str, numbers: list[int], target) -> dict:
    """``{"correct", "branch" ("a" | "b" | None), "equation"}`` -- the crediting equation, if any."""
    answers = answer_equations(text)
    for eq in answers:
        if eq is not None and earns_credit(eq, numbers, target):
            return {"correct": True, "branch": "a", "equation": eq}
    if any(is_valid_answer(eq, numbers) for eq in answers):
        return {"correct": False, "branch": None, "equation": None}
    eqs = equations_with_target(text, target)
    if eqs and earns_credit(eqs[-1], numbers, target):
        return {"correct": True, "branch": "b", "equation": eqs[-1]}
    return {"correct": False, "branch": None, "equation": None}


def is_tolerant_correct(text: str, numbers: list[int], target) -> bool:
    return credit(text, numbers, target)["correct"]


def scorer_sha256() -> str:
    """sha256 of this file's bytes: the frozen definition, written into every manifest."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
