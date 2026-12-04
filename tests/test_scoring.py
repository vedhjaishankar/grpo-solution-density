"""Hand cases for STRICT / TOLERANT / parse_ok / truncated and the GRPO reward."""

from __future__ import annotations

import pytest

from daa import scoring as S

N, T = [44, 19, 35], 98


@pytest.mark.parametrize("text,strict", [
    ("<answer> 44 + 19 + 35 </answer>", True),
    ("<answer>44+19+35</answer>", True),
    ("<answer> 44 + 19 + 35 = 98 </answer>", True),           # one side uses the numbers
    ("<answer>\n44 + 19 + 35\n</answer>", False),             # train rule: newlines fail the character check
    ("<answer> 44 + 19 </answer>", False),                    # not every number used
    ("<answer> 44 + 19 + 35 + 35 </answer>", False),          # a number reused
    ("<answer> 44 * 2 + 10 </answer>", False),                # numbers not from the list
    ("<answer> (1 + 2) / 3 </answer> then <answer> 44 + 19 + 35 </answer>", True),   # last answer counts
    ("<answer> 44 + 19 + 35 </answer> and <answer> 1 </answer>", False),
    ("no tags 44 + 19 + 35", False),
    ("<answer></answer>", False),
    ("<answer> __import__('os') </answer>", False),
])
def test_strict(text, strict):
    assert S.strict(text, N, T) is strict
    assert S.reward_strict(text, N, T) == (1.0 if strict else 0.0)


def test_tolerant_accepts_what_strict_accepts_and_more():
    ok = "<answer> 44 + 19 + 35 </answer>"
    assert S.tolerant_correct(ok, N, T)
    # the frozen tolerant scorer collapses whitespace inside the span; the train rule does not
    nl = "<answer>\n44 + 19 + 35\n</answer>"
    assert S.tolerant_correct(nl, N, T) and not S.strict(nl, N, T)
    # (b): no valid answer span, the last expression-with-target in the text counts
    assert S.tolerant_correct("so 44 + 19 + 35 = 98. <answer>98</answer>", N, T)
    assert not S.tolerant_correct("<answer> 44 + 19 </answer>", N, T)


def test_parse_ok_and_truncated():
    assert S.score("<answer> 1 </answer>", "stop", N, T)["parse_ok"]
    assert not S.score("<answer>  </answer>", "stop", N, T)["parse_ok"]
    assert not S.score("thinking...", "length", N, T)["parse_ok"]
    assert S.score("thinking...", "length", N, T)["truncated"]
    assert not S.score("<answer> 44 + 19 + 35 </answer>", "stop", N, T)["truncated"]


def test_scorers_ignore_finish_reason():
    # as in thicket-coverage's Countdown runs: a correct answer before the cap still counts
    s = S.score("<answer> 44 + 19 + 35 </answer> and then more", "length", N, T)
    assert s["correct_strict"] and s["truncated"]
