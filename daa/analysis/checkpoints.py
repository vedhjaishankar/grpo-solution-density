"""Checkpoint choice from monitor-slice greedy accuracy (spec section 6, scripts/choose_checkpoints.py).

gain = acc(final) - acc(step 0). early = first saved step with acc >= acc0 + early_fraction * gain; middle = first
with acc >= acc0 + middle_fraction * gain; plus final (the last saved step). If gain <= 0 there is no choice.
With ``expected_steps``, refuses unless the monitor table holds exactly those steps: monitor_eval lists checkpoints
from disk, so one deleted before its monitor row exists would otherwise drop out of the choice silently.
"""

from __future__ import annotations


def choose(acc_by_step: dict[int, float], early: float, middle: float, expected_steps=None) -> dict:
    steps = sorted(acc_by_step)
    if expected_steps is not None and set(steps) != set(expected_steps):
        raise ValueError(f"monitor table steps differ from the saved schedule: missing "
                         f"{sorted(set(expected_steps) - set(steps))}, extra {sorted(set(steps) - set(expected_steps))}")
    if 0 not in acc_by_step or len(steps) < 2:
        raise ValueError("Need step 0 and at least one saved step.")
    a0, final = acc_by_step[0], steps[-1]
    gain = acc_by_step[final] - a0
    out = {"acc_step0": a0, "final_step": final, "acc_final": acc_by_step[final], "gain": gain}
    if gain <= 0:
        return {**out, "ok": False, "reason": "gain <= 0: GRPO did not improve monitor accuracy; stop and report."}

    def first(frac):
        thr = a0 + frac * gain
        return next(s for s in steps if s > 0 and acc_by_step[s] >= thr - 1e-12), thr

    (e, te), (m, tm) = first(early), first(middle)
    return {**out, "ok": True, "early": {"step": e, "threshold": te}, "middle": {"step": m, "threshold": tm},
            "final": {"step": final}}
