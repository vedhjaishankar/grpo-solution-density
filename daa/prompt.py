"""The paper-prompt renderer, copied from thicket-coverage (PROVENANCE.md).

Source: ``src/landscape/tasks.py::build_task_prompt`` (Countdown branch), the "paper" path of
``diagnostics/thicket_countdown.py::build_prompt``. The template is the paper's Appendix I text as transcribed
in thicket-coverage (``fig2_landscape.yaml``); numbers are Python list formatting ("[44, 19, 35]"), the target
is ``str(target)``; one user turn, no system message, so Qwen2.5's chat template inserts its default system
turn. Token ids are ``tokenizer(prompt)["input_ids"]``, as thicket-coverage's ``VLLMBackend.generate``.
"""

from __future__ import annotations

import hashlib


def check_frozen(cfg: dict) -> str:
    t = cfg["prompt"]["user_template"]
    digest = hashlib.sha256(t.encode()).hexdigest()
    if digest != cfg["prompt"]["template_sha256"]:
        raise ValueError(f"prompt.user_template sha256 {digest} != frozen {cfg['prompt']['template_sha256']}; "
                         "the prompt must not change after the prompt check.")
    if cfg["prompt"].get("system") is not None:
        raise ValueError("prompt.system must be null (the paper prompt uses Qwen's default system turn).")
    return digest


def user_text(cfg: dict, item: dict) -> str:
    template = cfg["prompt"]["user_template"]
    # Python list formatting, "[44, 19, 35]", as RandOpt's template.format(numbers=...) gives.
    return template.replace("{numbers}", str(list(item["numbers"]))).replace("{target}", str(item["target"]))


def messages(cfg: dict, item: dict) -> list[dict]:
    check_frozen(cfg)
    return [{"role": "user", "content": user_text(cfg, item)}]


def render(cfg: dict, item: dict, tokenizer) -> str:
    return tokenizer.apply_chat_template(messages(cfg, item), tokenize=False, add_generation_prompt=True)


def token_ids(tokenizer, prompt: str) -> list[int]:
    return tokenizer(prompt)["input_ids"]


def completion_budget(cfg: dict, n_prompt_tokens: int) -> int:
    """Completion tokens allowed under the total cap (prompt + completion <= max_total_tokens)."""
    budget = int(cfg["generation"]["max_total_tokens"]) - int(n_prompt_tokens)
    if budget <= 0:
        raise ValueError(f"A prompt of {n_prompt_tokens} tokens leaves no room under the total cap.")
    return budget
