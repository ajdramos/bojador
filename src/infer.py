"""
SmolLM3 inference via mlx-lm, with thinking mode reliably enabled.

This is the piece the LM Studio UI couldn't do reliably. Instead of hoping a
`/think` system-prompt flag gets through, we force the model's reasoning channel
ON (or OFF) via the chat template: `enable_thinking=True`.

Run:
    python -m src.infer --prompt "Reverse the word 'banana'."
    python -m src.infer --prompt "..." --no-think      # thinking OFF for comparison

If the THINKING block comes back empty when you asked for it, the template in
your mlx-lm build isn't honoring enable_thinking -- check the version (see notes
at the bottom). The empirical test is: thinking ON should be SLOWER and should
emit a <think>...</think> block. If it got faster, thinking did not engage.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

from mlx_lm import load, generate

# 8-bit MLX build is fine for evaluation/baseline.
# For fine-tuning later, start from full precision: "HuggingFaceTB/SmolLM3-3B".
DEFAULT_MODEL = "mlx-community/SmolLM3-3B-8bit"


def cap_memory(mem_gb: float = 12.0, cache_gb: float = 1.0) -> None:
    """Guardrail de memória (incidente 2026-06-11: teacher-forcing sem limites
    encheu a memória unificada e congelou o Mac). Chamar no início de QUALQUER
    script que faça forward passes manuais. O MLX devolve erro em vez de
    estrangular o sistema; a cache fica pequena em vez de reter buffers."""
    import mlx.core as mx
    mx.set_memory_limit(int(mem_gb * 1024 ** 3))
    mx.set_cache_limit(int(cache_gb * 1024 ** 3))


@dataclass
class Answer:
    raw: str        # full decoded output
    thinking: str   # contents of the <think> block (may be empty)
    final: str      # the answer AFTER </think> -- this is what you score


def split_thinking(text: str) -> tuple[str, str]:
    """Separate the <think>...</think> reasoning from the final answer.

    Scoring must use `final`, NOT `raw` -- otherwise a correct answer hidden
    after a long reasoning block gets mis-scored as 0 (the bug we suspect caused
    Q1=0 in the LM Studio runs).
    """
    if "</think>" in text:
        think, _, final = text.partition("</think>")
        return think.replace("<think>", "").strip(), final.strip()
    return "", text.strip()


def ask(model, tokenizer, prompt: str, *, think: bool = True, max_tokens: int = 4096) -> Answer:
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=think,   # <-- the reliable switch, not a /think system flag
    )
    raw = generate(model, tokenizer, prompt=formatted, max_tokens=max_tokens, verbose=False)
    thinking, final = split_thinking(raw)
    return Answer(raw=raw, thinking=thinking, final=final)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--prompt", required=True)
    p.add_argument("--no-think", action="store_true", help="disable thinking mode")
    p.add_argument("--max-tokens", type=int, default=4096)
    args = p.parse_args()

    model, tokenizer = load(args.model)
    ans = ask(model, tokenizer, args.prompt, think=not args.no_think, max_tokens=args.max_tokens)

    if ans.thinking:
        print("=== THINKING ===\n" + ans.thinking + "\n")
    else:
        print("=== THINKING ===\n(empty -- thinking did not engage)\n")
    print("=== FINAL ===\n" + ans.final)


if __name__ == "__main__":
    main()

# --- mlx-lm version notes -------------------------------------------------
# mlx-lm's `generate` signature has changed across versions. If you hit a
# TypeError on sampler/temperature args, pin a known-good version or move temp
# into a sampler object per your installed mlx-lm docs:
#     pip install -U mlx-lm
# The `apply_chat_template(..., enable_thinking=...)` kwarg is forwarded to the
# underlying HF tokenizer template; SmolLM3's template supports it.
