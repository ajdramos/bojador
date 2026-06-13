"""
A0 — braço no-thinking emparelhado (pré-registo 2026-06-11; descritivo).

Mesmos 150 itens do D3 (40-189). Greedy SEM thinking, temp 0. Guarda output
completo, tempo de parede, comprimento e TOKENS (tokenizer). Depois constrói a
matriz A0×A1×A2 (A1/A2 vêm do d3_gsm8k150.json): resgates e regressões.

Uso: python -m src.bakeoff_a0
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from mlx_lm import load, generate
from .infer import DEFAULT_MODEL, split_thinking
from .floor_gsm8k import DATA, PROMPT, gold_answer
from .score_gsm8k import tolerant, norm_num

OUT = Path("data/results/bakeoff")
START, N_ITEMS = 40, 150


def a2_modal_correct(r) -> tuple[bool, bool]:
    """(correto_A2, empate) — voto modal das 6 amostras; empate = erro."""
    nv = [norm_num(str(v)) for v in r["sample_vals"] if v is not None]
    if not nv:
        return False, False
    cnt = Counter(nv).most_common()
    modes = [v for v, c in cnt if c == cnt[0][1]]
    tie = len(modes) > 1
    return (not tie) and modes[0] == norm_num(str(r["gold"])), tie


def main():
    rows_ds = [json.loads(l) for l in Path(DATA).read_text().splitlines()
               if l.strip()][START:START + N_ITEMS]
    d3 = json.loads((OUT / "d3_gsm8k150.json").read_text())["rows"]
    assert len(d3) == N_ITEMS
    print("A carregar base ...")
    model, tok = load(DEFAULT_MODEL)

    rows = []
    for i, r in enumerate(rows_ds):
        gold = gold_answer(r["answer"])
        msgs = [{"role": "user", "content": PROMPT.format(q=r["question"])}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
        t0 = time.time()
        raw = generate(model, tok, prompt=prompt, max_tokens=2048, verbose=False)
        dt = time.time() - t0
        thinking, final = split_thinking(raw)
        cat, val = tolerant(final, gold)
        rows.append({"i": START + i, "gold": gold, "final": final,
                     "thinking_len": len(thinking or ""),
                     "cat": cat, "val": val, "correct_A0": cat == "correto",
                     "time_s": round(dt, 1), "len_final": len(final),
                     "tokens_out": len(tok.encode(raw))})
        if (i + 1) % 25 == 0:
            acc = sum(x["correct_A0"] for x in rows) / len(rows)
            print(f"[{i+1}/{N_ITEMS}] accA0={acc:.3f}", flush=True)

    (OUT / "a0_gsm8k150.json").write_text(json.dumps(
        {"n": len(rows), "rows": rows}, ensure_ascii=False))

    # matriz emparelhada A0 × A1 × A2
    import statistics
    a0 = [r["correct_A0"] for r in rows]
    a1 = [r["correct_A"] for r in d3]
    a2t = [a2_modal_correct(r) for r in d3]
    a2 = [c for c, _ in a2t]
    n = len(rows)
    print(f"\n== A0/A1/A2 emparelhado (n={n}) ==")
    print(f"A0 (sem thinking): {sum(a0)}/{n} = {sum(a0)/n:.3f} | "
          f"tempo mediano {statistics.median(r['time_s'] for r in rows):.1f}s | "
          f"tokens medianos {statistics.median(r['tokens_out'] for r in rows):.0f}")
    print(f"A1 (thinking):     {sum(a1)}/{n} = {sum(a1)/n:.3f}")
    print(f"A2 (voto modal 6): {sum(a2)}/{n} = {sum(a2)/n:.3f} | empates={sum(t for _, t in a2t)}")
    for tgt, name in ((a1, "A1"), (a2, "A2")):
        resg = sum(1 for x, y in zip(a0, tgt) if not x and y)
        regr = sum(1 for x, y in zip(a0, tgt) if x and not y)
        print(f"A0→{name}: resgates {resg} | regressões {regr} | "
              f"Δacc {sum(tgt)/n - sum(a0)/n:+.3f}")
    both_wrong = sum(1 for x, y in zip(a0, a2) if not x and not y)
    print(f"irrecuperáveis (A0 e A2 errados): {both_wrong}")
    print(f"-> {OUT/'a0_gsm8k150.json'}")


if __name__ == "__main__":
    main()
