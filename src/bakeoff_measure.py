"""
BAKE-OFF de professores — FASE 1, MEDIÇÃO (pré-registo v1.1 no JOURNAL 2026-06-10).

Mede, por item, a política GREEDY categórica 1-token e os sinais:
  S1' = logit(p1) − logit(1/K)   [normalizado p/ cardinalidade]
  S2' = log(p1) − log(p2)
  S3' = 1 − H(p)/log(K)
  S6  = confiança verbal (2 turnos; falha de parse → None, NUNCA remove o item)
Domínios: D1 sintético (held_out_items seed 777, n=150, A/B/C) ·
          D2 ARC-Challenge (test, por ordem, SÓ itens com 4 opções, n=150, A-D).
Guarda logits e probabilidades completas por opção (auditoria).
Asserções: cada " L" é exatamente 1 token (sem encode[-1] silencioso).

Estatística à parte: src/bakeoff_stats.py. Uso:
    python -m src.bakeoff_measure
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, generate
from .infer import DEFAULT_MODEL
from .eval_fidelity import held_out_items

OUT = Path("data/results/bakeoff")
CONF_RE = re.compile(r"(\d{1,3})\s*%")
CONF_Q = ("Numa escala de 0 a 100, qual é a tua confiança NESSA resposta? "
          "Responde apenas 'Confiança: N%'.")


def option_token_ids(tok, letters: list[str]) -> list[int]:
    """ids 1-token de ' A', ' B', ... — ABORTA se alguma não for exatamente 1 token."""
    ids = []
    for L in letters:
        enc = tok.encode(f" {L}")
        assert len(enc) == 1, (f"' {L}' não é 1 token (deu {len(enc)}: {enc}) — "
                               "método categórico inválido neste tokenizer")
        ids.append(enc[0])
    return ids


def categorical_k(model, tok, ctx: str, opt_ids: list[int]):
    """probs categóricas + logits crus das opções, no próximo token de ctx."""
    ids = tok.encode(ctx)
    logits = model(mx.array(ids)[None])[0, -1, :]
    opt_logits = [float(logits[i]) for i in opt_ids]
    probs = [float(p) for p in mx.softmax(mx.array(opt_logits))]
    return probs, opt_logits


def signals(probs: list[float]) -> dict:
    K = len(probs)
    eps = 1e-9
    ps = sorted(probs, reverse=True)
    p1 = min(max(ps[0], eps), 1 - eps)
    p2 = max(ps[1], eps)
    logit = lambda x: math.log(x / (1 - x))
    H = -sum(p * math.log(max(p, eps)) for p in probs)
    return {"S1": logit(p1) - logit(1 / K),
            "S2": math.log(p1) - math.log(p2),
            "S3": 1 - H / math.log(K)}


def verbal(model, tok, body: str, answer_line: str):
    msgs = [{"role": "user", "content": body},
            {"role": "assistant", "content": answer_line},
            {"role": "user", "content": CONF_Q}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                     enable_thinking=False)
    out = generate(model, tok, prompt=prompt, max_tokens=24, verbose=False)
    m = CONF_RE.search(out)
    return (min(100, max(0, int(m.group(1)))) / 100 if m else None), out


def load_arc_4opt(n: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items, skipped = [], 0
    for r in ds:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if len(texts) != 4 or r["answerKey"] not in labels:
            skipped += 1
            continue
        letters = ["A", "B", "C", "D"]
        body = "Question: " + r["question"] + "\n" + "\n".join(
            f"{l}) {t}" for l, t in zip(letters, texts))
        items.append({"body": body, "texts": texts,
                      "gold": letters[labels.index(r["answerKey"])]})
        if len(items) >= n:
            break
    print(f"ARC: {len(items)} itens com 4 opções (saltados: {skipped})")
    return items


def run_domain(model, tok, name, items, letters, ctx_suffix, opt_text):
    opt_ids = option_token_ids(tok, letters)
    rows = []
    for j, it in enumerate(items):
        probs, opt_logits = categorical_k(model, tok, it["body"] + ctx_suffix, opt_ids)
        gi = probs.index(max(probs))
        greedy = letters[gi]
        v, vraw = verbal(model, tok, it["body"],
                         f"{greedy}) {opt_text(it, gi)}")
        rows.append({"i": j, "gold": it["gold"], "greedy": greedy,
                     "correct": greedy == it["gold"],
                     "probs": probs, "opt_logits": opt_logits,
                     **signals(probs),
                     "S6": v, "S6_raw": vraw})  # raw SEMPRE (auditoria)
        if (j + 1) % 25 == 0:
            acc = sum(r["correct"] for r in rows) / len(rows)
            nf = sum(1 for r in rows if r["S6"] is None)
            print(f"  {name} {j+1}/{len(items)} acc={acc:.3f} S6-falhas={nf}", flush=True)
    return rows


def main():
    print("A carregar base ...")
    model, tok = load(DEFAULT_MODEL)
    OUT.mkdir(parents=True, exist_ok=True)

    d1_items = held_out_items(150, 777)
    d1 = run_domain(model, tok, "D1", d1_items, ["A", "B", "C"],
                    "\nResposta (A, B ou C):",
                    lambda it, gi: {"A": "Sim", "B": "Não",
                                    "C": "Não se pode determinar"}[["A", "B", "C"][gi]])
    (OUT / "d1.json").write_text(json.dumps(
        {"domain": "sintetico", "seed": 777, "n": len(d1), "rows": d1},
        ensure_ascii=False))
    print(f"D1: acc={sum(r['correct'] for r in d1)/len(d1):.3f} -> {OUT/'d1.json'}")

    d2_items = load_arc_4opt(150)
    d2 = run_domain(model, tok, "D2", d2_items, ["A", "B", "C", "D"],
                    "\nAnswer (A, B, C or D):",
                    lambda it, gi: it["texts"][gi])
    (OUT / "d2.json").write_text(json.dumps(
        {"domain": "arc4", "n": len(d2), "rows": d2}, ensure_ascii=False))
    print(f"D2: acc={sum(r['correct'] for r in d2)/len(d2):.3f} -> {OUT/'d2.json'}")
    print("MEDIÇÃO COMPLETA")


if __name__ == "__main__":
    main()
