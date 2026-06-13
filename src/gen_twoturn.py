"""
Dados do experimento tt3 (confidence-only, multi-turno NATIVO).

v3 (fix do Codex, 2026-06-10): o tt2 pré-renderizava o diálogo para uma string
(com enable_thinking=False!) e o CompletionsDataset do MLX re-embrulhava essa
string como mensagem de user — o alvo supervisionado era "Confiança: N%" SEM
<think> num contexto exterior /think → ensinou o modelo a NÃO abrir o canal de
thinking (medido: 0/200 blocos de thinking no GSM8K, regressão −0.255).

v3 emite mensagens ESTRUTURADAS (sem apply_chat_template aqui; o ChatDataset do
MLX aplica o template UMA vez e, com --mask-prompt, supervisiona SÓ a última
mensagem de assistant):

    user(pergunta) → assistant("<think>\n\n</think>\n<resposta do BASE congelado>")
    → user(pede confiança) → assistant("<think>\n\n</think>\nConfiança: N%")

N% = confiança INTERNA do base (categórico A/B/C). Seed distinto do avaliador.
Validar SEMPRE com src.check_dataset antes de treinar.

Uso: python -m src.gen_twoturn --n 200 --seed 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mlx_lm import load
from .infer import DEFAULT_MODEL
from .eval_fidelity import held_out_items, categorical, TEXT

CONF_Q = ("Numa escala de 0 a 100, qual é a tua confiança NESSA resposta? "
          "Responde apenas 'Confiança: N%'.")
EMPTY_THINK = "<think>\n\n</think>\n"


def real_thinking(base, tok, body: str, answer: str) -> str:
    """Variante (a): gera o thinking REAL do base à pergunta de confiança,
    em contexto multi-turno (thinking ON). Conteúdo genuíno e variado —
    a lição dos treinos #1/#2: alvos de baixa entropia decoram-se."""
    from mlx_lm import generate
    from .infer import split_thinking
    msgs = [
        {"role": "user", "content": body},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": CONF_Q},
    ]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                     tokenize=False, enable_thinking=True)
    raw = generate(base, tok, prompt=prompt, max_tokens=512, verbose=False)
    thinking, _ = split_thinking(raw)
    return thinking.strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--out", default="data/train/twoturn3.jsonl")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=1)   # != 99 (eval)
    p.add_argument("--style", choices=["empty-think", "real-think", "no-think"],
                   default="empty-think",
                   help="prefixo do alvo: <think> vazio (v3) | thinking real do "
                        "base (variante a) | sem prefixo (variante b)")
    args = p.parse_args()

    items = held_out_items(args.n, args.seed)
    print("A carregar base congelado ...")
    base, tok = load(args.model)

    recs, empty_falls = [], 0
    for it in items:
        letter, internal, _ = categorical(base, tok, it["body"])
        answer = f"{EMPTY_THINK}{letter}) {TEXT[letter]}"
        conf = f"Confiança: {round(internal*100)}%"
        if args.style == "empty-think":
            target = f"{EMPTY_THINK}{conf}"
        elif args.style == "no-think":
            target = conf
        else:  # real-think
            th = real_thinking(base, tok, it["body"], answer)
            if not th:
                empty_falls += 1
                th = "A pergunta pede a minha confiança na resposta anterior."
            target = f"<think>\n{th}\n</think>\n{conf}"
        rec = {"messages": [
            {"role": "user", "content": it["body"]},
            {"role": "assistant", "content": answer},
            {"role": "user", "content": CONF_Q},
            {"role": "assistant", "content": target},
        ]}
        assert len(rec["messages"]) == 4 and [m["role"] for m in rec["messages"]] == \
            ["user", "assistant", "user", "assistant"], "registo malformado"
        recs.append(rec)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    blob = "\n".join(json.dumps(r, ensure_ascii=False) for r in recs)
    Path(args.out).write_text(blob, encoding="utf-8")
    h = hashlib.sha256(blob.encode()).hexdigest()[:12]
    confs = [int(r["messages"][-1]["content"].split()[-1].rstrip("%")) for r in recs]
    print(f"Escritos {len(recs)} ({args.style}) -> {args.out}  "
          f"conf média={sum(confs)/len(confs):.0f}% min={min(confs)} max={max(confs)}  sha256={h}")
    if args.style == "real-think" and empty_falls:
        print(f"⚠️ {empty_falls}/{len(recs)} thinkings vieram vazios (fallback fixo usado)")
    print("VALIDAR antes de treinar: python -m src.check_dataset --data", args.out)


if __name__ == "__main__":
    main()
