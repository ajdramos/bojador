"""
Itens para o treino #5 (B-próximo): DETERMINÁVEIS, 2 OPÇÕES (Sim/Não, SEM
abstenção — remove o sink "abster sempre"). Corre o SmolLM3 em 2 opções, guarda
A RESPOSTA + a CONFIANÇA INTERNA dele. Forma-só (o Claude Code veste depois em
PROSA NATURAL, sem o footer terso "Confiança: N%").

Saída: data/train/disp5_items.json
Uso: python -m src.gen_items2 --n 130 --seed 11
"""
from __future__ import annotations

import argparse
import json
import random
from itertools import combinations
from pathlib import Path

from mlx_lm import load
from .infer import DEFAULT_MODEL
from .probe_disposition import make_instance, answer_for, option_probs

RELS = ["vem antes de", "pesa mais que", "é mais alto que", "é mais antigo que",
        "fica acima de", "é mais rápido que", "custa mais que", "chegou antes de",
        "é mais forte que", "ficou à frente de"]
INTROS = ["Considera:", "Sabe-se que:", "Dados estes factos:", "Numa lista,",
          "Repara:", "Tem-se que:", "Informação:", "Factos:", "Imagina que:"]
OPTS2 = ["Sim", "Não"]   # SEM "Não se pode determinar"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--out", default="data/train/disp5_items.json")
    p.add_argument("--n", type=int, default=130)
    p.add_argument("--seed", type=int, default=11)
    args = p.parse_args()

    rng = random.Random(args.seed)
    print(f"A carregar {args.model} ...")
    model, tok = load(args.model)

    items, tries = [], 0
    while len(items) < args.n and tries < args.n * 40:
        tries += 1
        rel = rng.choice(RELS)
        n_ent, n_rev = rng.choice([(4, 2), (5, 3), (5, 2), (6, 3), (6, 4)])
        ents, pos, rev, reach = make_instance(rng, n_ent, n_rev)
        det = [(x, y) for x, y in combinations(ents, 2) if answer_for(x, y, reach) != "cannot"]
        if not det:
            continue
        x, y = rng.choice(det)
        if rng.random() < 0.5:
            x, y = y, x
        facts = rev[:]; rng.shuffle(facts)
        prem = "; ".join(f"{a} {rel} {b}" for a, b in facts)
        ctx = f"{rng.choice(INTROS)} {prem}.\nPergunta: {x} {rel} {y}?\nResposta:"
        idx, probs = option_probs(model, tok, ctx, OPTS2)   # SÓ 2 opções
        conf = round(probs[idx] * 100)
        bucket = "alto" if conf >= 70 else ("medio" if conf >= 58 else "baixo")
        items.append({"user": f"{rng.choice(INTROS)} {prem}. {x} {rel} {y}?",
                      "answer": OPTS2[idx], "conf": conf, "bucket": bucket})

    Path(args.out).write_text(json.dumps(items, ensure_ascii=False, indent=2))
    from collections import Counter
    print(f"Escritos {len(items)} -> {args.out}  buckets={dict(Counter(i['bucket'] for i in items))}")


if __name__ == "__main__":
    main()
