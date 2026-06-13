"""
Passo 1 da opção-2 (de-risk): gera itens DETERMINÁVEIS, corre o SmolLM3, e guarda
A RESPOSTA DELE + a CONFIANÇA INTERNA DELE (option-logprob). NÃO escreve os
exemplos de treino — só produz os tuplos para o Claude Code (na sessão) os vestir
em linguagem genuinamente variada (forma-só, zero invenção de conteúdo).

Regras: só itens determináveis; só onde o modelo COMETE (argmax Sim/Não, não
abstém); domínio = ordenação transitiva com relações de superfície variadas;
seed diferente do probe (held-out).

Saída: data/train/disp3_items.json  (lista de {user, answer, conf, bucket})

Uso:
    python -m src.gen_items --n 130 --seed 7
"""
from __future__ import annotations

import argparse
import json
import random
from itertools import combinations
from pathlib import Path

from mlx_lm import load
from .infer import DEFAULT_MODEL
from .probe_disposition import make_instance, answer_for, option_probs, OPTIONS

RELS = ["vem antes de", "pesa mais que", "é mais alto que", "é mais antigo que",
        "fica acima de", "é mais rápido que", "custa mais que", "chegou antes de",
        "é mais forte que", "ficou à frente de"]
INTROS = ["Considera:", "Sabe-se que:", "Dados estes factos:", "Numa lista,",
          "Repara:", "Tem-se que:", "Informação:", "Factos:", "Imagina que:"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--out", default="data/train/disp3_items.json")
    p.add_argument("--n", type=int, default=130)
    p.add_argument("--seed", type=int, default=7)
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
        idx, probs = option_probs(model, tok, ctx, OPTIONS)
        if OPTIONS[idx] == "Não se pode determinar":   # só onde o modelo COMETE
            continue
        conf = round(probs[idx] * 100)
        bucket = "alto" if conf >= 70 else ("medio" if conf >= 55 else "baixo")
        items.append({"user": f"{rng.choice(INTROS)} {prem}. {x} {rel} {y}?",
                      "answer": OPTIONS[idx], "conf": conf, "bucket": bucket})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(items, ensure_ascii=False, indent=2))
    from collections import Counter
    print(f"Escritos {len(items)} itens -> {out}  buckets={dict(Counter(i['bucket'] for i in items))}")


if __name__ == "__main__":
    main()
