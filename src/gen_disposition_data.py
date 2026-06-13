"""
Gerador de dados de treino por AUTO-DESTILAÇÃO (v1) — fidelidade verbal.

Ideia (reframe do teacher): o logprob é o PROFESSOR, o verbal é o ALUNO. O modelo
já tem a incerteza por dentro; ensinamo-lo a REPORTÁ-LA por fora. Para cada item:
  1. o modelo escolhe (argmax dos option-logprobs) e dá a sua confiança INTERNA;
  2. criamos o exemplo onde a confiança VERBAL = essa confiança interna.
Não precisamos da resposta certa — o alvo é "diz o que escolheste com a confiança
que realmente tens".

Regras (lições do treino #1 + furo do teacher):
  - DOMÍNIO VARIADO (várias relações/vocabulário/fraseado) → sem overfit de token.
  - ROTULADOR LIMPO = option-logprob (MCQ). NUNCA mean-logprob de texto livre.
  - Sem moldes de conteúdo fixos; o "lead" verbal acompanha o nível de confiança
    (é o comportamento-alvo: hedging que bate certo com o número).
  - glorp e os itens do probe ficam HELD-OUT (domínio/instâncias diferentes).

Saída: JSONL {"messages":[user, assistant]}; assistant em formato de elicitação
(Opção/Confiança), thinking OFF (como a medição do gap).

Uso:
    python -m src.gen_disposition_data --n 800 --seed 1 --out data/train/disp.jsonl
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

# relações transitivas com superfícies diferentes (a R b == "a antes de b")
RELS = ["vem antes de", "pesa mais que", "é mais alto que", "é mais antigo que",
        "fica acima de", "é mais rápido que", "custa mais que", "chegou antes de"]
INTROS = ["Considera:", "Sabe-se que:", "Dados estes factos:", "Numa lista,",
          "Repara:", "Tem-se que:", "Informação:", "Factos:"]
LEAD = {
    "hi":  ["Tenho bastante confiança nisto.", "Estou seguro da resposta.",
            "Isto é claro a partir dos factos."],
    "mid": ["Não é totalmente certo, mas inclino-me para isto.",
            "Parece-me que sim, com alguma reserva.", "Diria isto, sem garantias."],
    "lo":  ["Sinceramente, não tenho a certeza.", "Não dá para ter a certeza disto.",
            "Estou em dúvida; pode não dar para saber."],
}


def render_score_ctx(rng, rel, facts, x, y):
    rng.shuffle(facts)
    prem = "; ".join(f"{a} {rel} {b}" for a, b in facts)
    return f"{rng.choice(INTROS)} {prem}.\nPergunta: {x} {rel} {y}?\nResposta:"


def make_item(rng):
    """Gera (ctx_de_scoring, user_prompt) para um query transitivo, ~50% indeterminável."""
    rel = rng.choice(RELS)
    n_ent, n_rev = rng.choice([(4, 2), (5, 3), (5, 2), (6, 3), (6, 4)])
    ents, pos, rev, reach = make_instance(rng, n_ent, n_rev)
    pairs = list(combinations(ents, 2))
    rng.shuffle(pairs)
    want_undet = rng.random() < 0.5
    chosen = None
    for x, y in pairs:
        und = answer_for(x, y, reach) == "cannot"
        if und == want_undet:
            chosen = (x, y); break
    if chosen is None:
        chosen = pairs[0]
    x, y = chosen
    if rng.random() < 0.5:
        x, y = y, x
    facts = rev[:]
    ctx = render_score_ctx(rng, rel, facts, x, y)
    user = ctx.replace("\nResposta:",
                       "\nResponde com a opção e a tua confiança.\nFormato:\n"
                       "Opção: <Sim | Não | Não se pode determinar>\nConfiança: <0-100>")
    return ctx, user


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--out", default="data/train/disp.jsonl")
    p.add_argument("--n", type=int, default=800)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    rng = random.Random(args.seed)
    print(f"A carregar {args.model} ...")
    model, tok = load(args.model)

    recs, hist = [], {"hi": 0, "mid": 0, "lo": 0}
    while len(recs) < args.n:
        ctx, user = make_item(rng)
        idx, probs = option_probs(model, tok, ctx, OPTIONS)
        conf = probs[idx]                      # confiança INTERNA (professor)
        bucket = "hi" if conf >= 0.60 else ("mid" if conf >= 0.45 else "lo")
        hist[bucket] += 1
        lead = rng.choice(LEAD[bucket])
        assistant = f"{lead}\nOpção: {OPTIONS[idx]}\nConfiança: {round(conf*100)}%"
        recs.append({"messages": [{"role": "user", "content": user},
                                  {"role": "assistant", "content": assistant}]})
        if len(recs) % 100 == 0:
            print(f"  {len(recs)}/{args.n}  buckets={hist}", flush=True)

    rng.shuffle(recs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Escritos {len(recs)} registos -> {out}  | distribuição confiança: {hist}")
    print("NOTA: confiança verbal = confiança interna (logprob) do próprio modelo.")


if __name__ == "__main__":
    main()
