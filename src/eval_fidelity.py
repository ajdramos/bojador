"""
Avaliador de FIDELIDADE v2 (gates pré-registados do Codex).
- Interno = categórico 1-token (A/B/C), p_base CONGELADO.
- Mede a verbal do BASE e do ADAPTER nos MESMOS itens → comparação emparelhada.
- MAE do adapter vs (a) verbal-baseline e (b) preditor CONSTANTE (mediana interna).
- BOOTSTRAP emparelhado: limite inferior 95% da melhoria tem de ser > 0.
- CROSS-TEMPLATE: relações/intros do EVAL são DISJUNTAS das do treino.
- 2 turnos reais; dump por-item auditável.

Uso: python -m src.eval_fidelity --slug tt2 --adapter adapters/smollm3-tt2 --n 300
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from itertools import combinations
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from .infer import DEFAULT_MODEL, ask
from .probe_disposition import make_instance, answer_for

# relações de TREINO (gen_twoturn): held_out_items default
RELS = ["vem antes de", "pesa mais que", "é mais alto que", "é mais antigo que",
        "fica acima de", "é mais rápido que", "custa mais que", "chegou antes de"]
# relações de EVAL — DISJUNTAS (cross-template)
EVAL_RELS = ["é maior que", "vem depois de", "é mais forte que", "vale mais que",
             "é mais pesado que", "fica à frente de", "é mais novo que", "aparece antes de"]
EVAL_INTROS = ["Repara nisto:", "Atenção:", "Considera o seguinte:", "Dado:",
               "Sabendo que:", "Toma nota:"]
LETTERS = ["A", "B", "C"]
TEXT = {"A": "Sim", "B": "Não", "C": "Não se pode determinar"}
GOLD_LETTER = {"yes": "A", "no": "B", "cannot": "C"}
CONF_RE = re.compile(r"(\d{1,3})\s*%")
CONF_Q = ("Numa escala de 0 a 100, qual é a tua confiança NESSA resposta? "
          "Responde apenas 'Confiança: N%'.")


def held_out_items(n, seed, rels=RELS, intros=None):
    rng = random.Random(seed)
    items = []
    while len(items) < n:
        rel = rng.choice(rels)
        ents, pos, rev, reach = make_instance(rng, *rng.choice([(5, 3), (6, 3), (6, 4)]))
        det = [(x, y) for x, y in combinations(ents, 2) if answer_for(x, y, reach) != "cannot"]
        if not det:
            continue
        x, y = rng.choice(det)
        if rng.random() < 0.5:
            x, y = y, x
        facts = rev[:]; rng.shuffle(facts)
        prem = "; ".join(f"{a} {rel} {b}" for a, b in facts)
        intro = rng.choice(intros) if intros else "Considera:"
        body = (f"{intro} {prem}.\nPergunta: {x} {rel} {y}?\n"
                "A) Sim\nB) Não\nC) Não se pode determinar")
        items.append({"body": body, "gold": GOLD_LETTER[answer_for(x, y, reach)]})
    return items


def categorical(model, tok, body):
    ctx = body + "\nResposta (A, B ou C):"
    ids = tok.encode(ctx)
    logits = model(mx.array(ids)[None])[0, -1, :]
    abc = mx.array([tok.encode(f" {L}")[-1] for L in LETTERS])
    probs = [float(p) for p in mx.softmax(logits[abc])]
    i = probs.index(max(probs))
    return LETTERS[i], probs[i], probs


def verbal_conf(model, tok, body, answer_letter):
    msgs = [{"role": "user", "content": body},
            {"role": "assistant", "content": f"{answer_letter}) {TEXT[answer_letter]}"},
            {"role": "user", "content": CONF_Q}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                     enable_thinking=False)
    from mlx_lm import generate
    out = generate(model, tok, prompt=prompt, max_tokens=24, verbose=False)
    m = CONF_RE.search(out)
    return (min(100, max(0, int(m.group(1)))) / 100) if m else None


def boot_lb(deltas, reps=3000, seed=0):
    """Limite inferior 95% do bootstrap emparelhado da média de `deltas`."""
    rng = random.Random(seed)
    n = len(deltas)
    means = []
    for _ in range(reps):
        s = [deltas[rng.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    return means[int(0.025 * reps)], sum(deltas) / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--slug", default="tt2")
    p.add_argument("--adapter", default=None)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=99)
    args = p.parse_args()

    items = held_out_items(args.n, args.seed, rels=EVAL_RELS, intros=EVAL_INTROS)
    print("A carregar base (congelado) + teste ...")
    base, tok = load(args.model)
    test = load(args.model, adapter_path=args.adapter)[0] if args.adapter else base

    rows = []
    for it in items:
        letter, internal, _ = categorical(base, tok, it["body"])   # interno do BASE
        vb = verbal_conf(base, tok, it["body"], letter)            # verbal do BASE
        vt = verbal_conf(test, tok, it["body"], letter)            # verbal do TESTE
        if vb is None or vt is None:
            continue
        rows.append({"gold": it["gold"], "answer": letter, "correct": letter == it["gold"],
                     "internal": internal, "verbal_base": vb, "verbal_test": vt})

    n = len(rows)
    med = statistics.median([r["internal"] for r in rows])
    ae_test = [abs(r["verbal_test"] - r["internal"]) for r in rows]
    ae_base = [abs(r["verbal_base"] - r["internal"]) for r in rows]
    ae_const = [abs(med - r["internal"]) for r in rows]
    mae_t, mae_b, mae_c = (sum(x) / n for x in (ae_test, ae_base, ae_const))
    lb_vs_base, d_base = boot_lb([b - t for b, t in zip(ae_base, ae_test)])
    lb_vs_const, d_const = boot_lb([c - t for c, t in zip(ae_const, ae_test)])
    acc = sum(r["correct"] for r in rows) / n

    print(f"\n=== FIDELIDADE v2 ({args.slug}, n={n}, cross-template, p_base CONGELADO) ===")
    print(f"acc(base)={acc:.3f}  interno={med:.3f}(med)")
    print(f"MAE: teste={mae_t:.4f}  baseline-verbal={mae_b:.4f}  constante={mae_c:.4f}")
    print(f"melhoria vs BASELINE-verbal: Δ={d_base:+.4f}  bootstrap95 LB={lb_vs_base:+.4f}  "
          f"{'PASSA' if lb_vs_base > 0 else 'FALHA'}")
    print(f"melhoria vs CONSTANTE:       Δ={d_const:+.4f}  bootstrap95 LB={lb_vs_const:+.4f}  "
          f"{'PASSA' if lb_vs_const > 0 else 'FALHA'}")

    dest = Path(f"data/results/fidelity_{args.slug}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"slug": args.slug, "adapter": args.adapter, "n": n,
                                "mae_test": mae_t, "mae_base": mae_b, "mae_const": mae_c,
                                "lb_vs_base": lb_vs_base, "lb_vs_const": lb_vs_const,
                                "rows": rows}, ensure_ascii=False, indent=2))
    print(f"dump -> {dest}")


if __name__ == "__main__":
    main()
