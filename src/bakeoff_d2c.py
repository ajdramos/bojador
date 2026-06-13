"""
D2c — replicação do ganho condicional (pré-registo 2026-06-10, emendado pela
14ª msg do Codex): fit em D2∪D2b (300 itens), avaliação em D2c fechado (os
PRÓXIMOS 150 itens 4-opções do ARC test, disjuntos dos 300; IDs verificados).
Teste confirmatório ÚNICO: ΔAUROC(S1+S6 − S6-só) por bootstrap estratificado
EMPARELHADO (mesmos índices); gate = limite inferior unilateral 95% > 0.
S1-só reportado como descritivo.

Uso: python -m src.bakeoff_d2c
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .bakeoff_stats import auroc, brier
from .bakeoff_r3_cheap import logreg, apply_lr, feats, znorm_fit, znorm_apply

OUT = Path("data/results/bakeoff")
R_BOOT = 10000


def load_arc_block(skip: int, n: int):
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items, seen = [], 0
    for r in ds:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if len(texts) != 4 or r["answerKey"] not in labels:
            continue
        seen += 1
        if seen <= skip:
            continue
        letters = ["A", "B", "C", "D"]
        items.append({"id": r["id"],
                      "body": "Question: " + r["question"] + "\n" + "\n".join(
                          f"{l}) {t}" for l, t in zip(letters, texts)),
                      "texts": texts, "gold": letters[labels.index(r["answerKey"])]})
        if len(items) >= n:
            break
    return items


def measure():
    from mlx_lm import load
    from .infer import DEFAULT_MODEL
    from .bakeoff_measure import run_domain
    items = load_arc_block(skip=300, n=150)
    ids_prev = set(json.loads((OUT / "d2b.json").read_text())["ids_phase1"]) | \
        set(json.loads((OUT / "d2b.json").read_text())["ids_d2b"])
    ids_new = {i["id"] for i in items}
    assert not ids_new & ids_prev, "D2c NÃO é disjunto dos 300 anteriores!"
    print(f"disjunção verificada: {len(items)} itens novos vs {len(ids_prev)} usados")
    print("A carregar base ...")
    model, tok = load(DEFAULT_MODEL)
    rows = run_domain(model, tok, "D2c", items, ["A", "B", "C", "D"],
                      "\nAnswer (A, B, C or D):", lambda it, gi: it["texts"][gi])
    (OUT / "d2c.json").write_text(json.dumps(
        {"domain": "arc4-d2c", "n": len(rows), "ids": [i["id"] for i in items],
         "rows": rows}, ensure_ascii=False))
    print(f"D2c: acc={sum(r['correct'] for r in rows)/len(rows):.3f} -> {OUT/'d2c.json'}")
    return rows


def stats(rows):
    fit_rows = json.loads((OUT / "d2.json").read_text())["rows"] + \
        json.loads((OUT / "d2b.json").read_text())["rows"]
    y_fit = [int(r["correct"]) for r in fit_rows]
    y = [int(r["correct"]) for r in rows]
    n = len(y)
    print(f"\n== D2c (n={n}, prev={sum(y)/n:.3f}, erros={n-sum(y)}, "
          f"S6-falhas={sum(1 for r in rows if r['S6'] is None)}) ==")
    models = {"S6-só": ["S6"], "S1-só": ["S1"], "S1+S6": ["S1", "S6"]}
    probs = {}
    res = {"n": n, "prevalence": sum(y) / n}
    for name, fs in models.items():
        Xf = feats(fit_rows, fs)
        mus, sds = znorm_fit(Xf)
        w = logreg(znorm_apply(Xf, mus, sds), y_fit)
        p = apply_lr(w, znorm_apply(feats(rows, fs), mus, sds))
        probs[name] = p
        res[name] = {"auroc": auroc(p, y), "brier": brier(p, y)}
        print(f"  {name}: AUROC={res[name]['auroc']:.3f} Brier={res[name]['brier']:.4f}")
    pos = [i for i in range(n) if y[i]]
    neg = [i for i in range(n) if not y[i]]
    rng = random.Random(0)
    deltas = []
    for _ in range(R_BOOT):
        idx = [pos[rng.randrange(len(pos))] for _ in range(len(pos))] + \
              [neg[rng.randrange(len(neg))] for _ in range(len(neg))]
        yy = [y[i] for i in idx]
        deltas.append(auroc([probs["S1+S6"][i] for i in idx], yy) -
                      auroc([probs["S6-só"][i] for i in idx], yy))
    deltas.sort()
    lb95 = deltas[int(0.05 * len(deltas))]  # unilateral 95%
    point = res["S1+S6"]["auroc"] - res["S6-só"]["auroc"]
    res["delta_confirmatory"] = {
        "point": point, "lb95_onesided": lb95,
        "ci95_twosided": [deltas[int(.025*len(deltas))], deltas[int(.975*len(deltas))]],
        "passes": lb95 > 0}
    print(f"  CONFIRMATÓRIO ΔAUROC(S1+S6 − S6-só) = {point:+.3f} "
          f"LB95(unilateral)={lb95:+.3f} => {'REPLICA' if lb95 > 0 else 'NÃO replica'}")
    (OUT / "d2c_results.json").write_text(json.dumps(res, indent=2))
    print(f"-> {OUT/'d2c_results.json'}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "d2c.json"
    rows = json.loads(f.read_text())["rows"] if f.exists() else measure()
    stats(rows)


if __name__ == "__main__":
    main()
