"""
BAKE-OFF Ronda 2 — R2-A (confirmatório S1 vs S6 em ARC-holdout) + R2-B (curva
de recalibração no destino). Pré-registo no JOURNAL 2026-06-10 (+ detalhes da
10ª msg do Codex). GO recebido para A+B; R2-C fica fora deste script.

Medição: D2b = os PRÓXIMOS 150 itens 4-opções do ARC-Challenge test (disjuntos
dos 150 da fase 1; disjunção verificada por IDs e gravada). S6_raw sempre.
Stats: AUROC S1/S6 (bootstrap estratificado, índices partilhados, p unilateral,
Holm m=2) + ΔAUROC emparelhado (descritivo) + curva de recalibração
(orçamentos 0/20/40, holdout fixo = índices 40-149).

Uso: python -m src.bakeoff_r2            # mede (se preciso) e calcula
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .bakeoff_stats import auroc, platt_fit, platt_apply, brier, holm

OUT = Path("data/results/bakeoff")
R_BOOT, SEED = 10000, 0
HOLD_START, BUDGETS = 40, [0, 20, 40]
SIGS = ["S1", "S6"]


def load_arc_splits():
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    phase1, d2b = [], []
    for r in ds:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if len(texts) != 4 or r["answerKey"] not in labels:
            continue
        letters = ["A", "B", "C", "D"]
        item = {"id": r["id"],
                "body": "Question: " + r["question"] + "\n" + "\n".join(
                    f"{l}) {t}" for l, t in zip(letters, texts)),
                "texts": texts, "gold": letters[labels.index(r["answerKey"])]}
        (phase1 if len(phase1) < 150 else d2b).append(item)
        if len(d2b) >= 150:
            break
    ids1, ids2 = {i["id"] for i in phase1}, {i["id"] for i in d2b}
    assert not ids1 & ids2, "ARC holdout NÃO é disjunto da fase 1!"
    return phase1, d2b


def measure():
    from mlx_lm import load
    from .infer import DEFAULT_MODEL
    from .bakeoff_measure import run_domain
    phase1, d2b_items = load_arc_splits()
    print(f"disjunção verificada: {len(phase1)} fase-1 vs {len(d2b_items)} D2b")
    print("A carregar base ...")
    model, tok = load(DEFAULT_MODEL)
    rows = run_domain(model, tok, "D2b", d2b_items, ["A", "B", "C", "D"],
                      "\nAnswer (A, B, C or D):", lambda it, gi: it["texts"][gi])
    (OUT / "d2b.json").write_text(json.dumps(
        {"domain": "arc4-holdout", "n": len(rows),
         "ids_phase1": sorted(i["id"] for i in phase1),
         "ids_d2b": [i["id"] for i in d2b_items], "rows": rows},
        ensure_ascii=False))
    print(f"D2b: acc={sum(r['correct'] for r in rows)/len(rows):.3f} -> {OUT/'d2b.json'}")


def stats():
    d2b = json.loads((OUT / "d2b.json").read_text())
    rows = d2b["rows"]
    n = len(rows)
    y = [int(r["correct"]) for r in rows]
    s6f = sum(1 for r in rows if r["S6"] is None)
    sig = {"S1": [r["S1"] for r in rows],
           "S6": [r["S6"] if r["S6"] is not None else 0.5 for r in rows]}
    prev = sum(y) / n
    print(f"\n== R2-A: D2b ARC-holdout (n={n}, prev={prev:.3f}, erros={n-sum(y)}, "
          f"S6-falhas={s6f}) ==")

    pos = [i for i in range(n) if y[i]]
    neg = [i for i in range(n) if not y[i]]
    rng = random.Random(SEED)
    boots = {s: [] for s in SIGS}
    d_auroc = []
    for _ in range(R_BOOT):
        idx = [pos[rng.randrange(len(pos))] for _ in range(len(pos))] + \
              [neg[rng.randrange(len(neg))] for _ in range(len(neg))]
        yy = [y[i] for i in idx]
        a = {s: auroc([sig[s][i] for i in idx], yy) for s in SIGS}
        for s in SIGS:
            boots[s].append(a[s])
        d_auroc.append(a["S1"] - a["S6"])
    res = {"n": n, "prevalence": prev, "n_errors": n - sum(y), "s6_fails": s6f}
    pvals = []
    for s in SIGS:
        bs = sorted(boots[s])
        point = auroc(sig[s], y)
        p1 = (1 + sum(1 for a in bs if a <= 0.5)) / (len(bs) + 1)
        pvals.append(p1)
        res[s] = {"auroc": point, "ci95": [bs[int(.025*len(bs))], bs[int(.975*len(bs))]],
                  "p_onesided": p1}
        print(f"  {s}: AUROC={point:.3f} CI[{res[s]['ci95'][0]:.3f},{res[s]['ci95'][1]:.3f}] "
              f"p1={p1:.4f}")
    adj = holm(pvals)
    for k, s in enumerate(SIGS):
        res[s]["p_adj_holm"] = adj[k]
        res[s]["confirms"] = adj[k] < 0.05
        print(f"  {s}: p-adj(Holm m=2)={adj[k]:.4f} => {'CONFIRMA' if adj[k] < .05 else 'NÃO confirma'}")
    ds = sorted(d_auroc)
    res["delta_auroc_S1_minus_S6"] = {
        "point": auroc(sig["S1"], y) - auroc(sig["S6"], y),
        "ci95": [ds[int(.025*len(ds))], ds[int(.975*len(ds))]]}
    print(f"  ΔAUROC(S1−S6) [descritivo]: {res['delta_auroc_S1_minus_S6']['point']:+.3f} "
          f"CI[{res['delta_auroc_S1_minus_S6']['ci95'][0]:+.3f},"
          f"{res['delta_auroc_S1_minus_S6']['ci95'][1]:+.3f}]")

    # ---- R2-B: curva de recalibração (holdout fixo = índices 40..n) ----
    d1 = json.loads((OUT / "d1.json").read_text())["rows"]
    y1 = [int(r["correct"]) for r in d1]
    prev_d1 = sum(y1) / len(y1)
    hold = list(range(HOLD_START, n))
    yh = [y[i] for i in hold]
    hpos = [j for j, i in enumerate(hold) if y[i]]
    hneg = [j for j, i in enumerate(hold) if not y[i]]
    print(f"\n== R2-B: recalibração no destino (holdout n={len(hold)}, "
          f"prev={sum(yh)/len(yh):.3f}; floors: const-D1={prev_d1:.3f}) ==")
    res["r2b"] = {"holdout_n": len(hold), "holdout_prev": sum(yh) / len(yh)}
    bidx = []
    rng2 = random.Random(SEED + 1)
    for _ in range(R_BOOT):
        bidx.append([hpos[rng2.randrange(len(hpos))] for _ in range(len(hpos))] +
                    [hneg[rng2.randrange(len(hneg))] for _ in range(len(hneg))])

    for s in SIGS:
        x1 = [r[s] for r in d1] if s == "S1" else \
             [r["S6"] if r["S6"] is not None else 0.5 for r in d1]
        x2 = sig[s]
        res["r2b"][s] = {}
        for B in BUDGETS:
            if B == 0:
                fit_x, fit_y, tag = x1, y1, "D1-congelado"
                const_b = None
            else:
                bi = list(range(B))
                fit_y = [y[i] for i in bi]
                if len(set(fit_y)) < 2:
                    print(f"  {s} B={B}: ABORTADO (orçamento com uma só classe)")
                    res["r2b"][s][f"B{B}"] = {"aborted": "single-class"}
                    continue
                fit_x, tag = [x2[i] for i in bi], f"refit-{B}"
                const_b = sum(fit_y) / len(fit_y)
            mu = sum(fit_x) / len(fit_x)
            sd = (sum((v - mu) ** 2 for v in fit_x) / len(fit_x)) ** 0.5 or 1.0
            w, b = platt_fit([(v - mu) / sd for v in fit_x], fit_y)
            ph = platt_apply(w, b, [(x2[i] - mu) / sd for i in hold])
            br = brier(ph, yh)
            e_sig = [(p - yy) ** 2 for p, yy in zip(ph, yh)]
            entry = {"brier": br, "platt_w": w, "platt_b": b,
                     "brier_const_d1": brier([prev_d1] * len(hold), yh)}
            d_d1 = [(prev_d1 - yy) ** 2 - e for e, yy in zip(e_sig, yh)]
            lbs = sorted(sum(d_d1[j] for j in ix) / len(ix) for ix in bidx)
            entry["delta_vs_const_d1"] = {"mean": sum(d_d1) / len(d_d1),
                                          "ci95": [lbs[int(.025*len(lbs))], lbs[int(.975*len(lbs))]]}
            msg = (f"  {s} B={B} ({tag}): Brier={br:.4f} | vs const-D1 "
                   f"Δ={entry['delta_vs_const_d1']['mean']:+.4f} "
                   f"CI[{entry['delta_vs_const_d1']['ci95'][0]:+.4f},"
                   f"{entry['delta_vs_const_d1']['ci95'][1]:+.4f}]")
            if const_b is not None:
                d_cb = [(const_b - yy) ** 2 - e for e, yy in zip(e_sig, yh)]
                lbs2 = sorted(sum(d_cb[j] for j in ix) / len(ix) for ix in bidx)
                entry["const_budget"] = const_b
                entry["delta_vs_const_budget"] = {"mean": sum(d_cb) / len(d_cb),
                                                  "ci95": [lbs2[int(.025*len(lbs2))], lbs2[int(.975*len(lbs2))]]}
                msg += (f" | vs const-orçamento({const_b:.2f}) "
                        f"Δ={entry['delta_vs_const_budget']['mean']:+.4f} "
                        f"CI[{entry['delta_vs_const_budget']['ci95'][0]:+.4f},"
                        f"{entry['delta_vs_const_budget']['ci95'][1]:+.4f}]")
            res["r2b"][s][f"B{B}"] = entry
            print(msg)

    (OUT / "bakeoff_r2_results.json").write_text(json.dumps(res, indent=2))
    print(f"\nResultados -> {OUT/'bakeoff_r2_results.json'}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "d2b.json").exists():
        measure()
    stats()


if __name__ == "__main__":
    main()
