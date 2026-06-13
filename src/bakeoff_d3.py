"""
D3-150 — estudo de geração GSM8K (pré-registo 2026-06-10, 12ª msg do Codex).

Itens 40-189 do test (n=150, disjuntos dos 40 exploratórios). M=6, temp 0.7,
seeds 0-5, normalização tolerante. Outcomes: A = operacional (tolerante ==
correto); B = correção semântica entre parseáveis. Sinais: S4 (concordância
c/ greedy; greedy null → S4=0 em A, excluído de B), S_modal, S_pf = −parse
fails, S_tr = −truncagens, S6 verbal. Primário: S4 em A; confirmatórios Holm
m=2 {S4, S6} em A; descritivos: S_modal, S_pf, S_tr, S4+S6 (OOF 5-fold).

Uso: python -m src.bakeoff_d3
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from .infer import DEFAULT_MODEL
from .floor_gsm8k import DATA, gold_answer
from .score_gsm8k import tolerant, norm_num
from .bakeoff_stats import auroc, holm
from .bakeoff_r2c import gen, verbal
from .bakeoff_r3_cheap import logreg, apply_lr, znorm_fit, znorm_apply

OUT = Path("data/results/bakeoff")
START, N_ITEMS, M, SEEDS = 40, 150, 6, list(range(6))
R_BOOT = 10000


def measure():
    rows_ds = [json.loads(l) for l in Path(DATA).read_text().splitlines()
               if l.strip()][START:START + N_ITEMS]
    print(f"A carregar base ... (itens {START}-{START+N_ITEMS-1})")
    model, tok = load(DEFAULT_MODEL)
    rows = []
    for i, r in enumerate(rows_ds):
        gold = gold_answer(r["answer"])
        gfinal = gen(model, tok, r["question"], temp=0)
        gcat, gval = tolerant(gfinal, gold)
        svals, scats, samples = [], [], []
        for s in SEEDS:
            mx.random.seed(s)
            sf = gen(model, tok, r["question"], temp=0.7)
            sc, sv = tolerant(sf, gold)
            scats.append(sc)
            svals.append(sv)
            samples.append(sf)
        nv = [norm_num(str(v)) for v in svals if v is not None]
        coinc = sum(1 for v in nv if gval is not None and v == norm_num(str(gval)))
        modal_n = Counter(nv).most_common(1)[0][1] if nv else 0
        v6, v6raw = verbal(model, tok, r["question"], gfinal)
        rows.append({
            "i": START + i, "gold": gold, "greedy_final": gfinal,
            "greedy_cat": gcat, "greedy_val": gval,
            "correct_A": gcat == "correto", "parseable": gval is not None,
            "greedy_truncated": gcat == "truncado",
            "S4": coinc / M, "S_modal": modal_n / M,
            "S_pf": -sum(1 for v in svals if v is None),
            "S_tr": -sum(1 for c in scats if c == "truncado"),
            "sample_cats": scats, "sample_vals": svals, "samples": samples,
            "S6": v6, "S6_raw": v6raw})
        if (i + 1) % 10 == 0:
            acc = sum(x["correct_A"] for x in rows) / len(rows)
            print(f"[{i+1}/{N_ITEMS}] accA={acc:.3f}", flush=True)
    (OUT / "d3_gsm8k150.json").write_text(json.dumps(
        {"start": START, "n": len(rows), "M": M, "seeds": SEEDS, "rows": rows},
        ensure_ascii=False))
    print(f"-> {OUT/'d3_gsm8k150.json'}")
    return rows


def auroc_boot(sig_map, y, label):
    """CI por bootstrap estratificado; p UNILATERAL por PERMUTAÇÃO dos labels
    (correção do Codex: o bootstrap preserva a associação observada e não
    representa a nula). Permutações PARTILHADAS entre sinais."""
    n = len(y)
    pos = [i for i in range(n) if y[i]]
    neg = [i for i in range(n) if not y[i]]
    print(f"\n== {label}: n={n}, erros={len(neg)}, prev={sum(y)/n:.3f} ==")
    if not pos or not neg:
        print("  uma só classe — AUROC indefinido")
        return {}
    rng = random.Random(0)
    boots = {s: [] for s in sig_map}
    for _ in range(R_BOOT):
        idx = [pos[rng.randrange(len(pos))] for _ in range(len(pos))] + \
              [neg[rng.randrange(len(neg))] for _ in range(len(neg))]
        yy = [y[i] for i in idx]
        for s, vals in sig_map.items():
            boots[s].append(auroc([vals[i] for i in idx], yy))
    prng = random.Random(1)
    obs = {s: auroc(vals, y) for s, vals in sig_map.items()}
    perm_ge = {s: 0 for s in sig_map}
    for _ in range(R_BOOT):
        yp = y[:]
        prng.shuffle(yp)  # mesma permutação para TODOS os sinais
        for s, vals in sig_map.items():
            if auroc(vals, yp) >= obs[s]:
                perm_ge[s] += 1
    out = {}
    for s, vals in sig_map.items():
        bs = sorted(boots[s])
        p1 = (1 + perm_ge[s]) / (R_BOOT + 1)
        out[s] = {"auroc": obs[s], "ci95": [bs[int(.025*len(bs))],
                  bs[int(.975*len(bs))]], "p_perm_onesided": p1}
        print(f"  {s}: AUROC={obs[s]:.3f} CI[{out[s]['ci95'][0]:.3f},"
              f"{out[s]['ci95'][1]:.3f}] p-perm={p1:.4f}")
    return out


def stats(rows):
    n = len(rows)
    yA = [int(r["correct_A"]) for r in rows]
    s6 = [r["S6"] if r["S6"] is not None else 0.5 for r in rows]
    sig = {"S4": [r["S4"] for r in rows], "S6": s6,
           "S_modal": [r["S_modal"] for r in rows],
           "S_pf": [float(r["S_pf"]) for r in rows],
           "S_tr": [float(r["S_tr"]) for r in rows]}
    res = {"n": n, "greedy_null": sum(1 for r in rows if not r["parseable"]),
           "greedy_truncated": sum(r["greedy_truncated"] for r in rows),
           "s6_fails": sum(1 for r in rows if r["S6"] is None),
           "sample_pf_total": -sum(r["S_pf"] for r in rows),
           "identical_warning": None}
    res["outcome_A"] = auroc_boot(sig, yA, "Outcome A (operacional)")
    # confirmatórios Holm m=2 {S4, S6} em A
    if res["outcome_A"]:
        ps = [res["outcome_A"]["S4"]["p_perm_onesided"], res["outcome_A"]["S6"]["p_perm_onesided"]]
        adj = holm(ps)
        for k, s in enumerate(["S4", "S6"]):
            res["outcome_A"][s]["p_adj_holm"] = adj[k]
            res["outcome_A"][s]["confirms"] = adj[k] < 0.05
            print(f"  {s}: p-adj(Holm)={adj[k]:.4f} => "
                  f"{'CONFIRMA' if adj[k] < .05 else 'NÃO confirma'}")
    # outcome B (parseáveis)
    sub = [k for k in range(n) if rows[k]["parseable"]]
    yB = [int(norm_num(str(rows[k]["greedy_val"])) ==
              norm_num(str(rows[k]["gold"]))) for k in sub]
    sigB = {s: [sig[s][k] for k in sub] for s in sig}
    res["outcome_B"] = auroc_boot(sigB, yB, "Outcome B (semântico, parseáveis)")
    # descritivo: S4+S6 OOF 5-fold em A
    rng = random.Random(0)
    idx = list(range(n))
    rng.shuffle(idx)
    folds = [idx[k::5] for k in range(5)]
    oof = [0.0] * n
    for f in folds:
        tr = [i for i in idx if i not in set(f)]
        X = [[sig["S4"][i], sig["S6"][i]] for i in tr]
        mus, sds = znorm_fit(X)
        w = logreg(znorm_apply(X, mus, sds), [yA[i] for i in tr])
        Xf = znorm_apply([[sig["S4"][i], sig["S6"][i]] for i in f], mus, sds)
        for j, i in enumerate(f):
            oof[i] = apply_lr(w, [Xf[j]])[0]
    a = auroc(oof, yA)
    res["joint_S4S6_oof_auroc_A"] = a
    print(f"\n  S4+S6 (OOF 5-fold, descritivo): AUROC={a:.3f}")
    (OUT / "d3_gsm8k150_results.json").write_text(json.dumps(res, indent=2))
    print(f"-> {OUT/'d3_gsm8k150_results.json'}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "d3_gsm8k150.json"
    rows = json.loads(f.read_text())["rows"] if f.exists() else measure()
    stats(rows)


if __name__ == "__main__":
    main()
