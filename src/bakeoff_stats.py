"""
BAKE-OFF — FASE 1, ESTATÍSTICA (pré-registo v1.1 + detalhes da 8ª msg do Codex).

- AUROC de correctness por sinal/domínio; bootstrap ESTRATIFICADO por correctness
  (mesmos índices entre sinais; replicações degeneradas registadas), IC95 normal,
  p UNILATERAL = (1+#{AUROC*≤0.5})/(R+1); decisão pelo p ajustado (Holm m=2).
- Top-2 escolhido SÓ com D1 e gravado ANTES de qualquer teste em D2.
- Brier: OOF 5-fold em D1 (constante = prevalência do fold de treino);
  transferência = z-norm com média/desvio de D1 + Platt ajustado em D1 COMPLETO
  (Newton-Raphson, L2 λ=1e-4, init determinístico), CONGELADO, aplicado a D2;
  floor = prevalência de D1; Holm m=2 sobre os deltas.
- AURC: excesso sobre oracle; floor constante com desempate aleatório R=100;
  sinais com empates: média de 20 desempates. acc@cobertura-80%.
- S6: falhas NUNCA removem itens (fill primário 0.5; sensibilidade = menor score
  observado; >5% falhas → falha operacional).
- Reporta prevalências, nº de erros e distribuição dos scores.

Uso: python -m src.bakeoff_stats
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

OUT = Path("data/results/bakeoff")
SIGNALS = ["S1", "S2", "S3", "S6"]
R_BOOT, R_TIE, SEED = 10000, 20, 0


# ---------- básicos ----------
def auroc(scores, y):
    n = len(scores)
    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    npos = sum(y)
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return None
    u = sum(r for r, yy in zip(ranks, y) if yy) - npos * (npos + 1) / 2
    return u / (npos * nneg)


def aurc(scores, y, rng):
    n = len(y)
    jit = [rng.random() for _ in range(n)]
    order = sorted(range(n), key=lambda i: (-scores[i], jit[i]))
    risks, wrong = [], 0
    for k, i in enumerate(order, 1):
        wrong += 1 - y[i]
        risks.append(wrong / k)
    return sum(risks) / n


def aurc_signal(scores, y, seed):
    rng = random.Random(seed)
    return sum(aurc(scores, y, rng) for _ in range(R_TIE)) / R_TIE


def acc_at_cov(scores, y, cov, seed):
    n = len(y)
    k = max(1, round(cov * n))
    rng = random.Random(seed)
    accs = []
    for _ in range(R_TIE):
        jit = [rng.random() for _ in range(n)]
        order = sorted(range(n), key=lambda i: (-scores[i], jit[i]))[:k]
        accs.append(sum(y[i] for i in order) / k)
    return sum(accs) / len(accs)


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def platt_fit(x, y, lam=1e-4, iters=100):
    """logística 1-feature por Newton-Raphson; init determinístico (w=0, b=logit prev)."""
    n = len(x)
    prev = max(min(sum(y) / n, 1 - 1e-6), 1e-6)
    w, b = 0.0, math.log(prev / (1 - prev))
    for _ in range(iters):
        gw = gb = hww = hwb = hbb = 0.0
        for xi, yi in zip(x, y):
            p = 1 / (1 + math.exp(-(w * xi + b)))
            d = p - yi
            gw += d * xi; gb += d
            v = p * (1 - p)
            hww += v * xi * xi; hwb += v * xi; hbb += v
        gw += lam * w; hww += lam
        det = hww * hbb - hwb * hwb
        if abs(det) < 1e-12:
            break
        dw = (hbb * gw - hwb * gb) / det
        db = (hww * gb - hwb * gw) / det
        w -= dw; b -= db
        if abs(dw) + abs(db) < 1e-10:
            break
    return w, b


def platt_apply(w, b, x):
    return [1 / (1 + math.exp(-(w * xi + b))) for xi in x]


def brier(p, y):
    return sum((pi - yi) ** 2 for pi, yi in zip(p, y)) / len(y)


# ---------- pipeline ----------
def fill_s6(rows):
    vals = [r["S6"] for r in rows if r["S6"] is not None]
    fails = sum(1 for r in rows if r["S6"] is None)
    rate = fails / len(rows)
    prim = [r["S6"] if r["S6"] is not None else 0.5 for r in rows]
    sens = [r["S6"] if r["S6"] is not None else (min(vals) if vals else 0.5) for r in rows]
    return prim, sens, fails, rate


def domain_table(name, rows):
    y = [int(r["correct"]) for r in rows]
    n = len(y)
    prev = sum(y) / n
    s6p, s6s, s6f, s6rate = fill_s6(rows)
    sig = {"S1": [r["S1"] for r in rows], "S2": [r["S2"] for r in rows],
           "S3": [r["S3"] for r in rows], "S6": s6p}
    pos = [i for i in range(n) if y[i] == 1]
    neg = [i for i in range(n) if y[i] == 0]
    rng = random.Random(SEED)
    boots = {s: [] for s in SIGNALS}
    degen = 0
    for _ in range(R_BOOT):
        idx = [pos[rng.randrange(len(pos))] for _ in range(len(pos))] + \
              [neg[rng.randrange(len(neg))] for _ in range(len(neg))]
        yy = [y[i] for i in idx]
        if sum(yy) in (0, len(yy)):
            degen += 1
            continue
        for s in SIGNALS:
            sc = sig[s]
            boots[s].append(auroc([sc[i] for i in idx], yy))
    res = {"name": name, "n": n, "prevalence": prev, "n_errors": n - sum(y),
           "s6_fails": s6f, "s6_fail_rate": s6rate, "degenerate_reps": degen,
           "signals": {}}
    oracle = aurc_signal([float(v) for v in y], y, SEED)
    const_rng = random.Random(SEED)
    const_aurc = sum(aurc([0.0] * n, y, const_rng) for _ in range(100)) / 100
    res["aurc_oracle"], res["aurc_const"] = oracle, const_aurc
    for s in SIGNALS:
        sc = sig[s]
        bs = sorted(boots[s])
        point = auroc(sc, y)
        lb, ub = bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs))]
        p_one = (1 + sum(1 for a in bs if a <= 0.5)) / (len(bs) + 1)
        qs = sorted(sc)
        res["signals"][s] = {
            "auroc": point, "ci95": [lb, ub], "p_onesided": p_one,
            "aurc": aurc_signal(sc, y, SEED), "acc_at_80": acc_at_cov(sc, y, 0.8, SEED),
            "score_dist": [qs[0], qs[n // 4], qs[n // 2], qs[3 * n // 4], qs[-1]],
        }
        if s == "S6":
            res["signals"][s]["auroc_sensitivity_minfill"] = auroc(s6s, y)
    return res, sig, y, boots


def oof_brier_d1(sig, y):
    n = len(y)
    rng = random.Random(SEED)
    idx = list(range(n))
    rng.shuffle(idx)
    folds = [idx[k::5] for k in range(5)]
    out = {}
    audit = {"fold_of_item": {}, "oof_prob": {s: [None] * n for s in SIGNALS}}
    for k, f in enumerate(folds):
        for i in f:
            audit["fold_of_item"][i] = k
    for s in SIGNALS:
        x = sig[s]
        bs, bc = [0.0] * n, [0.0] * n
        for f in folds:
            tr = [i for i in idx if i not in set(f)]
            mu = sum(x[i] for i in tr) / len(tr)
            sd = (sum((x[i] - mu) ** 2 for i in tr) / len(tr)) ** 0.5 or 1.0
            w, b = platt_fit([(x[i] - mu) / sd for i in tr], [y[i] for i in tr])
            prev_tr = sum(y[i] for i in tr) / len(tr)
            for i in f:
                p = platt_apply(w, b, [(x[i] - mu) / sd])[0]
                audit["oof_prob"][s][i] = p
                bs[i] = (p - y[i]) ** 2
                bc[i] = (prev_tr - y[i]) ** 2
        out[s] = {"brier_oof": sum(bs) / n, "brier_const_oof": sum(bc) / n}
    return out, audit


def transfer_tests(top2, sig1, y1, sig2, y2):
    """Platt em D1 completo (z-norm de D1), congelado → D2. Floor = prev(D1)."""
    prev1 = sum(y1) / len(y1)
    n2 = len(y2)
    pos = [i for i in range(n2) if y2[i] == 1]
    neg = [i for i in range(n2) if y2[i] == 0]
    rng = random.Random(SEED)
    res = {}
    deltas_by_sig = {}
    for s in top2:
        x1, x2 = sig1[s], sig2[s]
        mu = sum(x1) / len(x1)
        sd = (sum((v - mu) ** 2 for v in x1) / len(x1)) ** 0.5 or 1.0
        w, b = platt_fit([(v - mu) / sd for v in x1], y1)
        p2 = platt_apply(w, b, [(v - mu) / sd for v in x2])
        d = [(prev1 - yy) ** 2 - (pp - yy) ** 2 for pp, yy in zip(p2, y2)]  # const_err − sig_err
        deltas_by_sig[s] = d
        res[s] = {"brier_frozen_d2": brier(p2, y2),
                  "brier_const_d1prev_d2": brier([prev1] * n2, y2),
                  "delta_mean": sum(d) / n2,
                  "platt_w": w, "platt_b": b, "znorm_mu": mu, "znorm_sd": sd,
                  "transfer_probs_d2": p2}
    for s in top2:  # bootstrap estratificado com os MESMOS índices entre sinais
        res[s]["boot_le0"] = 0
    reps = 0
    for _ in range(R_BOOT):
        idx = [pos[rng.randrange(len(pos))] for _ in range(len(pos))] + \
              [neg[rng.randrange(len(neg))] for _ in range(len(neg))]
        reps += 1
        for s in top2:
            d = deltas_by_sig[s]
            if sum(d[i] for i in idx) / len(idx) <= 0:
                res[s]["boot_le0"] += 1
    for s in top2:
        res[s]["p_onesided"] = (1 + res[s]["boot_le0"]) / (reps + 1)
        del res[s]["boot_le0"]
    return res


def main():
    d1 = json.loads((OUT / "d1.json").read_text())
    d2 = json.loads((OUT / "d2.json").read_text())
    t1, sig1, y1, _ = domain_table("D1-sintetico", d1["rows"])
    t2, sig2, y2, _ = domain_table("D2-arc4", d2["rows"])
    t1["brier_oof"], oof_audit = oof_brier_d1(sig1, y1)
    (OUT / "bakeoff_phase1_audit.json").write_text(json.dumps(oof_audit, indent=2))

    # TOP-2 só com D1, gravado ANTES dos testes confirmatórios em D2
    ranked = sorted(SIGNALS, key=lambda s: -(t1["signals"][s]["auroc"] or 0))
    top2 = ranked[:2]
    (OUT / "bakeoff_top2.json").write_text(json.dumps(
        {"ranked_by_d1_auroc": [(s, t1["signals"][s]["auroc"]) for s in ranked],
         "top2": top2}, indent=2))

    # confirmatórios em D2 (Holm m=2, unilateral) — AUROC e Brier separados
    p_auroc = [t2["signals"][s]["p_onesided"] for s in top2]
    adj_auroc = holm(p_auroc)
    trans = transfer_tests(top2, sig1, y1, sig2, y2)
    adj_brier = holm([trans[s]["p_onesided"] for s in top2])
    confirm = {}
    for k, s in enumerate(top2):
        confirm[s] = {"d2_auroc_p_adj": adj_auroc[k], "d2_brier_p_adj": adj_brier[k],
                      "passes": adj_auroc[k] < 0.05 and adj_brier[k] < 0.05}

    full = {"d1": t1, "d2": t2, "top2": top2, "transfer": trans, "confirmatory": confirm,
            "params": {"R_boot": R_BOOT, "seed": SEED, "platt_l2": 1e-4,
                       "tie_breaks": R_TIE, "const_aurc_R": 100}}
    (OUT / "bakeoff_phase1_results.json").write_text(json.dumps(full, indent=2))

    for t in (t1, t2):
        print(f"\n== {t['name']} (n={t['n']}, prev={t['prevalence']:.3f}, "
              f"erros={t['n_errors']}, S6-falhas={t['s6_fails']} [{t['s6_fail_rate']:.1%}], "
              f"degen={t['degenerate_reps']}) ==")
        print(f"  AURC floors: oracle={t['aurc_oracle']:.4f} const={t['aurc_const']:.4f}")
        for s in SIGNALS:
            g = t["signals"][s]
            print(f"  {s}: AUROC={g['auroc']:.3f} CI[{g['ci95'][0]:.3f},{g['ci95'][1]:.3f}] "
                  f"p1={g['p_onesided']:.4f} | AURC={g['aurc']:.4f} | acc@80={g['acc_at_80']:.3f}")
        if "brier_oof" in t:
            for s in SIGNALS:
                b = t["brier_oof"][s]
                print(f"  {s} Brier OOF: {b['brier_oof']:.4f} vs const {b['brier_const_oof']:.4f}")
    print(f"\nTOP-2 (por D1): {top2}")
    for s in top2:
        print(f"  {s}: transfer Brier(frozen)={trans[s]['brier_frozen_d2']:.4f} vs "
              f"const(prev-D1)={trans[s]['brier_const_d1prev_d2']:.4f} "
              f"Δ={trans[s]['delta_mean']:+.4f} p1={trans[s]['p_onesided']:.4f}")
        print(f"  {s}: p-adj AUROC-D2={confirm[s]['d2_auroc_p_adj']:.4f} "
              f"p-adj Brier-D2={confirm[s]['d2_brier_p_adj']:.4f} "
              f"=> {'PASSA' if confirm[s]['passes'] else 'FALHA'}")
    print(f"\nResultados -> {OUT/'bakeoff_phase1_results.json'}")


if __name__ == "__main__":
    main()
