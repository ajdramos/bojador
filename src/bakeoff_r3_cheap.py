"""
Ronda barata (pré-registo 2026-06-10): só computação sobre dados existentes.
A) Informação condicional: S6-só vs S1-só vs S1+S6, fit em D2 (fase-1 ARC),
   avaliação em D2b (disjunto). ΔAUROC(S1+S6 − S6) emparelhado.
B) Calibração multi-amostra: K=200 subconjuntos aleatórios de 20/40 itens de
   D2b como calibração, avaliação nos restantes; distribuição dos Δ Brier.

Uso: python -m src.bakeoff_r3_cheap
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .bakeoff_stats import auroc, platt_fit, platt_apply, brier

OUT = Path("data/results/bakeoff")
R_BOOT, K_CAL = 10000, 200


def _sig(z):
    """sigmoid numericamente estável (dados separáveis → |z| grande)."""
    z = max(-60.0, min(60.0, z))
    return 1 / (1 + math.exp(-z))


def logreg(X, y, lam=1e-4, iters=100):
    """logística multi-feature (Newton; mesmo L2/solver da fase 1)."""
    d = len(X[0])
    n = len(y)
    prev = max(min(sum(y) / n, 1 - 1e-6), 1e-6)
    w = [0.0] * d + [math.log(prev / (1 - prev))]  # último = bias
    for _ in range(iters):
        g = [0.0] * (d + 1)
        H = [[0.0] * (d + 1) for _ in range(d + 1)]
        for xi, yi in zip(X, y):
            z = sum(w[j] * xi[j] for j in range(d)) + w[d]
            p = _sig(z)
            diff, v = p - yi, p * (1 - p)
            xe = list(xi) + [1.0]
            for j in range(d + 1):
                g[j] += diff * xe[j]
                for k in range(d + 1):
                    H[j][k] += v * xe[j] * xe[k]
        for j in range(d):
            g[j] += lam * w[j]
            H[j][j] += lam
        # resolve H Δ = g (eliminação de Gauss)
        A = [row[:] + [g[i]] for i, row in enumerate(H)]
        m = d + 1
        for c in range(m):
            piv = max(range(c, m), key=lambda r: abs(A[r][c]))
            A[c], A[piv] = A[piv], A[c]
            if abs(A[c][c]) < 1e-12:
                return w
            for r in range(c + 1, m):
                f = A[r][c] / A[c][c]
                for cc in range(c, m + 1):
                    A[r][cc] -= f * A[c][cc]
        delta = [0.0] * m
        for r in range(m - 1, -1, -1):
            delta[r] = (A[r][m] - sum(A[r][c] * delta[c] for c in range(r + 1, m))) / A[r][r]
        w = [w[j] - delta[j] for j in range(m)]
        if sum(abs(x) for x in delta) < 1e-10:
            break
    return w


def apply_lr(w, X):
    d = len(X[0])
    return [_sig(sum(w[j] * xi[j] for j in range(d)) + w[d]) for xi in X]


def feats(rows, names):
    def val(r, s):
        return r[s] if s != "S6" or r["S6"] is not None else 0.5
    return [[val(r, s) for s in names] for r in rows]


def znorm_fit(X):
    d = len(X[0])
    mus = [sum(x[j] for x in X) / len(X) for j in range(d)]
    sds = [((sum((x[j] - mus[j]) ** 2 for x in X) / len(X)) ** 0.5) or 1.0 for j in range(d)]
    return mus, sds


def znorm_apply(X, mus, sds):
    return [[(x[j] - mus[j]) / sds[j] for j in range(len(mus))] for x in X]


def main():
    d2 = json.loads((OUT / "d2.json").read_text())["rows"]
    d2b = json.loads((OUT / "d2b.json").read_text())["rows"]
    y2 = [int(r["correct"]) for r in d2]
    yb = [int(r["correct"]) for r in d2b]
    res = {}

    # ---- A) informação condicional ----
    print("== A) Informação condicional (fit D2 → eval D2b) ==")
    models = {"S6-só": ["S6"], "S1-só": ["S1"], "S1+S6": ["S1", "S6"]}
    probs_b = {}
    for name, fs in models.items():
        X2 = feats(d2, fs)
        mus, sds = znorm_fit(X2)
        w = logreg(znorm_apply(X2, mus, sds), y2)
        Xb = znorm_apply(feats(d2b, fs), mus, sds)
        p = apply_lr(w, Xb)
        probs_b[name] = p
        res[name] = {"auroc_d2b": auroc(p, yb), "brier_d2b": brier(p, yb),
                     "coefs": w}
        print(f"  {name}: AUROC(D2b)={res[name]['auroc_d2b']:.3f} "
              f"Brier={res[name]['brier_d2b']:.4f} coefs={[round(c,3) for c in w]}")
    pos = [i for i in range(len(yb)) if yb[i]]
    neg = [i for i in range(len(yb)) if not yb[i]]
    rng = random.Random(0)
    deltas = []
    for _ in range(R_BOOT):
        idx = [pos[rng.randrange(len(pos))] for _ in range(len(pos))] + \
              [neg[rng.randrange(len(neg))] for _ in range(len(neg))]
        yy = [yb[i] for i in idx]
        deltas.append(auroc([probs_b["S1+S6"][i] for i in idx], yy) -
                      auroc([probs_b["S6-só"][i] for i in idx], yy))
    ds = sorted(deltas)
    res["delta_joint_vs_s6"] = {"point": res["S1+S6"]["auroc_d2b"] - res["S6-só"]["auroc_d2b"],
                                "ci95": [ds[int(.025*len(ds))], ds[int(.975*len(ds))]]}
    print(f"  ΔAUROC(S1+S6 − S6-só) = {res['delta_joint_vs_s6']['point']:+.3f} "
          f"CI[{res['delta_joint_vs_s6']['ci95'][0]:+.3f},{res['delta_joint_vs_s6']['ci95'][1]:+.3f}]")

    # ---- B) calibração multi-amostra ----
    d1 = json.loads((OUT / "d1.json").read_text())["rows"]
    prev_d1 = sum(int(r["correct"]) for r in d1) / len(d1)
    print(f"\n== B) Calibração multi-amostra (K={K_CAL}; floor const-D1={prev_d1:.3f}) ==")
    res["multisample"] = {}
    n = len(d2b)
    for s in ("S1", "S6"):
        xall = [r[s] if s != "S6" or r["S6"] is not None else 0.5 for r in d2b]
        for B in (20, 40):
            dd1, ddb, aborted = [], [], 0
            for rseed in range(K_CAL):
                rr = random.Random(rseed)
                cal = rr.sample(range(n), B)
                ev = [i for i in range(n) if i not in set(cal)]
                ycal = [yb[i] for i in cal]
                if len(set(ycal)) < 2:
                    aborted += 1
                    continue
                xc = [xall[i] for i in cal]
                mu = sum(xc) / B
                sd = ((sum((v - mu) ** 2 for v in xc) / B) ** 0.5) or 1.0
                w, b = platt_fit([(v - mu) / sd for v in xc], ycal)
                pe = platt_apply(w, b, [(xall[i] - mu) / sd for i in ev])
                ye = [yb[i] for i in ev]
                bsig = brier(pe, ye)
                dd1.append(brier([prev_d1] * len(ev), ye) - bsig)
                cb = sum(ycal) / B
                ddb.append(brier([cb] * len(ev), ye) - bsig)
            for tag, dd in (("vs_const_d1", dd1), ("vs_const_budget", ddb)):
                dd.sort()
                k = len(dd)
                e = {"median": dd[k // 2], "q05": dd[int(.05*k)], "q95": dd[int(.95*k)],
                     "frac_positive": sum(1 for v in dd if v > 0) / k, "aborted": aborted}
                res["multisample"][f"{s}_B{B}_{tag}"] = e
                print(f"  {s} B={B} {tag}: mediana={e['median']:+.4f} "
                      f"[q05 {e['q05']:+.4f}, q95 {e['q95']:+.4f}] "
                      f"P(Δ>0)={e['frac_positive']:.2f} abortados={aborted}")

    (OUT / "bakeoff_r3_cheap.json").write_text(json.dumps(res, indent=2))
    print(f"\n-> {OUT/'bakeoff_r3_cheap.json'}")


if __name__ == "__main__":
    main()
