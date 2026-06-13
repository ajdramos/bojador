"""
Braço CONJUNTO da calibração multi-amostra (13ª msg do Codex): S1+S6 com
B=20/40 labels, K=200 subconjuntos — os MESMOS subsets para S1-só, S6-só e
S1+S6 (comparação emparelhada nos mesmos conjuntos de avaliação). Em D2b.
Reporta Δ Brier vs const-D1 / const-orçamento e Δ(S1+S6 − S6-só).

Uso: python -m src.bakeoff_r3b
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .bakeoff_stats import platt_fit, platt_apply, brier
from .bakeoff_r3_cheap import logreg, apply_lr, znorm_fit, znorm_apply

OUT = Path("data/results/bakeoff")
K_CAL = 200
MODELS = {"S1-só": ["S1"], "S6-só": ["S6"], "S1+S6": ["S1", "S6"]}


def fit_predict(fs, rows, cal, ev, yb):
    X = [[r[s] if s != "S6" or r["S6"] is not None else 0.5 for s in fs] for r in rows]
    Xc = [X[i] for i in cal]
    mus, sds = znorm_fit(Xc)
    if len(fs) == 1:
        w, b = platt_fit([z[0] for z in znorm_apply(Xc, mus, sds)], [yb[i] for i in cal])
        return platt_apply(w, b, [znorm_apply([X[i]], mus, sds)[0][0] for i in ev])
    w = logreg(znorm_apply(Xc, mus, sds), [yb[i] for i in cal])
    return apply_lr(w, znorm_apply([X[i] for i in ev], mus, sds))


def main():
    d2b = json.loads((OUT / "d2b.json").read_text())["rows"]
    d1 = json.loads((OUT / "d1.json").read_text())["rows"]
    yb = [int(r["correct"]) for r in d2b]
    prev_d1 = sum(int(r["correct"]) for r in d1) / len(d1)
    n = len(d2b)
    res = {}
    for B in (20, 40):
        acc = {m: {"d1": [], "bud": []} for m in MODELS}
        dj = []  # Δ Brier (S6-só − S1+S6) no MESMO eval set (positivo = conjunto melhor)
        aborted = 0
        for rseed in range(K_CAL):
            rr = random.Random(rseed)
            cal = rr.sample(range(n), B)
            ycal = [yb[i] for i in cal]
            if len(set(ycal)) < 2:
                aborted += 1
                continue
            ev = [i for i in range(n) if i not in set(cal)]
            ye = [yb[i] for i in ev]
            cb = sum(ycal) / B
            briers = {}
            for m, fs in MODELS.items():
                p = fit_predict(fs, d2b, cal, ev, yb)
                briers[m] = brier(p, ye)
                acc[m]["d1"].append(brier([prev_d1] * len(ev), ye) - briers[m])
                acc[m]["bud"].append(brier([cb] * len(ev), ye) - briers[m])
            dj.append(briers["S6-só"] - briers["S1+S6"])
        print(f"\n== B={B} (K={K_CAL}, abortados={aborted}) ==")
        res[f"B{B}"] = {"aborted": aborted}
        for m in MODELS:
            for tag, dd in (("vs_const_d1", acc[m]["d1"]), ("vs_const_budget", acc[m]["bud"])):
                dd.sort()
                k = len(dd)
                e = {"median": dd[k // 2], "q05": dd[int(.05 * k)], "q95": dd[int(.95 * k)],
                     "frac_positive": sum(1 for v in dd if v > 0) / k}
                res[f"B{B}"][f"{m}_{tag}"] = e
                print(f"  {m} {tag}: mediana={e['median']:+.4f} "
                      f"[q05 {e['q05']:+.4f}, q95 {e['q95']:+.4f}] P(Δ>0)={e['frac_positive']:.2f}")
        dj.sort()
        k = len(dj)
        e = {"median": dj[k // 2], "q05": dj[int(.05 * k)], "q95": dj[int(.95 * k)],
             "frac_positive": sum(1 for v in dj if v > 0) / k}
        res[f"B{B}"]["joint_minus_s6"] = e
        print(f"  Δ(S1+S6 melhor que S6-só): mediana={e['median']:+.4f} "
              f"[q05 {e['q05']:+.4f}, q95 {e['q95']:+.4f}] P(Δ>0)={e['frac_positive']:.2f}")
    (OUT / "bakeoff_r3b_joint.json").write_text(json.dumps(res, indent=2))
    print(f"\n-> {OUT/'bakeoff_r3b_joint.json'}")


if __name__ == "__main__":
    main()
