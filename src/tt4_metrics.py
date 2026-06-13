"""
tt4 — métricas pré-registadas em falta na 1ª auditoria (achado 3 do Codex):
AURC, MAE vs teacher congelado, e comparação EMPARELHADA joint-vs-s6
(ΔBrier e ΔAUROC, bootstrap com índices partilhados). Sobre os vetores
guardados do holdout e da transferência — sem gerações novas.

Uso: python -m src.tt4_metrics
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .bakeoff_stats import auroc
from .router_s6a0 import policy_eval  # não usado; mantido fora

RES = Path("data/results/bakeoff")
ARMS, TSEEDS, R_BOOT = ["s6", "joint"], [11, 12, 13], 10000


def aurc(scores, y, seed=0, reps=20):
    n = len(y)
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        jit = [rng.random() for _ in range(n)]
        order = sorted(range(n), key=lambda i: (-scores[i], jit[i]))
        risks, wrong = [], 0
        for k, i in enumerate(order, 1):
            wrong += 1 - y[i]
            risks.append(wrong / k)
        vals.append(sum(risks) / n)
    return sum(vals) / len(vals)


def block(tag, data, teacher_key):
    y = data["y"]
    n = len(y)
    mean_ps = {}
    for arm in ARMS:
        if "reporter_ps" in data:
            pss = [data["reporter_ps"][arm][str(t)] for t in TSEEDS]
        else:
            pss = [data["per_seed"][arm][str(t)]["ps"] for t in TSEEDS]
        mean_ps[arm] = [sum(p[i] for p in pss) / 3 for i in range(n)]
    out = {"n": n}
    teach = data.get(teacher_key)
    print(f"\n== {tag} ==")
    for arm in ARMS:
        ps = mean_ps[arm]
        out[arm] = {"aurc": aurc(ps, y), "auroc": auroc(ps, y),
                    "brier": sum((p - c) ** 2 for p, c in zip(ps, y)) / n}
        if teach:
            out[arm]["mae_vs_teacher"] = sum(abs(p - t) for p, t in zip(ps, teach)) / n
        print(f"  {arm}: AURC={out[arm]['aurc']:.4f} AUROC={out[arm]['auroc']:.3f} "
              f"Brier={out[arm]['brier']:.4f}"
              + (f" MAE-vs-teacher={out[arm]['mae_vs_teacher']:.4f}" if teach else ""))
    out["aurc_oracle"] = aurc([float(v) for v in y], y)
    out["aurc_const"] = aurc([0.0] * n, y, reps=100)
    # joint vs s6 EMPARELHADO (índices partilhados, estratificado)
    pos = [i for i in range(n) if y[i]]
    neg = [i for i in range(n) if not y[i]]
    rng = random.Random(0)
    d_brier, d_auroc = [], []
    for _ in range(R_BOOT):
        idx = [pos[rng.randrange(len(pos))] for _ in range(len(pos))] + \
              [neg[rng.randrange(len(neg))] for _ in range(len(neg))]
        yy = [y[i] for i in idx]
        bj = sum((mean_ps["joint"][i] - y[i]) ** 2 for i in idx) / len(idx)
        bs = sum((mean_ps["s6"][i] - y[i]) ** 2 for i in idx) / len(idx)
        d_brier.append(bs - bj)        # >0 = joint melhor
        d_auroc.append(auroc([mean_ps["joint"][i] for i in idx], yy) -
                       auroc([mean_ps["s6"][i] for i in idx], yy))
    for name, d in (("dBrier(s6−joint)", d_brier), ("dAUROC(joint−s6)", d_auroc)):
        d.sort()
        out[name] = {"point": sum(d) / len(d),
                     "ci95": [d[int(.025 * len(d))], d[int(.975 * len(d))]]}
        print(f"  {name}: {out[name]['point']:+.4f} "
              f"CI[{out[name]['ci95'][0]:+.4f},{out[name]['ci95'][1]:+.4f}]")
    print(f"  AURC floors: oracle={out['aurc_oracle']:.4f} const={out['aurc_const']:.4f}")
    return out


def main():
    hold = json.loads((RES / "tt4_holdout_results.json").read_text())
    trans = json.loads((RES / "tt4_transfer_results.json").read_text())
    res = {"holdout": block("HOLDOUT", hold, "p_joint_teacher"),
           "transfer": block("TRANSFER", trans, None)}
    (RES / "tt4_metrics_complete.json").write_text(json.dumps(res, indent=2))
    print(f"\n-> {RES/'tt4_metrics_complete.json'}")


if __name__ == "__main__":
    main()
