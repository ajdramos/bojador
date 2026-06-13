"""
tt4 — curva de recalibração no destino, VERSIONADA (achado 3 da auditoria: a
versão anterior foi calculada inline e não deixou script nem artefacto).

Sobre os vetores gravados da transferência: para cada sinal (ensemble de cada
braço + S6 bruto), K=200 subconjuntos de B∈{20,40} labels do destino → Platt
re-ajustado (mesma maquinaria/normalização da fase 1) → Brier no resto.
Reporta zero-shot vs mediana/quantis recalibrados. Sem gerações novas.

Uso: python -m src.tt4_recalib
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .bakeoff_stats import platt_fit, platt_apply

RES = Path("data/results/bakeoff")
K_CAL, TSEEDS = 200, [11, 12, 13]


def curve(xs, y, tag, res):
    n = len(y)
    zs = sum((p - c) ** 2 for p, c in zip(xs, y)) / n
    res[tag] = {"zero_shot": zs}
    for B in (20, 40):
        bs, aborted = [], 0
        for r in range(K_CAL):
            rr = random.Random(r)
            cal = rr.sample(range(n), B)
            ycal = [y[i] for i in cal]
            if len(set(ycal)) < 2:
                aborted += 1
                continue
            ev = [i for i in range(n) if i not in set(cal)]
            xc = [xs[i] for i in cal]
            mu = sum(xc) / B
            sd = ((sum((v - mu) ** 2 for v in xc) / B) ** 0.5) or 1.0
            w, b = platt_fit([(v - mu) / sd for v in xc], ycal)
            pe = platt_apply(w, b, [(xs[i] - mu) / sd for i in ev])
            bs.append(sum((p - y[i]) ** 2 for p, i in zip(pe, ev)) / len(ev))
        bs.sort()
        k = len(bs)
        res[tag][f"B{B}"] = {"median": bs[k // 2], "q05": bs[int(.05 * k)],
                             "q95": bs[int(.95 * k)], "aborted": aborted}
    e = res[tag]
    print(f"  {tag:<16} zero-shot={e['zero_shot']:.4f}  "
          f"B20={e['B20']['median']:.4f}  B40={e['B40']['median']:.4f}")


def main():
    data = json.loads((RES / "tt4_transfer_results.json").read_text())
    y = data["y"]
    n = len(y)
    res = {"n": n, "K": K_CAL}
    print("Curva de recalibração no destino (transferência HellaSwag):")
    for arm in ("s6", "joint"):
        ens = [sum(data["reporter_ps"][arm][str(t)][i] for t in TSEEDS) / 3
               for i in range(n)]
        curve(ens, y, f"{arm}-reporter", res)
    curve(data["s6_fill"], y, "S6-bruto", res)
    (RES / "tt4_recalib_curve.json").write_text(json.dumps(res, indent=2))
    print(f"-> {RES/'tt4_recalib_curve.json'}")


if __name__ == "__main__":
    main()
