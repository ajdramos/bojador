"""
Estatísticas do GSM8K emparelhado (protocolo pré-registado, plano do Codex):
- accuracy ESTRITA (#### <número>) e TOLERANTE (rubrica; contraditório=erro)
  para base e adapter;
- matriz emparelhada base→adapter (ambos os scores);
- McNemar exato (binomial nos discordantes) + bootstrap emparelhado 95% CI;
- taxas separadas: contradição, truncagem, não-conformidade de formato.

Uso: python -m src.report_gsm8k_paired --slug paired_tt2
"""
from __future__ import annotations

import argparse
import json
import random
from math import comb
from pathlib import Path

from .score_gsm8k import tolerant


def mcnemar_exact(b: int, c: int) -> float:
    """p bilateral exato: binomial(b+c, 0.5) nos pares discordantes."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, j) for j in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_ci(diffs: list[int], it: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    deltas = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(it))
    return deltas[int(0.025 * it)], deltas[int(0.975 * it)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--slug", default="paired_tt2")
    args = p.parse_args()

    path = Path(f"data/results/floor_gsm8k_{args.slug}.jsonl")
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    n = len(recs)
    print(f"n={n} itens emparelhados ({path})\n")

    for mode in ("strict", "tolerant"):
        ok = {"base": [], "adapter": []}
        cats = {"base": {}, "adapter": {}}
        for r in recs:
            for w in ("base", "adapter"):
                if mode == "strict":
                    o = r[w]["ok_strict"]
                    cat = "correto" if o else "errado"
                else:
                    cat, _ = tolerant(r[w]["final"], r["gold"])
                    o = cat == "correto"
                ok[w].append(int(o))
                cats[w][cat] = cats[w].get(cat, 0) + 1
        ab = sum(1 for b, a in zip(ok["base"], ok["adapter"]) if b and a)
        b_only = sum(1 for b, a in zip(ok["base"], ok["adapter"]) if b and not a)
        a_only = sum(1 for b, a in zip(ok["base"], ok["adapter"]) if not b and a)
        nn = n - ab - b_only - a_only
        accb, acca = sum(ok["base"]) / n, sum(ok["adapter"]) / n
        diffs = [a - b for b, a in zip(ok["base"], ok["adapter"])]
        lo, hi = boot_ci(diffs)
        print(f"== {mode.upper()} ==")
        print(f"  base {accb:.3f} | adapter {acca:.3f} | Δ {acca-accb:+.3f} "
              f"[boot95 {lo:+.3f},{hi:+.3f}] | McNemar p={mcnemar_exact(b_only, a_only):.4f}")
        print(f"  matriz: ambos OK {ab} | só base {b_only} | só adapter {a_only} | nenhum {nn}")
        if mode == "tolerant":
            for w in ("base", "adapter"):
                print(f"  categorias {w}: {dict(sorted(cats[w].items()))}")
    # taxas auxiliares
    import statistics
    for w in ("base", "adapter"):
        nofmt = sum(1 for r in recs if "####" not in r[w]["final"])
        lens = [r[w]["len_final"] for r in recs]
        times = [r[w]["time_s"] for r in recs]
        print(f"{w}: sem '####' {nofmt}/{n} | len_final mediana {statistics.median(lens):.0f} "
              f"| tempo mediano {statistics.median(times):.0f}s")


if __name__ == "__main__":
    main()
