"""
Treino #4: mistura os dados de disposição (disp3) com uma ÂNCORA de capacidade
(fatia de GSM8K-train, respondida normalmente) para o modelo não colapsar a
geração nem perder accuracy enquanto aprende a reportar confiança. ~25% âncora.

Uso: python -m src.build_disp4 [--anchor 45]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--anchor", type=int, default=45)
    p.add_argument("--out", default="data/train/disp4.jsonl")
    args = p.parse_args()

    disp = [json.loads(l) for l in Path("data/train/disp3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gsm = [json.loads(l) for l in Path("data/floor/gsm8k_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    rng = random.Random(0)
    anchor = []
    for r in gsm[: args.anchor]:
        anchor.append({"messages": [
            {"role": "user", "content": f"Resolve, passo a passo: {r['question']}"},
            {"role": "assistant", "content": r["answer"]}]})

    recs = disp + anchor
    rng.shuffle(recs)
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Escritos {len(recs)} -> {out}  (disposição={len(disp)}, âncora GSM8K={len(anchor)}, "
          f"âncora={len(anchor)/len(recs)*100:.0f}%)")


if __name__ == "__main__":
    main()
