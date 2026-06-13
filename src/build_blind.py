"""
Constrói o pacote de anotação CEGA a partir de data/results/diag_gsm8k.json
(53 itens discordantes × 2 modelos = 106 outputs).

- Cada output recebe uma chave opaca; identidade base/adapter NÃO vai nos itens.
- Ordem baralhada (seed fixo). O mapa chave→(item, modelo) fica num ficheiro
  separado que o anotador NÃO lê.
- Divide em chunks para anotadores independentes.

Uso: python -m src.build_blind
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .floor_gsm8k import DATA, gold_answer

SEED = 7
CHUNKS = 3
OUT = Path("data/results/blind")


def main() -> None:
    rows = [json.loads(l) for l in Path(DATA).read_text(encoding="utf-8").splitlines() if l.strip()]
    diag = json.load(open("data/results/diag_gsm8k.json"))

    rng = random.Random(SEED)
    entries, key_map = [], {}
    for x in diag:
        q = rows[x["i"]]["question"]
        gold = gold_answer(rows[x["i"]]["answer"])
        for which in ("base", "adapter"):
            key = f"out_{rng.randrange(10**8):08d}"
            key_map[key] = {"i": x["i"], "model": which}
            entries.append({"key": key, "question": q, "gold": gold,
                            "output": x[f"{which}_final"]})

    rng.shuffle(entries)
    OUT.mkdir(parents=True, exist_ok=True)
    per = (len(entries) + CHUNKS - 1) // CHUNKS
    for c in range(CHUNKS):
        chunk = entries[c * per:(c + 1) * per]
        Path(OUT / f"items_chunk{c}.json").write_text(
            json.dumps(chunk, ensure_ascii=False, indent=2))
        print(f"chunk{c}: {len(chunk)} outputs")
    Path(OUT / "key_map.json").write_text(json.dumps(key_map, indent=2))
    print(f"total {len(entries)} outputs -> {OUT}/ (key_map.json é PRIVADO do anotador)")


if __name__ == "__main__":
    main()
