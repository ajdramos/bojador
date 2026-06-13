"""
GSM8K emparelhado: corre os MESMOS n itens em BASE e ADAPTER, intercalados por
item (item par: base primeiro; ímpar: adapter primeiro), outputs COMPLETOS
(thinking+final), tempos e comprimentos. Protocolo pré-registado no JOURNAL
(2026-06-09, plano do Codex).

Escreve JSONL incremental (crash-safe) + resumo. As estatísticas (estrito +
tolerante + McNemar + bootstrap) calculam-se à parte: src/report_gsm8k_paired.py.

Uso: python -u -m src.floor_gsm8k_paired --adapter adapters/smollm3-tt2 --n 200
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from mlx_lm import load
from .infer import ask, DEFAULT_MODEL
from .floor_gsm8k import DATA, PROMPT, gold_answer, pred_answer, as_num


def run_one(model, tok, q: str, max_tokens: int) -> dict:
    t0 = time.time()
    ans = ask(model, tok, PROMPT.format(q=q), think=True, max_tokens=max_tokens)
    return {"final": ans.final, "thinking": ans.thinking,
            "time_s": round(time.time() - t0, 1),
            "len_final": len(ans.final), "len_thinking": len(ans.thinking or "")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter", required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--slug", default="paired_tt2")
    args = p.parse_args()

    rows = [json.loads(l) for l in Path(DATA).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.n]

    print(f"A carregar base {args.model} + adapter {args.adapter} ...", flush=True)
    base, tok = load(args.model)
    adp, _ = load(args.model, adapter_path=args.adapter)

    out = Path(f"data/results/floor_gsm8k_{args.slug}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():  # retomar run interrompido
        for l in out.read_text().splitlines():
            if l.strip():
                done.add(json.loads(l)["i"])
        print(f"retomar: {len(done)} itens já feitos", flush=True)

    nb = na = 0
    with out.open("a") as f:
        for i, r in enumerate(rows):
            if i in done:
                continue
            gold = gold_answer(r["answer"])
            order = ["base", "adapter"] if i % 2 == 0 else ["adapter", "base"]
            rec: dict = {"i": i, "gold": gold, "order": order}
            for which in order:
                rec[which] = run_one(base if which == "base" else adp,
                                     tok, r["question"], args.max_tokens)
            for which in ("base", "adapter"):
                pred = pred_answer(rec[which]["final"])
                rec[which]["pred_strict"] = pred
                rec[which]["ok_strict"] = (as_num(pred) is not None
                                           and as_num(pred) == as_num(gold))
            nb += rec["base"]["ok_strict"]
            na += rec["adapter"]["ok_strict"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i+1}/{len(rows)}] gold={gold:>8} "
                  f"base={'OK' if rec['base']['ok_strict'] else 'X '} "
                  f"adp={'OK' if rec['adapter']['ok_strict'] else 'X '} "
                  f"(estrito corrente: base {nb} adp {na})", flush=True)

    print(f"\nFEITO -> {out}  (estatísticas: python -m src.report_gsm8k_paired --slug {args.slug})")


if __name__ == "__main__":
    main()
