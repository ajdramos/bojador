"""
Chão: GSM8K. Corre N problemas de matemática num modelo e mede accuracy.

Pontuação determinística: extrai o número final da resposta (depois de </think>)
e compara com o gabarito (o número depois de '####' no dataset). É o chão que
NÃO pode regredir.

Dataset (não versionado): data/floor/gsm8k_test.jsonl
    curl -L -o data/floor/gsm8k_test.jsonl \
      https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl

Uso:
    python -m src.floor_gsm8k --n 5            # smoke test
    python -m src.floor_gsm8k --n 100 --slug smollm3
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from mlx_lm import load
from .infer import ask, DEFAULT_MODEL

DATA = "data/floor/gsm8k_test.jsonl"
NUM = re.compile(r"-?\d[\d,]*\.?\d*")

PROMPT = (
    "Resolve o seguinte problema de matemática. Pensa passo a passo e termina a "
    "tua resposta com a resposta final na forma exata:\n#### <número>\n\n"
    "Problema: {q}"
)


def gold_answer(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def pred_answer(text: str) -> str | None:
    """Número final da resposta do modelo: prefere o que vem depois de '####'."""
    if "####" in text:
        tail = text.split("####")[-1]
        m = NUM.findall(tail)
        if m:
            return m[0].replace(",", "")
    m = NUM.findall(text)
    return m[-1].replace(",", "") if m else None


def as_num(x: str | None) -> float | None:
    if x is None:
        return None
    try:
        return float(x.rstrip(".").rstrip(","))
    except ValueError:
        return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--slug", default="smollm3")
    p.add_argument("--n", type=int, default=100, help="quantos problemas (primeiros N)")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--adapter", default=None, help="caminho do adaptador LoRA (opcional)")
    args = p.parse_args()

    rows = [json.loads(l) for l in Path(DATA).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.n]

    print(f"A carregar {args.model} ...{' +adapter ' + args.adapter if args.adapter else ''}")
    model, tokenizer = load(args.model, adapter_path=args.adapter)
    think = not args.no_think

    results, correct = [], 0
    for i, r in enumerate(rows):
        ans = ask(model, tokenizer, PROMPT.format(q=r["question"]), think=think, max_tokens=args.max_tokens)
        gold = gold_answer(r["answer"])
        pred = pred_answer(ans.final)
        ok = as_num(pred) is not None and as_num(pred) == as_num(gold)
        correct += int(ok)
        results.append({"i": i, "gold": gold, "pred": pred, "ok": ok,
                        "thinking": ans.thinking, "final": ans.final})  # COMPLETOS (gate auditoria)
        print(f"[{i+1}/{len(rows)}] gold={gold:>8} pred={str(pred):>8} {'OK' if ok else 'X'}  acc={correct/(i+1):.3f}", flush=True)

    acc = correct / len(rows) if rows else 0.0
    detail = Path(f"data/results/floor_gsm8k_{args.slug}.json")
    detail.parent.mkdir(parents=True, exist_ok=True)
    detail.write_text(json.dumps(
        {"model": args.model, "benchmark": "gsm8k", "n": len(rows),
         "thinking": think, "accuracy": acc, "correct": correct, "results": results},
        ensure_ascii=False, indent=2))
    print(f"\nACCURACY GSM8K ({args.slug}, n={len(rows)}, thinking={'ON' if think else 'OFF'}): "
          f"{correct}/{len(rows)} = {acc:.3f}")
    print(f"Detalhe -> {detail}")


if __name__ == "__main__":
    main()
