"""
Chão (parte 2): benchmarks de escolha múltipla por logprob.

Sem geração. Para cada pergunta, calcula o logprob de cada opção (continuação) e
escolhe a de maior probabilidade. Determinístico e rápido (um forward-pass por
opção). É o caso limpo de confiança por logprob (opções comparáveis), ao
contrário do logprob de texto livre.

Benchmarks:
  arc       -> ARC-Challenge (allenai/ai2_arc)        métrica: acc_norm
  hellaswag -> HellaSwag (Rowan/hellaswag, validation) métrica: acc_norm
  winogrande-> Winogrande XL (validation)             métrica: acc (sufixo partilhado)

Métricas:
  acc      = argmax do logprob TOTAL da continuação
  acc_norm = argmax do logprob por token (normaliza o viés de comprimento)

Uso:
    python -m src.floor_mcq --bench arc --n 20            # smoke
    python -m src.floor_mcq --bench all --n 500 --slug smollm3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlx_lm import load
from .infer import DEFAULT_MODEL

BENCHES = ["arc", "hellaswag", "winogrande"]
HEADLINE = {"arc": "acc_norm", "hellaswag": "acc_norm", "winogrande": "acc"}


# --- loaders: devolvem lista de items normalizados ---------------------------
def load_arc(n: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for r in ds:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] not in labels:
            continue
        items.append({"type": "mcq", "ctx": f"Question: {r['question']}\nAnswer:",
                      "opts": [" " + t for t in texts], "gold": labels.index(r["answerKey"])})
        if len(items) >= n:
            break
    return items


def load_hellaswag(n: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("Rowan/hellaswag", split="validation")
    items = []
    for r in ds:
        if r["label"] == "":
            continue
        items.append({"type": "mcq", "ctx": r["ctx"],
                      "opts": [" " + e for e in r["endings"]], "gold": int(r["label"])})
        if len(items) >= n:
            break
    return items


def load_winogrande(n: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    items = []
    for r in ds:
        prefix, _, suffix = r["sentence"].partition("_")
        items.append({"type": "wino", "prefix": prefix, "suffix": suffix,
                      "opts": [r["option1"], r["option2"]], "gold": int(r["answer"]) - 1})
        if len(items) >= n:
            break
    return items


LOADERS = {"arc": load_arc, "hellaswag": load_hellaswag, "winogrande": load_winogrande}


# --- scorer ------------------------------------------------------------------
def cont_logprob(model, tokenizer, context: str, continuation: str) -> tuple[float, int]:
    """(logprob total da continuação, nº de tokens da continuação).

    ⚠️ NÃO migrar para scoring por chunks/KV-cache: a diferença de acumulação
    fp vira ~1-2% das previsões (verificado 2026-06-11, 100 itens ARC: 2 flips
    acc, 1 flip acc_norm, max|Δ|=0.25) e quebra a comparabilidade com o
    baseline do chão. As sequências MCQ são curtas — o forward completo é
    seguro em memória (pico medido ~3.5GB com clear_cache periódico)."""
    import mlx.core as mx
    ctx_ids = tokenizer.encode(context)
    full_ids = tokenizer.encode(context + continuation)
    cont_len = len(full_ids) - len(ctx_ids)
    if cont_len <= 0:
        cont_ids = tokenizer.encode(continuation)
        full_ids = ctx_ids + cont_ids
        cont_len = len(cont_ids)
    logits = model(mx.array(full_ids)[None])            # [1, T, V]
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tgt = mx.array(full_ids[1:])[None, :, None]         # tokens nas posições 1..T-1
    tok_lp = mx.take_along_axis(logp[:, :-1, :], tgt, axis=-1)[0, :, 0]  # [T-1]
    total = float(tok_lp[len(full_ids) - 1 - cont_len:].sum())
    return total, cont_len


def predict(model, tokenizer, item: dict) -> tuple[int, int]:
    """Devolve (pred_acc, pred_acc_norm) como índices da opção escolhida."""
    if item["type"] == "wino":
        scores = [cont_logprob(model, tokenizer, item["prefix"] + o, item["suffix"])
                  for o in item["opts"]]
    else:
        scores = [cont_logprob(model, tokenizer, item["ctx"], o) for o in item["opts"]]
    totals = [s[0] for s in scores]
    norms = [s[0] / max(1, s[1]) for s in scores]
    return totals.index(max(totals)), norms.index(max(norms))


def run_bench(model, tokenizer, bench: str, n: int) -> dict:
    import mlx.core as mx
    items = LOADERS[bench](n)
    acc = acc_norm = 0
    for j, it in enumerate(items):
        pa, pn = predict(model, tokenizer, it)
        if (j + 1) % 50 == 0:
            mx.clear_cache()  # higiene de memória (ver RUNBOOK)
        acc += int(pa == it["gold"])
        acc_norm += int(pn == it["gold"])
        if (j + 1) % 50 == 0:
            print(f"  {bench} {j+1}/{len(items)}  acc={acc/(j+1):.3f}", flush=True)
    k = len(items)
    return {"benchmark": bench, "n": k,
            "acc": acc / k if k else 0.0, "acc_norm": acc_norm / k if k else 0.0,
            "headline_metric": HEADLINE[bench],
            "headline": (acc_norm if HEADLINE[bench] == "acc_norm" else acc) / k if k else 0.0}


def main() -> None:
    from .infer import cap_memory

    cap_memory()
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--slug", default="smollm3")
    p.add_argument("--bench", default="all", choices=BENCHES + ["all"])
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--adapter", default=None, help="caminho do adaptador LoRA (opcional)")
    args = p.parse_args()

    benches = BENCHES if args.bench == "all" else [args.bench]
    print(f"A carregar {args.model} ...{' +adapter ' + args.adapter if args.adapter else ''}")
    model, tokenizer = load(args.model, adapter_path=args.adapter)

    out = {}
    for b in benches:
        r = run_bench(model, tokenizer, b, args.n)
        out[b] = r
        print(f"{b:<11} n={r['n']:<5} acc={r['acc']:.3f}  acc_norm={r['acc_norm']:.3f}  "
              f"[{r['headline_metric']} = {r['headline']:.3f}]")

    dest = Path(f"data/results/floor_mcq_{args.slug}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"model": args.model, "results": out}, ensure_ascii=False, indent=2))
    print(f"\nGuardado -> {dest}")


if __name__ == "__main__":
    main()
