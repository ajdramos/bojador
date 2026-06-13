"""
Triagem de CHECKPOINT (gate 5-6 do Codex): para um checkpoint LoRA intermédio,
mede em k itens GSM8K (primeiros k, como o floor):
- thinking-rate (fração com bloco <think> não-vazio) — o canário do tt2;
- accuracy estrita corrente;
- comprimentos medianos (thinking e final).

Checkpoints do mlx_lm: {dir}/{NNNNNNN}_adapters.safetensors. Para avaliar um
passo intermédio, monta um dir temporário com adapter_config.json + o ficheiro
renomeado para adapters.safetensors.

Uso: python -m src.eval_checkpoint --adapter-dir adapters/smollm3-tt3 --step 10 --k 20
     (sem --step: avalia o adapters.safetensors final do dir)
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import tempfile
from pathlib import Path

from mlx_lm import load
from .infer import ask, DEFAULT_MODEL
from .floor_gsm8k import DATA, PROMPT, gold_answer, pred_answer, as_num


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--max-tokens", type=int, default=2048)
    args = p.parse_args()

    src = Path(args.adapter_dir)
    if args.step is not None:
        ck = src / f"{args.step:07d}_adapters.safetensors"
        assert ck.exists(), f"checkpoint não existe: {ck}"
        tmp = Path(tempfile.mkdtemp(prefix=f"ckpt{args.step}_"))
        shutil.copy(src / "adapter_config.json", tmp / "adapter_config.json")
        shutil.copy(ck, tmp / "adapters.safetensors")
        adapter_path = str(tmp)
    else:
        adapter_path = str(src)

    rows = [json.loads(l) for l in Path(DATA).read_text().splitlines() if l.strip()][: args.k]
    model, tok = load(args.model, adapter_path=adapter_path)

    think_n, ok_n, lt, lf = 0, 0, [], []
    for i, r in enumerate(rows):
        ans = ask(model, tok, PROMPT.format(q=r["question"]), think=True,
                  max_tokens=args.max_tokens)
        has_think = bool(ans.thinking and ans.thinking.strip())
        think_n += has_think
        pred = pred_answer(ans.final)
        ok = as_num(pred) is not None and as_num(pred) == as_num(gold_answer(r["answer"]))
        ok_n += ok
        lt.append(len(ans.thinking or ""))
        lf.append(len(ans.final))
        print(f"[{i+1}/{len(rows)}] think={'S' if has_think else 'N'} "
              f"{'OK' if ok else 'X '}  (rate={think_n/(i+1):.2f} acc={ok_n/(i+1):.2f})",
              flush=True)

    tag = f"step {args.step}" if args.step is not None else "final"
    print(f"\nCHECKPOINT {args.adapter_dir} [{tag}] k={len(rows)}: "
          f"thinking-rate {think_n}/{len(rows)} = {think_n/len(rows):.2f} | "
          f"acc estrita {ok_n}/{len(rows)} = {ok_n/len(rows):.2f} | "
          f"len_think mediana {statistics.median(lt):.0f} | len_final mediana {statistics.median(lf):.0f}")


if __name__ == "__main__":
    main()
