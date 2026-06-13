"""
Fine-tune SmolLM3-3B with LoRA via mlx_lm.

mlx_lm.lora expects a data directory containing train.jsonl and valid.jsonl,
each line a chat record: {"messages": [...]}. This module splits your generated
data and emits (or runs) the training command.

Run:
    python -m src.train_lora --data data/train/train.jsonl --out adapters/
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

# Treinamos no MESMO modelo que avaliamos (8-bit) para o baseline ser comparável
# e evitar baixar a full-precision (~6GB). QLoRA-style: base quantizada congelada,
# adaptadores em fp. (Se a qualidade exigir, trocar pela full-precision e
# RE-MEDIR o baseline nessa base.)
BASE = "mlx-community/SmolLM3-3B-8bit"


def split(data_jsonl: str, out_dir: str, valid_frac: float = 0.1, seed: int = 0) -> str:
    rows = [json.loads(l) for l in Path(data_jsonl).read_text().splitlines() if l.strip()]
    random.Random(seed).shuffle(rows)
    k = max(1, int(len(rows) * valid_frac))
    valid, train = rows[:k], rows[k:]
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train))
    (d / "valid.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in valid))
    print(f"train={len(train)}  valid={len(valid)} -> {out_dir}")
    return out_dir


def train(data_dir: str, adapter_dir: str, iters: int, batch_size: int, lr: float,
          run: bool, model: str = BASE, mask_prompt: bool = False,
          steps_per_save: int | None = None, train_seed: int | None = None):
    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", model,
        "--train",
        "--data", data_dir,
        "--adapter-path", adapter_dir,
        "--iters", str(iters),
        "--batch-size", str(batch_size),
        "--learning-rate", str(lr),
    ]
    if steps_per_save:
        cmd += ["--save-every", str(steps_per_save)]
    if train_seed is not None:
        cmd += ["--seed", str(train_seed)]
    if mask_prompt:
        cmd.append("--mask-prompt")   # loss SÓ na completion (ver bug repetido nos #1-#tt)
    print("CMD:", " ".join(cmd))
    if run:
        subprocess.run(cmd, check=True)
        # verificar que o adapter ficou mesmo com mask_prompt pedido
        import json as _json
        cfg = Path(adapter_dir) / "adapter_config.json"
        if cfg.exists():
            got = _json.loads(cfg.read_text()).get("mask_prompt")
            print(f"[verificação] mask_prompt no adapter_config = {got} (pedido: {mask_prompt})")
    else:
        print("(dry run -- pass --run to execute. Check mlx_lm.lora --help for "
              "flag names in your installed version.)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="train.jsonl produced by gen_data.py")
    p.add_argument("--model", default=BASE)
    p.add_argument("--data-dir", default="data/train/mlx")
    p.add_argument("--out", default="adapters/")
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--run", action="store_true")
    p.add_argument("--mask-prompt", action="store_true",
                   help="loss só na completion (CONFIRMAR no adapter_config: mask_prompt=true)")
    p.add_argument("--steps-per-save", type=int, default=None,
                   help="guardar checkpoints intermédios a cada N passos")
    p.add_argument("--train-seed", type=int, default=None,
                   help="seed do mlx_lm (PRNG do treino) — OBRIGATÓRIO p/ multi-seed")
    args = p.parse_args()

    data_dir = split(args.data, args.data_dir)
    train(data_dir, args.out, args.iters, args.batch_size, args.lr, args.run, args.model,
          args.mask_prompt, args.steps_per_save, args.train_seed)


if __name__ == "__main__":
    main()
