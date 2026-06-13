"""
Validação PRÉ-TREINO de um dataset {"messages": [...]} (gates 1-3 do Codex):
1. cada registo tem 4 mensagens estruturadas user/assistant/user/assistant;
2. replica a tokenização do ChatDataset do MLX (template UMA vez; offset =
   template(messages[:-1], add_generation_prompt)) e DECODIFICA os tokens
   supervisionados de amostras;
3. asserta que o supervisionado é exatamente o último turno de assistant
   ("<think>...</think>...Confiança: N%" + fim-de-turno) e nada mais.

Uso: python -m src.check_dataset --data data/train/twoturn3.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlx_lm import load
from .infer import DEFAULT_MODEL


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--allow-no-think", action="store_true",
                   help="variante (b): alvo sem prefixo <think> é esperado")
    args = p.parse_args()

    rows = [json.loads(l) for l in Path(args.data).read_text().splitlines() if l.strip()]
    for r in rows:
        ms = r["messages"]
        assert len(ms) == 4, f"esperava 4 mensagens, tem {len(ms)}"
        assert [m["role"] for m in ms] == ["user", "assistant", "user", "assistant"]
        assert ms[-1]["content"].rstrip("%").rstrip("0123456789").endswith("Confiança: "), \
            f"último turno inesperado: {ms[-1]['content']!r}"
    print(f"[1/3] OK: {len(rows)} registos, todos 4-msg user/assistant/user/assistant")

    _, tok = load(args.model)
    sup_lens = []
    for k, r in enumerate(rows):
        ms = r["messages"]
        full = tok.apply_chat_template(ms, return_dict=False)
        offset = len(tok.apply_chat_template(ms[:-1], add_generation_prompt=True,
                                             return_dict=False))
        sup = full[offset:]
        sup_lens.append(len(sup))
        text = tok.decode(sup)
        if k < args.samples:
            print(f"\n[2/3] amostra {k}: {len(full)} tokens, {len(sup)} supervisionados:")
            print(repr(text))
        assert "Confiança:" in text, "alvo não contém 'Confiança:'"
        if not args.allow_no_think:
            assert "<think>" in text, "alvo não contém '<think>' (canal de thinking ausente!)"
        # nada do diálogo anterior pode vazar para o supervisionado
        assert ms[0]["content"][:40] not in text and ms[1]["content"][-40:] not in text, \
            "fuga de contexto para os tokens supervisionados"
    print(f"\n[3/3] OK: supervisionados = só o último turno (média {sum(sup_lens)/len(sup_lens):.1f} "
          f"tokens/registo, total {sum(sup_lens)}). Pronto para treinar com --mask-prompt.")


if __name__ == "__main__":
    main()
