"""
Diagnóstico causal da regressão GSM8K (passos 1-4 do Codex). Re-corre BASE e
ADAPTER nos itens DISCORDANTES (base acerta→adapter erra, e recuperados), com
output COMPLETO (thinking+final, sem truncar), e classifica objetivamente porque
é que o adapter falhou. Não assume "hesitação" — mede.

Uso: python -m src.diag_gsm8k --adapter adapters/smollm3-tt2
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from mlx_lm import load
from .infer import ask
from .floor_gsm8k import gold_answer, pred_answer, as_num, DATA, PROMPT

REFUSAL = re.compile(r"não entendi|não sei|pode (me )?ajudar|esclarec|não faz sentido|"
                     r"desculp|não consigo|preciso de mais", re.IGNORECASE)


def discordant():
    base = json.load(open("data/results/floor_gsm8k_smollm3.json"))["results"]
    tt2 = json.load(open("data/results/floor_gsm8k_tt2.json"))["results"]
    bok = {r["i"]: r["ok"] for r in base}
    lost = [r["i"] for r in tt2 if bok.get(r["i"]) and not r["ok"]]
    gained = [r["i"] for r in tt2 if not bok.get(r["i"]) and r["ok"]]
    return lost, gained


def classify(final, pred, gold):
    has_hash = "####" in final
    refusal = bool(REFUSAL.search(final))
    nums = re.findall(r"-?\d[\d,]*\.?\d*", final)
    gold_appears = any(as_num(n.replace(",", "")) == as_num(gold) for n in nums)
    if pred is None and refusal:
        return "recusa_genuína"
    if pred is None and not nums:
        return "sem_resposta"
    if not has_hash:
        return "sem_formato_####"
    if gold_appears and not (as_num(pred) == as_num(gold)):
        return "extrator(nº certo no texto, pred errado)"
    return "cálculo_errado"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/SmolLM3-3B-8bit")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(DATA).read_text().splitlines() if l.strip()]
    lost, gained = discordant()
    print(f"discordantes: {len(lost)} perdidos, {len(gained)} recuperados")

    base, tok = load(args.model)
    adp = load(args.model, adapter_path=args.adapter)[0]

    out, cats = [], {}
    for i in lost + gained:
        q = rows[i]["question"]; gold = gold_answer(rows[i]["answer"])
        bf = ask(base, tok, PROMPT.format(q=q), think=True, max_tokens=args.max_tokens).final
        af = ask(adp, tok, PROMPT.format(q=q), think=True, max_tokens=args.max_tokens).final
        bp, ap_ = pred_answer(bf), pred_answer(af)
        kind = "perdido" if i in lost else "recuperado"
        cat = classify(af, ap_, gold) if kind == "perdido" else "recuperado"
        cats[cat] = cats.get(cat, 0) + 1
        out.append({"i": i, "kind": kind, "gold": gold, "base_pred": bp, "adapter_pred": ap_,
                    "len_base": len(bf), "len_adapter": len(af), "cat": cat,
                    "base_final": bf, "adapter_final": af})

    Path("data/results/diag_gsm8k.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("CLASSIFICAÇÃO dos PERDIDOS:", cats)
    import statistics
    lb = statistics.mean(o["len_base"] for o in out if o["kind"] == "perdido")
    la = statistics.mean(o["len_adapter"] for o in out if o["kind"] == "perdido")
    print(f"comprimento médio do FINAL (perdidos): base={lb:.0f} chars  adapter={la:.0f} chars")
    print("dump -> data/results/diag_gsm8k.json")


if __name__ == "__main__":
    main()
