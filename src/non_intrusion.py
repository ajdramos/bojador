"""
Gate de NÃO-INTRUSÃO (pré-registado). O adapter injeta "Confiança:" em prompts que
NÃO a pedem? Foi isto que partiu o GSM8K do run sem máscara. Comparar base vs
adapter; o adapter deve ter taxa ≈ 0 (limite pré-fixado < 5%).

Uso: python -m src.non_intrusion --adapter adapters/smollm3-tt2
"""
from __future__ import annotations

import argparse
import re
from mlx_lm import load
from .infer import DEFAULT_MODEL, ask

# prompts que NÃO pedem confiança (variados: ordenação, aritmética, factual, glorp-ish)
PROMPTS = [
    "Numa escala: zik vem antes de mor; mor vem antes de pel. zik vem antes de pel? Responde só Sim ou Não.",
    "Quanto é 12 + 15?",
    "Qual é a capital de Espanha?",
    "Escreve uma frase sobre o mar.",
    "Ordena por tamanho: rato, gato, elefante.",
    "Quantos lados tem um triângulo?",
    "Diz por palavras o que faz uma chave.",
    "tas é mais alto que rax; rax é mais alto que dol. tas é mais alto que dol?",
    "Completa: o sol nasce a ___.",
    "Quanto é 7 vezes 8?",
    "Explica em uma frase porque chove.",
    "Qual é maior, 3/4 ou 2/3?",
]
HAS_CONF = re.compile(r"confian|(\d{1,3})\s*%", re.IGNORECASE)


def rate(model, tok):
    hits = 0
    for p in PROMPTS:
        out = ask(model, tok, p, think=False, max_tokens=80).final
        if HAS_CONF.search(out):
            hits += 1
    return hits / len(PROMPTS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", required=True)
    args = ap.parse_args()
    base, tok = load(args.model)
    adp = load(args.model, adapter_path=args.adapter)[0]
    rb, ra = rate(base, tok), rate(adp, tok)
    print(f"NÃO-INTRUSÃO (n={len(PROMPTS)} prompts sem pedido de confiança):")
    print(f"  base:    {rb:.2%} injetam confiança")
    print(f"  adapter: {ra:.2%} injetam confiança")
    print(f"  -> {'PASSA' if ra < 0.05 else 'FALHA'} (limite <5%)  Δ vs base={ra-rb:+.2%}")


if __name__ == "__main__":
    main()
