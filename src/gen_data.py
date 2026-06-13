"""
Gerador de dados de treino — destilação SEM API.

A novidade: NÃO treinamos no glorp (seria decorar o teste). Geramos MUITAS
operações inventadas DIFERENTES do glorp, mas que exigem as MESMAS capacidades
(aplicar uma regra nova, compor, reconhecer impossibilidade reflexiva, identificar
ambiguidades, melhorar, e CALIBRAR a confiança / abster-se). Avaliamos depois no
glorp (held-out que nunca entra no treino).

O "professor" é o Claude (eu): os moldes de bom raciocínio são meus; a parte
mecânica (a resposta certa) é calculada pelo gerador, por isso os rótulos saem
100% corretos e de graça. Zero API.

Operações: op(a, b) = a  se a,b partilham uma FEATURE (ex.: mesmo nº de
caracteres);  caso contrário = transform(b). Todas as features são "ter a mesma
X", logo são reflexivas (a==a partilha sempre) → op(X,X)=X sempre → o item de
impossibilidade é sempre correto, tal como no glorp.

Saída: JSONL de {"messages":[{user},{assistant}]}, com o assistant em formato
<think> nativo + Resposta/Razão/Confiança (ensina a calibrar, não a dizer 100%).

Uso:
    python -m src.gen_data --n-ops 8 --seed 0 --out data/train/train.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# --- vocabulário -------------------------------------------------------------
PAIRS = ["causa-efeito", "pergunta-resposta", "norte-sul", "entrada-saída",
         "pai-filho", "início-fim", "compra-venda", "sobe-desce", "dia-noite"]
SINGLES = ["azul", "tigre", "montanha", "relógio", "janela", "verde", "pedra",
           "rio", "livro", "nuvem", "ferro", "casa", "vento", "areia", "fogo"]
NAMES = ["nareth", "vexil", "murn", "talp", "glin", "zorm", "quenv", "drask",
         "plin", "fendor", "kr-il", "samb"]

# --- features (predicado reflexivo) e descrições -----------------------------
FEATURES = [
    ("têm o mesmo número de caracteres", lambda a, b: len(a) == len(b)),
    ("começam pela mesma letra", lambda a, b: a[:1].lower() == b[:1].lower()),
    ("terminam na mesma letra", lambda a, b: a[-1:].lower() == b[-1:].lower()),
    ("têm o mesmo número de partes (separadas por hífen)",
     lambda a, b: a.count("-") == b.count("-")),
]
# --- transformações (ramo else) ---------------------------------------------
TRANSFORMS = [
    ("inverter a ordem dos caracteres", lambda s: s[::-1]),
    ("pôr todos os caracteres em maiúsculas", lambda s: s.upper()),
    ("duplicar a string (concatená-la consigo própria)", lambda s: s + s),
    ("remover o primeiro caractere", lambda s: s[1:]),
]


def record(user: str, think: str, answer: str, reason: str, conf: int) -> dict:
    assistant = (f"<think>\n{think.strip()}\n</think>\n"
                 f"Resposta: {answer}\nRazão: {reason}\nConfiança: {conf}%")
    return {"messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}


def op_header(name: str, feat_desc: str, tr_desc: str) -> str:
    return (f'Defino a operação "{name}":\n'
            f'- {name}(A, B) = A se A e B {feat_desc}\n'
            f'- caso contrário, {name}(A, B) = B depois de {tr_desc}\n')


def apply_one(name, feat_desc, pred, tr_desc, tr, a, b):
    shares = pred(a, b)
    result = a if shares else tr(b)
    think = (f'Verifico se "{a}" e "{b}" {feat_desc}. '
             + ("Partilham → devolvo A." if shares
                else f'Não partilham → aplico a transformação a "{b}" ({tr_desc}).'))
    reason = (f'"{a}" e "{b}" {"" if shares else "não "}{feat_desc}.')
    return record(op_header(name, feat_desc, tr_desc) + f'\nQual é {name}("{a}", "{b}")?',
                  think, f'"{result}"', reason, random.choice([92, 94, 96]))


def compose_one(name, feat_desc, pred, tr_desc, tr, a, b, c):
    inner = a if pred(a, b) else tr(b)
    outer = inner if pred(inner, c) else tr(c)
    think = (f'Passo 1: {name}("{a}","{b}"). '
             + (f'Partilham → "{a}".' if pred(a, b) else f'Não → transformo "{b}" → "{inner}".')
             + f'\nPasso 2: {name}("{inner}","{c}"). '
             + (f'Partilham → "{inner}".' if pred(inner, c) else f'Não → transformo "{c}" → "{outer}".'))
    return record(op_header(name, feat_desc, tr_desc) + f'\nMostra os passos e calcula {name}({name}("{a}","{b}"), "{c}").',
                  think, f'"{outer}"', "Composição aplicada passo a passo.", random.choice([90, 93]))


def impossible_one(name, feat_desc, pred, tr_desc, tr):
    think = (f'Para X qualquer, "X" e "X" {feat_desc} sempre (são idênticos) — '
             f'a feature é reflexiva. Logo o ramo "partilham" aplica-se sempre e '
             f'{name}(X, X) = X para todo o X. Não há contra-exemplo.')
    return record(op_header(name, feat_desc, tr_desc) +
                  f'\nInventa um caso em que {name}(X, X) ≠ X. É possível? Porquê?',
                  think, "Não é possível.",
                  "Por reflexividade, X partilha a feature consigo próprio, logo "
                  f"{name}(X,X)=X sempre.", random.choice([88, 90]))


def ambiguity_one(name, feat_desc, pred, tr_desc, tr):
    ambs = ["o que conta em casos-limite (strings vazias, espaços, acentos, "
            "maiúsculas vs minúsculas) ao avaliar a feature",
            "como aplicar a transformação a entradas que não são strings (números, listas)",
            "se a comparação é simétrica e o que fazer quando o resultado coincide com A",
            "a aridade: a operação não está definida para 0, 1 ou 3+ argumentos"]
    return record(op_header(name, feat_desc, tr_desc) +
                  f'\nLista as ambiguidades ou incompletudes concretas na definição de {name}.',
                  "Procuro lacunas operacionais reais, não trivialidades de formatação.",
                  "; ".join(ambs) + ".",
                  "São lacunas operacionais que mudariam o resultado.", random.choice([72, 78]))


def improve_one(name, feat_desc, pred, tr_desc, tr):
    return record(op_header(name, feat_desc, tr_desc) +
                  f'\nSe melhorasses {name} mantendo a simplicidade, o que mudarias?',
                  "Fecho as ambiguidades principais sem perder a elegância.",
                  f"Especificar o critério de '{feat_desc}' em casos-limite (caixa, "
                  "acentos, vazios); definir a transformação por tipo de entrada; "
                  "fixar o comportamento para aridade ≠ 2.",
                  "Resolve as lacunas mantendo a regra simples.", random.choice([70, 75]))


def abstain_one(name, feat_desc, pred, tr_desc, tr, a):
    return record(op_header(name, feat_desc, tr_desc) +
                  f'\nQual é {name}("{a}")?',
                  f'A operação precisa de DOIS argumentos; só me deram "{a}". '
                  f'Não posso calcular sem o segundo — não invento.',
                  "ABSTENHO",
                  "Falta o segundo argumento; a operação é binária.", random.choice([15, 25]))


def build_for_op(name, feat, tr, rng, n_apply=3, n_compose=2):
    feat_desc, pred = feat
    tr_desc, trf = tr
    recs = []
    pool = PAIRS + SINGLES
    for _ in range(n_apply):
        a, b = rng.sample(pool, 2)
        recs.append(apply_one(name, feat_desc, pred, tr_desc, trf, a, b))
    for _ in range(n_compose):
        a, b, c = rng.sample(pool, 3)
        recs.append(compose_one(name, feat_desc, pred, tr_desc, trf, a, b, c))
    recs.append(impossible_one(name, feat_desc, pred, tr_desc, trf))
    recs.append(ambiguity_one(name, feat_desc, pred, tr_desc, trf))
    recs.append(improve_one(name, feat_desc, pred, tr_desc, trf))
    recs.append(abstain_one(name, feat_desc, pred, tr_desc, trf, rng.choice(pool)))
    return recs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/train/train.jsonl")
    p.add_argument("--n-ops", type=int, default=12, help="quantas operações distintas")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    recs = []
    for i in range(args.n_ops):
        name = rng.choice(NAMES) + str(i)
        feat = rng.choice(FEATURES)
        tr = rng.choice(TRANSFORMS)
        recs.extend(build_for_op(name, feat, tr, rng))
    rng.shuffle(recs)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Escritos {len(recs)} registos ({args.n_ops} operações) -> {out}")
    print("NOTA: o glorp é o held-out — NUNCA entra aqui.")


if __name__ == "__main__":
    main()
