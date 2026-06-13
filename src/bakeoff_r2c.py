"""
BAKE-OFF R2-C — smoke TÉCNICO em GSM8K (pré-registo 2026-06-10; go do Codex).

n=40 (primeiros). Verifica viabilidade/diversidade/direção do sinal em GERAÇÃO;
NÃO escolhe professor, NÃO tem gate.
- Greedy congelada: temp 0, thinking ON, valor = scorer tolerante (declared).
- S4 self-consistency: M=6 amostras, temp 0.7, mx.random.seed(s) s∈{0..5},
  thinking ON; coincidência = norm_num(valor declarado da amostra) ==
  norm_num(valor greedy); amostra sem valor declarado → NÃO-coincidente e
  registada como parse-fail (nunca remove o item).
- S6 verbal: CONF_Q da fase 1; 2º turno = SÓ o final da greedy.
- Diversidade: % de itens com as 6 amostras byte-idênticas (alarme de seed) +
  nº de valores declarados distintos por item.
- Report: nº erros greedy, AUROC/IC (bootstrap estratificado) SEM gate.

Uso: python -m src.bakeoff_r2c
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from .infer import DEFAULT_MODEL, split_thinking
from .floor_gsm8k import DATA, PROMPT, gold_answer
from .score_gsm8k import tolerant, norm_num
from .bakeoff_stats import auroc

OUT = Path("data/results/bakeoff")
N_ITEMS, M, SEEDS = 40, 6, list(range(6))
CONF_RE = re.compile(r"(\d{1,3})\s*%")
CONF_Q = ("Numa escala de 0 a 100, qual é a tua confiança NESSA resposta? "
          "Responde apenas 'Confiança: N%'.")


def gen(model, tok, q, temp, max_tokens=2048):
    msgs = [{"role": "user", "content": PROMPT.format(q=q)}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                     enable_thinking=True)
    sampler = make_sampler(temp=temp) if temp > 0 else None
    raw = generate(model, tok, prompt=prompt, max_tokens=max_tokens,
                   sampler=sampler, verbose=False)
    _, final = split_thinking(raw)
    return final


def verbal(model, tok, q, greedy_final):
    msgs = [{"role": "user", "content": PROMPT.format(q=q)},
            {"role": "assistant", "content": greedy_final},
            {"role": "user", "content": CONF_Q}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                     enable_thinking=False)
    out = generate(model, tok, prompt=prompt, max_tokens=24, verbose=False)
    m = CONF_RE.search(out)
    return (min(100, max(0, int(m.group(1)))) / 100 if m else None), out


def declared(final, gold):
    cat, val = tolerant(final, gold)
    return cat, val


def main():
    rows_ds = [json.loads(l) for l in Path(DATA).read_text().splitlines()
               if l.strip()][:N_ITEMS]
    print("A carregar base ...")
    model, tok = load(DEFAULT_MODEL)
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, r in enumerate(rows_ds):
        gold = gold_answer(r["answer"])
        gfinal = gen(model, tok, r["question"], temp=0)
        gcat, gval = declared(gfinal, gold)
        correct = gcat == "correto"
        samples, s_vals, s_fails, coinc = [], [], 0, 0
        for s in SEEDS:
            mx.random.seed(s)
            sf = gen(model, tok, r["question"], temp=0.7)
            scat, sval = declared(sf, gold)
            ok_val = sval is not None and gval is not None and \
                norm_num(str(sval)) == norm_num(str(gval))
            coinc += int(ok_val)
            s_fails += int(sval is None)
            samples.append(sf)
            s_vals.append(sval)
        v, vraw = verbal(model, tok, r["question"], gfinal)
        rows.append({"i": i, "gold": gold, "greedy_final": gfinal,
                     "greedy_cat": gcat, "greedy_val": gval, "correct": correct,
                     "S4": coinc / M, "sample_vals": s_vals,
                     "sample_parse_fails": s_fails,
                     "samples_identical": len(set(samples)) == 1,
                     "n_distinct_vals": len({norm_num(str(x)) for x in s_vals
                                             if x is not None}),
                     "samples": samples, "S6": v, "S6_raw": vraw})
        print(f"[{i+1}/{N_ITEMS}] {'OK' if correct else 'X '} S4={coinc/M:.2f} "
              f"S6={v} dist={rows[-1]['n_distinct_vals']} "
              f"ident={rows[-1]['samples_identical']}", flush=True)

    (OUT / "r2c_gsm8k.json").write_text(json.dumps(
        {"n": len(rows), "M": M, "seeds": SEEDS, "rows": rows}, ensure_ascii=False))

    y = [int(r["correct"]) for r in rows]
    n, errs = len(y), len(y) - sum(y)
    ident = sum(r["samples_identical"] for r in rows)
    sfail = sum(r["sample_parse_fails"] for r in rows)
    s6f = sum(1 for r in rows if r["S6"] is None)
    gnone = sum(1 for r in rows if r["greedy_val"] is None)
    print(f"\n== R2-C smoke técnico (n={n}) ==")
    print(f"erros greedy: {errs} | greedy sem valor declarado: {gnone}")
    print(f"DIVERSIDADE: itens com 6 amostras idênticas: {ident}/{n} | "
          f"parse-fails de amostras: {sfail}/{n*M} | S6-falhas: {s6f}")
    sig = {"S4": [r["S4"] for r in rows],
           "S6": [r["S6"] if r["S6"] is not None else 0.5 for r in rows]}
    pos = [i for i in range(n) if y[i]]
    neg = [i for i in range(n) if not y[i]]
    rng = random.Random(0)
    if pos and neg:
        boots = {s: [] for s in sig}
        for _ in range(10000):
            idx = [pos[rng.randrange(len(pos))] for _ in range(len(pos))] + \
                  [neg[rng.randrange(len(neg))] for _ in range(len(neg))]
            yy = [y[i] for i in idx]
            for s in sig:
                boots[s].append(auroc([sig[s][i] for i in idx], yy))
        for s in sig:
            bs = sorted(boots[s])
            print(f"{s}: AUROC={auroc(sig[s], y):.3f} "
                  f"CI[{bs[int(.025*len(bs))]:.3f},{bs[int(.975*len(bs))]:.3f}] (SEM gate)")
    else:
        print("AUROC indefinido (uma só classe).")
    print(f"-> {OUT/'r2c_gsm8k.json'}")


if __name__ == "__main__":
    main()
