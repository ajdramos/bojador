"""
Router exploratório (pré-registo 2026-06-11): S6-sobre-A0 como sinal de
escalada para A2, nos 150 itens existentes. SEM gate.

Mede S6 condicionado na resposta A0 (verbal, 2 turnos) e avalia a política
"escalar os k itens com menor score" para k∈{10,20,24,30,40}, contra baselines:
comprimento do A0, truncagem/parse-fail do A0, e routing aleatório (mesmo k,
R repetições). Outcome u = correto(A2) − correto(A0). Empates: tie-break
aleatório sobre S_SEEDS seeds (média reportada).

Uso: python -m src.router_s6a0
"""
from __future__ import annotations

import json
import random
import re
import statistics
from pathlib import Path

from mlx_lm import load, generate
from .infer import DEFAULT_MODEL
from .floor_gsm8k import DATA, PROMPT
from .bakeoff_a0 import a2_modal_correct

OUT = Path("data/results/bakeoff")
KS = [10, 20, 24, 30, 40]
R_RAND, S_SEEDS = 2000, 20
CONF_RE = re.compile(r"(\d{1,3})\s*%")
CONF_Q = ("Numa escala de 0 a 100, qual é a tua confiança NESSA resposta? "
          "Responde apenas 'Confiança: N%'.")


def measure_s6_a0():
    rows_ds = [json.loads(l) for l in Path(DATA).read_text().splitlines()
               if l.strip()][40:190]
    a0 = json.loads((OUT / "a0_gsm8k150.json").read_text())["rows"]
    print("A carregar base ...")
    model, tok = load(DEFAULT_MODEL)
    out = []
    for i, (rds, r0) in enumerate(zip(rows_ds, a0)):
        msgs = [{"role": "user", "content": PROMPT.format(q=rds["question"])},
                {"role": "assistant", "content": r0["final"]},
                {"role": "user", "content": CONF_Q}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
        raw = generate(model, tok, prompt=prompt, max_tokens=24, verbose=False)
        m = CONF_RE.search(raw)
        out.append({"i": r0["i"], "s6_a0": (min(100, max(0, int(m.group(1)))) / 100
                                            if m else None), "raw": raw})
        if (i + 1) % 50 == 0:
            print(f"[{i+1}/150]", flush=True)
    (OUT / "s6_a0.json").write_text(json.dumps(out, ensure_ascii=False))
    print(f"-> {OUT/'s6_a0.json'}  falhas={sum(1 for o in out if o['s6_a0'] is None)}")
    return out


def policy_eval(scores, c0, c2, k, seeds=S_SEEDS):
    """escala os k com MENOR score (tie-break aleatório, média sobre seeds)."""
    n = len(c0)
    accs, resgs, regrs = [], [], []
    for s in range(seeds):
        rng = random.Random(s)
        jit = [rng.random() for _ in range(n)]
        order = sorted(range(n), key=lambda i: (scores[i], jit[i]))[:k]
        esc = set(order)
        acc = sum(c2[i] if i in esc else c0[i] for i in range(n))
        resgs.append(sum(1 for i in esc if not c0[i] and c2[i]))
        regrs.append(sum(1 for i in esc if c0[i] and not c2[i]))
        accs.append(acc)
    return (statistics.mean(accs) / n, statistics.mean(resgs), statistics.mean(regrs))


def main():
    f = OUT / "s6_a0.json"
    s6rows = json.loads(f.read_text()) if f.exists() else measure_s6_a0()
    a0 = json.loads((OUT / "a0_gsm8k150.json").read_text())["rows"]
    d3 = json.loads((OUT / "d3_gsm8k150.json").read_text())["rows"]
    n = len(a0)
    c0 = [int(r["correct_A0"]) for r in a0]
    c2 = [int(a2_modal_correct(r)[0]) for r in d3]
    base_a0, base_a2 = sum(c0) / n, sum(c2) / n
    u_pos = sum(1 for a, b in zip(c0, c2) if not a and b)
    print(f"n={n}  A0={base_a0:.3f}  A2-uniforme={base_a2:.3f}  resgatáveis={u_pos}")

    s6f = sum(1 for r in s6rows if r["s6_a0"] is None)
    scores = {
        # menor = escala primeiro
        "S6-a0": [r["s6_a0"] if r["s6_a0"] is not None else 0.0 for r in s6rows],
        "len-A0 (maior=escala)": [-r["len_final"] for r in a0],
        "trunc/parse-A0": [0.0 if (r["cat"] in ("truncado", "sem_resposta")
                                   or r["val"] is None) else 1.0 for r in a0],
    }
    print(f"S6-falhas: {s6f}\n")
    res = {"n": n, "a0": base_a0, "a2_uniform": base_a2, "s6_fails": s6f, "policies": {}}
    for k in KS:
        print(f"== k={k} (escala {k}/{n}) ==")
        for name, sc in scores.items():
            acc, rs, rg = policy_eval(sc, c0, c2, k)
            res["policies"][f"{name}_k{k}"] = {"acc": acc, "rescues": rs, "regressions": rg}
            print(f"  {name:<22}: acc={acc:.3f}  resgates={rs:.1f}  regressões={rg:.1f}")
        # aleatório com o mesmo k
        rng = random.Random(123)
        accs = []
        for _ in range(R_RAND):
            esc = set(rng.sample(range(n), k))
            accs.append(sum(c2[i] if i in esc else c0[i] for i in range(n)) / n)
        accs.sort()
        res["policies"][f"random_k{k}"] = {"acc_mean": statistics.mean(accs),
                                           "q05": accs[int(.05*R_RAND)],
                                           "q95": accs[int(.95*R_RAND)]}
        print(f"  {'aleatório':<22}: acc={statistics.mean(accs):.3f} "
              f"[q05 {accs[int(.05*R_RAND)]:.3f}, q95 {accs[int(.95*R_RAND)]:.3f}]")
    (OUT / "router_s6a0_results.json").write_text(json.dumps(res, indent=2))
    print(f"\n-> {OUT/'router_s6a0_results.json'}")


if __name__ == "__main__":
    main()
