"""
Bloco de confirmação da cascata (pré-registo 2026-06-11, JOURNAL).

GSM8K test 190-339 (n=150). Em CADA item: A0 (sem thinking), A1 (thinking) e
6 amostras (thinking, temp 0.7, seeds 0-5) — contrafactual completo. Por
geração: output completo, tokens e tempo de parede. JSONL incremental
(retomável). Estatística: política congelada A0→A1→voto sequencial;
não-inferioridade vs A2 uniforme (margem −0.02, bootstrap emparelhado);
compute em tokens e tempo totais; resgates/regressões/parse-failures/matriz.

Uso: python -m src.cascade_block            # mede (retomável) e calcula
"""
from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from .infer import DEFAULT_MODEL, split_thinking
from .floor_gsm8k import DATA, PROMPT, gold_answer
from .score_gsm8k import tolerant, norm_num

OUT = Path("data/results/bakeoff")
START, N_ITEMS, M = 190, 150, 6
MARGIN, R_BOOT = -0.02, 10000


def gen_one(model, tok, q: str, think: bool, temp: float, seed: int | None) -> dict:
    msgs = [{"role": "user", "content": PROMPT.format(q=q)}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                     tokenize=False, enable_thinking=think)
    if seed is not None:
        mx.random.seed(seed)
    sampler = make_sampler(temp=temp) if temp > 0 else None
    t0 = time.time()
    raw = generate(model, tok, prompt=prompt, max_tokens=2048,
                   sampler=sampler, verbose=False)
    dt = time.time() - t0
    thinking, final = split_thinking(raw)
    return {"final": final, "len_think": len(thinking or ""),
            "tokens": len(tok.encode(raw)), "time_s": round(dt, 1)}


def measure():
    rows_ds = [json.loads(l) for l in Path(DATA).read_text().splitlines()
               if l.strip()][START:START + N_ITEMS]
    print(f"A carregar base ... (itens {START}-{START+N_ITEMS-1})")
    model, tok = load(DEFAULT_MODEL)
    out = OUT / "cascade_block.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            if l.strip():
                done.add(json.loads(l)["i"])
        print(f"retomar: {len(done)} itens feitos")
    with out.open("a") as f:
        for i, r in enumerate(rows_ds):
            idx = START + i
            if idx in done:
                continue
            gold = gold_answer(r["answer"])
            rec = {"i": idx, "gold": gold}
            rec["A0"] = gen_one(model, tok, r["question"], think=False, temp=0, seed=None)
            rec["A1"] = gen_one(model, tok, r["question"], think=True, temp=0, seed=None)
            rec["samples"] = [gen_one(model, tok, r["question"], think=True,
                                      temp=0.7, seed=s) for s in range(M)]
            for k in ("A0", "A1"):
                cat, val = tolerant(rec[k]["final"], gold)
                rec[k]["cat"], rec[k]["val"] = cat, val
            for s in rec["samples"]:
                cat, val = tolerant(s["final"], gold)
                s["cat"], s["val"] = cat, val
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            mx.clear_cache()
            if (i + 1) % 10 == 0:
                print(f"[{idx+1-START}/{N_ITEMS}] pico_mem={mx.get_peak_memory()/1e9:.2f}GB",
                      flush=True)
    print(f"-> {out}")


def nv(val, gold=None):
    return norm_num(str(val)) if val is not None else None


def cascade_item(rec):
    """política congelada: A0→A1→(discordância)→voto sequencial. Devolve
    (correto, tokens_usados, tempo_usado, escalou, n_amostras_usadas)."""
    gold = nv(rec["gold"])
    v0, v1 = nv(rec["A0"]["val"]), nv(rec["A1"]["val"])
    toks = rec["A0"]["tokens"] + rec["A1"]["tokens"]
    t = rec["A0"]["time_s"] + rec["A1"]["time_s"]
    disagree = (v0 is None) or (v1 is None) or (v0 != v1)
    if not disagree:
        return (v0 == gold), toks, t, False, 0
    cnt: dict = {}
    used = 0
    for s in rec["samples"]:
        used += 1
        toks += s["tokens"]
        t += s["time_s"]
        v = nv(s["val"])
        if v is not None:
            cnt[v] = cnt.get(v, 0) + 1
        rem = M - used
        if cnt:
            vals = sorted(cnt.values(), reverse=True)
            if vals[0] - (vals[1] if len(vals) > 1 else 0) > rem:
                break
    if not cnt:
        return False, toks, t, True, used
    top = max(cnt.values())
    modes = [v for v, c in cnt.items() if c == top]
    if len(modes) > 1:
        return False, toks, t, True, used     # empate = erro
    return modes[0] == gold, toks, t, True, used


def a2_uniform_item(rec):
    gold = nv(rec["gold"])
    vals = [nv(s["val"]) for s in rec["samples"] if s["val"] is not None]
    toks = sum(s["tokens"] for s in rec["samples"])
    t = sum(s["time_s"] for s in rec["samples"])
    if not vals:
        return False, toks, t
    cnt = Counter(vals).most_common()
    modes = [v for v, c in cnt if c == cnt[0][1]]
    return (len(modes) == 1 and modes[0] == gold), toks, t


def stats():
    recs = [json.loads(l) for l in (OUT / "cascade_block.jsonl").read_text().splitlines()
            if l.strip()]
    n = len(recs)
    casc = [cascade_item(r) for r in recs]
    unif = [a2_uniform_item(r) for r in recs]
    c_acc = [int(c[0]) for c in casc]
    u_acc = [int(u[0]) for u in unif]
    a0c = [int(nv(r["A0"]["val"]) == nv(r["gold"]) and r["A0"]["val"] is not None)
           for r in recs]
    a1c = [int(nv(r["A1"]["val"]) == nv(r["gold"]) and r["A1"]["val"] is not None)
           for r in recs]
    diffs = [c - u for c, u in zip(c_acc, u_acc)]
    rng = random.Random(0)
    boots = []
    for _ in range(R_BOOT):
        s = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(s) / n)
    boots.sort()
    lb, ub = boots[int(.025 * R_BOOT)], boots[int(.975 * R_BOOT)]
    delta = sum(diffs) / n
    esc = sum(1 for c in casc if c[3])
    print(f"\n== BLOCO {START}-{START+n-1} (n={n}) ==")
    print(f"A0={sum(a0c)/n:.3f}  A1={sum(a1c)/n:.3f}  "
          f"A2-uniforme={sum(u_acc)/n:.3f}  CASCATA={sum(c_acc)/n:.3f}")
    print(f"PRIMÁRIO Δ(cascata−uniforme)={delta:+.4f}  IC95[{lb:+.4f},{ub:+.4f}]  "
          f"margem {MARGIN} => "
          f"{'NÃO-INFERIOR' if lb > MARGIN else ('INCONCLUSIVO' if ub > MARGIN else 'INFERIOR')}")
    ct = sum(c[1] for c in casc); ut = sum(u[1] for u in unif)
    cs = sum(c[2] for c in casc); us = sum(u[2] for u in unif)
    print(f"COMPUTE cascata: {ct} tokens, {cs/60:.0f} min ({esc} escalados, "
          f"média {sum(c[4] for c in casc)/max(1,esc):.1f} amostras/escalado)")
    print(f"COMPUTE uniforme: {ut} tokens, {us/60:.0f} min | "
          f"rácio tokens={ct/ut:.2f} tempo={cs/us:.2f}")
    resg = sum(1 for a, c in zip(a0c, c_acc) if not a and c)
    regr = sum(1 for a, c in zip(a0c, c_acc) if a and not c)
    pf = sum(1 for r in recs for s in r["samples"] if s["val"] is None)
    print(f"resgates(A0→casc) {resg} | regressões {regr} | parse-fails amostras {pf}/{n*M}")
    res = {"n": n, "a0": sum(a0c)/n, "a1": sum(a1c)/n, "a2_uniform": sum(u_acc)/n,
           "cascade": sum(c_acc)/n, "delta": delta, "ci95": [lb, ub],
           "margin": MARGIN, "noninferior": lb > MARGIN,
           "tokens": {"cascade": ct, "uniform": ut},
           "time_s": {"cascade": cs, "uniform": us},
           "escalated": esc, "rescues": resg, "regressions": regr, "parse_fails": pf}
    (OUT / "cascade_block_results.json").write_text(json.dumps(res, indent=2))
    print(f"-> {OUT/'cascade_block_results.json'}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "cascade_block.jsonl"
    if not f.exists() or len(f.read_text().splitlines()) < N_ITEMS:
        measure()
    stats()


if __name__ == "__main__":
    main()
