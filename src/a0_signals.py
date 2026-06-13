"""
Sinais GRÁTIS do A0 (pré-registo 2026-06-11): teacher-forcing sobre os outputs
A0 guardados — sem gerações novas. Por item:
  mean_lp   = média do logprob dos tokens gerados
  min_lp    = mínimo do logprob token-a-token
  mean_H    = entropia média das distribuições next-token
  lp_last20 = média do logprob dos últimos 20 tokens (proxy da conclusão)
Depois: router linear externo (features congeladas) com targets "A0 errado" e
"u=+1 (A2 resgata A0)" — treino no bloco atual; in-sample/OOF-5fold são
DESCRITIVOS (avaliação real só no bloco novo).

Uso: python -m src.a0_signals
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from .infer import DEFAULT_MODEL
from .floor_gsm8k import DATA, PROMPT
from .bakeoff_a0 import a2_modal_correct
from .bakeoff_stats import auroc
from .bakeoff_r3_cheap import logreg, apply_lr, znorm_fit, znorm_apply

OUT = Path("data/results/bakeoff")


CHUNK = 128  # posições por chunk — nunca materializar [T, V] inteiro


def token_stats(model, tok, prompt: str, completion: str) -> dict:
    """Score incremental com KV cache; nunca cria logits ``[T, V]`` completos."""
    ids_p = tok.encode(prompt)
    ids_full = tok.encode(prompt + completion)
    n_c = len(ids_full) - len(ids_p)
    if n_c <= 0:
        return {"mean_lp": 0.0, "min_lp": 0.0, "mean_H": 0.0, "lp_last20": 0.0}
    # A posição p dos logits prevê o token p+1. A primeira posição que prevê
    # um token da completion é, portanto, len(ids_p)-1.
    start = len(ids_full) - 1 - n_c
    cache = make_prompt_cache(model)
    lps, hs = [], []
    try:
        # Processa também o prompt por chunks para construir o KV cache. Só
        # retém estatísticas das posições que predizem tokens da completion.
        for c0 in range(0, len(ids_full) - 1, CHUNK):
            c1 = min(c0 + CHUNK, len(ids_full) - 1)
            logits = model(mx.array(ids_full[c0:c1])[None], cache=cache)[0]
            keep0 = max(start, c0)
            if keep0 < c1:
                lg = logits[keep0 - c0:c1]
                logp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                tgt = mx.array(ids_full[keep0 + 1:c1 + 1])[:, None]
                lp_chunk = mx.take_along_axis(logp, tgt, axis=-1)[:, 0]
                h_chunk = -mx.sum(mx.exp(logp) * logp, axis=-1)
                mx.eval(lp_chunk, h_chunk)
                lps.extend(float(v) for v in lp_chunk)
                hs.extend(float(v) for v in h_chunk)
            # O próximo chunk depende do estado materializado do cache.
            mx.eval([c.state for c in cache])
            mx.clear_cache()
    finally:
        del cache
        mx.clear_cache()
    last = lps[-20:] if n_c >= 20 else lps
    return {"mean_lp": sum(lps) / len(lps), "min_lp": min(lps),
            "mean_H": sum(hs) / len(hs), "lp_last20": sum(last) / len(last)}


def main():
    from .infer import cap_memory
    cap_memory()  # guardrail pós-incidente: erro explícito em vez de congelar o Mac
    rows_ds = [json.loads(l) for l in Path(DATA).read_text().splitlines()
               if l.strip()][40:190]
    a0 = json.loads((OUT / "a0_gsm8k150.json").read_text())["rows"]
    d3 = json.loads((OUT / "d3_gsm8k150.json").read_text())["rows"]
    s6 = json.loads((OUT / "s6_a0.json").read_text())
    print("A carregar base ...")
    model, tok = load(DEFAULT_MODEL)

    feats = []
    for i, (rds, r0) in enumerate(zip(rows_ds, a0)):
        msgs = [{"role": "user", "content": PROMPT.format(q=rds["question"])}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
        st = token_stats(model, tok, prompt, r0["final"])
        feats.append(st)
        if (i + 1) % 25 == 0:
            print(f"[{i+1}/150] pico_mem={mx.get_peak_memory()/1e9:.2f}GB "
                  f"ativa={mx.get_active_memory()/1e9:.2f}GB", flush=True)
    (OUT / "a0_signals.json").write_text(json.dumps(feats))

    c0 = [int(r["correct_A0"]) for r in a0]
    c2 = [int(a2_modal_correct(r)[0]) for r in d3]
    u_pos = [int((not a) and b) for a, b in zip(c0, c2)]   # resgatável
    names = ["mean_lp", "min_lp", "mean_H", "lp_last20", "len", "s6a0"]
    X = [[f["mean_lp"], f["min_lp"], -f["mean_H"], f["lp_last20"],
          -r0["len_final"], (s["s6_a0"] if s["s6_a0"] is not None else 0.0)]
         for f, r0, s in zip(feats, a0, s6)]

    print("\n== AUROCs individuais (DESCRITIVO, bloco atual) ==")
    for j, nm in enumerate(names):
        xs = [x[j] for x in X]
        print(f"  {nm:<10}: A0-errado={1-auroc(xs, c0):.3f}  resgatável={auroc(xs, u_pos):.3f}")

    print("\n== Router linear (treino=bloco atual; OOF 5-fold DESCRITIVO) ==")
    for tname, y in (("A0-errado", [1 - c for c in c0]), ("resgatável", u_pos)):
        rng = random.Random(0)
        idx = list(range(150))
        rng.shuffle(idx)
        folds = [idx[k::5] for k in range(5)]
        oof = [0.0] * 150
        for f_ in folds:
            tr = [i for i in idx if i not in set(f_)]
            mus, sds = znorm_fit([X[i] for i in tr])
            w = logreg(znorm_apply([X[i] for i in tr], mus, sds), [y[i] for i in tr])
            for i in f_:
                oof[i] = apply_lr(w, znorm_apply([X[i]], mus, sds))[0]
        print(f"  target={tname}: AUROC OOF = {auroc(oof, y):.3f}")
        # fit final (bloco completo) para CONGELAR e avaliar no bloco novo
        mus, sds = znorm_fit(X)
        w = logreg(znorm_apply(X, mus, sds), y)
        (OUT / f"router_frozen_{tname.replace('-','_')}.json").write_text(
            json.dumps({"features": names, "mus": mus, "sds": sds, "w": w}))
    print(f"\n-> a0_signals.json + routers congelados em {OUT}/")


if __name__ == "__main__":
    main()
