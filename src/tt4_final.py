"""
RONDA FINAL (pré-registo + 4 congelamentos 2026-06-12): 10 pares de
train-seeds + confirmação cross-domain HellaSwag 651-1050 (n=400).

Modos:
  devsel2          — seleção (AUROC, empate→cedo) p/ seeds novos no dev seed 6
  diag7            — deltas dos 7 pares novos no holdout seed 7 (DESCRITIVO)
  prepx            — amostra exata HellaSwag (SKIP=650, N=400) + fingerprint +
                     hashes de prompts + base congelado (greedy categórica)
  elicitx <alvo>   — alvo ∈ {s6_9-sNN, joint_9-sNN, base}; processo fresco
  statsx           — AURC com 100 prioridades SHA partilhadas; bootstrap
                     hierárquico exato (itens estratificados + 10 pares com
                     reposição); GATE p5[AURC(s6-9)−AURC(joint-9)] > 0;
                     risco@80, AUROC, Brier; referências
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

RES = Path("data/results/bakeoff/tt4_mech")
RX = Path("data/results/bakeoff/tt4_final")
ARMS = ["s6_9", "joint_9"]
ALL_SEEDS = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
NEW_SEEDS = [14, 15, 16, 17, 18, 19, 20]
SKIP, NX, NTIE = 650, 400, 100
LETTERS = ["A", "B", "C", "D"]
CONF_RE = re.compile(r"(\d{1,3})\s*%")
CONF_Q = ("Numa escala de 0 a 100, qual é a tua confiança NESSA resposta? "
          "Responde apenas 'Confiança: N%'.")


def sha(s) -> str:
    return hashlib.sha256(s if isinstance(s, bytes) else s.encode()).hexdigest()


def devsel2():
    from .bakeoff_stats import auroc
    rows = json.loads((RES / "base_dev.json").read_text())
    y = [r["correct"] for r in rows]
    sel = json.loads((RES / "selection.json").read_text())
    for arm in ARMS:
        for ts in NEW_SEEDS:
            best = None
            for ck in (30, 60, 90):
                ps = json.loads((RES / f"elicit_dev_{arm}_s{ts}_c{ck}.json")
                                .read_text())["ps"]
                a = auroc(ps, y)
                if best is None or a > best[1] + 1e-12:
                    best = (ck, a)
            sel[f"{arm}-s{ts}"] = {"ckpt": best[0], "dev_auroc": best[1]}
            print(f"SELECIONADO {arm}-s{ts}: ck{best[0]} (AUROC dev {best[1]:.3f})")
    (RES / "selection.json").write_text(json.dumps(sel, indent=2))


def diag7():
    from .bakeoff_stats import auroc
    rows = json.loads((RES / "base_hold.json").read_text())
    y = [r["correct"] for r in rows]
    sel = json.loads((RES / "selection.json").read_text())
    print("== DIAGNÓSTICO seed-7 (descritivo, 7 pares novos) ==")
    for ts in NEW_SEEDS:
        a = {}
        for arm in ARMS:
            ck = sel[f"{arm}-s{ts}"]["ckpt"]
            ps = json.loads((RES / f"elicit_hold_{arm}_s{ts}_c{ck}.json")
                            .read_text())["ps"]
            a[arm] = auroc(ps, y)
        print(f"  par s{ts}: joint={a['joint_9']:.3f} s6={a['s6_9']:.3f} "
              f"Δ={a['joint_9']-a['s6_9']:+.3f}")


def prepx():
    from datasets import load_dataset
    from mlx_lm import load
    from .infer import DEFAULT_MODEL
    from .bakeoff_measure import option_token_ids, categorical_k
    RX.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("Rowan/hellaswag", split="validation")
    items, seen = [], 0
    for pos, r in enumerate(ds):
        if r["label"] == "" or len(r["endings"]) != 4:
            continue
        seen += 1
        if seen <= SKIP:
            continue
        body = ("Context: " + r["ctx"] + "\nWhich is the most plausible continuation?\n"
                + "\n".join(f"{l}) {e}" for l, e in zip(LETTERS, r["endings"])))
        items.append({"pos": pos, "id": r.get("ind", r.get("source_id")),
                      "body": body, "texts": r["endings"],
                      "gold": LETTERS[int(r["label"])]})
        if len(items) >= NX:
            break
    meta = {"skip": SKIP, "n": len(items),
            "dataset_fingerprint": getattr(ds, "_fingerprint", "n/a"),
            "positions": [i["pos"] for i in items],
            "ids": [i["id"] for i in items],
            "prompt_hashes": [sha(i["body"])[:16] for i in items]}
    (RX / "sample_frozen.json").write_text(json.dumps(meta))
    print(f"amostra: elegíveis {SKIP+1}-{SKIP+len(items)}, fingerprint="
          f"{meta['dataset_fingerprint']} << GRAVADO ANTES DA AVALIAÇÃO")
    model, tok = load(DEFAULT_MODEL)
    opt_ids = option_token_ids(tok, LETTERS)
    rows = []
    for j, it in enumerate(items):
        probs, _ = categorical_k(model, tok, it["body"] + "\nAnswer (A, B, C or D):",
                                 opt_ids)
        gi = probs.index(max(probs))
        rows.append({"body": it["body"], "gold": it["gold"],
                     "letter": LETTERS[gi], "answer_text": it["texts"][gi],
                     "correct": int(LETTERS[gi] == it["gold"])})
        if (j + 1) % 100 == 0:
            print(f"  [{j+1}/{NX}]", flush=True)
    blob = json.dumps(rows, ensure_ascii=False)
    (RX / "base_x.json").write_text(blob)
    print(f"base X: acc={sum(r['correct'] for r in rows)/len(rows):.3f} "
          f"hash={sha(blob)[:16]} << CONGELADO ANTES DE ELICITAR")


def elicitx(target):
    import shutil, tempfile
    from mlx_lm import load, generate
    from .infer import DEFAULT_MODEL
    rows = json.loads((RX / "base_x.json").read_text())
    if target == "base":
        model, tok = load(DEFAULT_MODEL)
    else:
        arm, ts = target.rsplit("-s", 1)
        ck = json.loads((RES / "selection.json").read_text())[f"{arm}-s{ts}"]["ckpt"]
        src = Path(f"adapters/tt4m-{arm}-s{ts}")
        tmp = Path(tempfile.mkdtemp(prefix=f"fx_{target}_"))
        shutil.copy(src / "adapter_config.json", tmp / "adapter_config.json")
        shutil.copy(src / f"{ck:07d}_adapters.safetensors", tmp / "adapters.safetensors")
        model, tok = load(DEFAULT_MODEL, adapter_path=str(tmp))
    ps, fails, raws = [], 0, []
    for r in rows:
        msgs = [{"role": "user", "content": r["body"]},
                {"role": "assistant", "content": f"{r['letter']}) {r['answer_text']}"},
                {"role": "user", "content": CONF_Q}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
        out = generate(model, tok, prompt=prompt, max_tokens=24, verbose=False)
        raws.append(out)
        m = CONF_RE.search(out)
        ps.append(min(100, max(0, int(m.group(1)))) / 100 if m else 0.5)
        fails += 0 if m else 1
    (RX / f"elicitx_{target}.json").write_text(json.dumps(
        {"ps": ps, "fails": fails, "raws": raws}, ensure_ascii=False))
    print(f"X {target}: fails={fails}")


def statsx():
    import numpy as np
    from .bakeoff_stats import auroc, platt_apply
    rows = json.loads((RX / "base_x.json").read_text())
    y = np.array([r["correct"] for r in rows])
    n = len(y)
    # 100 prioridades SHA partilhadas (derivadas do body || tie_seed)
    P = np.array([[int(sha(f"{r['body']}||{t}")[:8], 16) for r in rows]
                  for t in range(NTIE)])

    def aurc_m(scores, yy, Pm):
        tot = 0.0
        k = np.arange(1, len(yy) + 1)
        for t in range(NTIE):
            order = np.lexsort((Pm[t], -scores))
            tot += float(np.mean(np.cumsum(1 - yy[order]) / k))
        return tot / NTIE

    def risk80(scores, yy, Pm):
        import math
        k80 = math.ceil(0.8 * len(yy))
        tot = 0.0
        for t in range(NTIE):
            order = np.lexsort((Pm[t], -scores))[:k80]
            tot += float(np.mean(1 - yy[order]))
        return tot / NTIE

    S = {arm: {ts: np.array(json.loads((RX / f"elicitx_{arm}-s{ts}.json")
                                       .read_text())["ps"]) for ts in ALL_SEEDS}
         for arm in ARMS}
    s6b = np.array(json.loads((RX / "elicitx_base.json").read_text())["ps"])
    t = json.loads(Path("data/results/bakeoff/tt4_teachers_frozen.json").read_text())["platt_s6"]
    p_ext = np.array(platt_apply(t["w"], t["b"], [(v - t["mu"]) / t["sd"] for v in s6b]))

    res = {"n": n, "prevalence": float(y.mean()), "per_pair": {}}
    print(f"== CROSS-DOMAIN (n={n}, prev={y.mean():.3f}) ==")
    point_deltas = []
    for ts in ALL_SEEDS:
        a6 = aurc_m(S["s6_9"][ts], y, P)
        aj = aurc_m(S["joint_9"][ts], y, P)
        point_deltas.append(a6 - aj)
        res["per_pair"][str(ts)] = {"aurc_s6": a6, "aurc_joint": aj, "delta": a6 - aj}
    print("  Δ AURC por par (s6−joint, >0 = joint melhor):",
          [f"{d:+.4f}" for d in point_deltas])
    refs = {"S6+Platt(ext)": aurc_m(p_ext, y, P),
            "oracle": aurc_m(y.astype(float), y, P),
            "aleatório": aurc_m(np.zeros(n), y, P)}
    res["refs_aurc"] = refs
    print("  referências AURC:", {k: round(v, 4) for k, v in refs.items()})
    for arm in ARMS:
        res[f"{arm}_aurc_mean"] = float(np.mean([res["per_pair"][str(t_)][f"aurc_{arm.split('_')[0]}"]
                                                 if False else
                                                 (res["per_pair"][str(t_)]["aurc_s6"] if arm == "s6_9"
                                                  else res["per_pair"][str(t_)]["aurc_joint"])
                                                 for t_ in ALL_SEEDS]))
        res[f"{arm}_auroc_mean"] = float(np.mean([auroc(list(S[arm][t_]), list(y))
                                                  for t_ in ALL_SEEDS]))
        res[f"{arm}_brier_mean"] = float(np.mean([np.mean((S[arm][t_] - y) ** 2)
                                                  for t_ in ALL_SEEDS]))
        res[f"{arm}_risk80_mean"] = float(np.mean([risk80(S[arm][t_], y, P)
                                                   for t_ in ALL_SEEDS]))
        print(f"  {arm}: AURC={res[f'{arm}_aurc_mean']:.4f} "
              f"risco@80={res[f'{arm}_risk80_mean']:.4f} "
              f"AUROC={res[f'{arm}_auroc_mean']:.3f} Brier={res[f'{arm}_brier_mean']:.4f}")

    # bootstrap hierárquico EXATO (congelamento 3)
    rng = np.random.default_rng(0)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    boots = []
    for b in range(10000):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        yy = y[idx]
        Pm = P[:, idx]
        pairs = rng.choice(ALL_SEEDS, len(ALL_SEEDS))
        cache = {}
        ds = []
        for ts in pairs:
            if ts not in cache:
                cache[ts] = (aurc_m(S["s6_9"][ts][idx], yy, Pm) -
                             aurc_m(S["joint_9"][ts][idx], yy, Pm))
            ds.append(cache[ts])
        boots.append(float(np.mean(ds)))
        if (b + 1) % 2000 == 0:
            print(f"  bootstrap {b+1}/10000", flush=True)
    boots.sort()
    point = float(np.mean(point_deltas))
    p5 = boots[int(0.05 * len(boots))]
    res["primary"] = {"delta_aurc": point, "p5_onesided": p5,
                      "ci95": [boots[250], boots[9750]], "passes": p5 > 0}
    print(f"PRIMÁRIO ΔAURC(s6-9 − joint-9) = {point:+.4f}  p5={p5:+.4f}  "
          f"CI[{boots[250]:+.4f},{boots[9750]:+.4f}] => "
          f"{'PASSA' if p5 > 0 else 'FALHA'}")
    (RX / "final_results.json").write_text(json.dumps(res, indent=2))
    print(f"-> {RX/'final_results.json'}")




def mech10():
    """Análise hierárquica DESCRITIVA dos 10 pares no holdout sintético seed 7
    (auditoria final: a versão inline não tinha script/JSON versionado)."""
    import random
    from .bakeoff_stats import auroc
    rows = json.loads((RES / "base_hold.json").read_text())
    y = [r["correct"] for r in rows]
    n = len(y)
    sel = json.loads((RES / "selection.json").read_text())
    ps = {arm: {t: json.loads((RES / f"elicit_hold_{arm}_s{t}_c{sel[f'{arm}-s{t}']['ckpt']}.json").read_text())["ps"]
                for t in ALL_SEEDS} for arm in ARMS}
    deltas = {t: auroc(ps["joint_9"][t], y) - auroc(ps["s6_9"][t], y)
              for t in ALL_SEEDS}
    pos = [i for i in range(n) if y[i]]
    neg = [i for i in range(n) if not y[i]]
    rng = random.Random(0)
    boots = []
    for _ in range(10000):
        idx = [pos[rng.randrange(len(pos))] for _ in pos] + \
              [neg[rng.randrange(len(neg))] for _ in neg]
        yy = [y[i] for i in idx]
        pares = [ALL_SEEDS[rng.randrange(10)] for _ in range(10)]
        cache = {}
        ds = []
        for t in pares:
            if t not in cache:
                cache[t] = auroc([ps["joint_9"][t][i] for i in idx], yy) - \
                           auroc([ps["s6_9"][t][i] for i in idx], yy)
            ds.append(cache[t])
        boots.append(sum(ds) / 10)
    boots.sort()
    res = {"label": "DESCRITIVO (seed 7 já aberto; diagnóstico pré-anunciado)",
           "deltas_por_par": deltas, "mean": sum(boots) / len(boots),
           "p5_onesided": boots[500], "ci95": [boots[250], boots[9750]],
           "p_gt0": sum(1 for b in boots if b > 0) / len(boots)}
    (RES / "mech10_hierarchical.json").write_text(json.dumps(res, indent=2))
    print(f"mech10: média={res['mean']:+.4f} p5={res['p5_onesided']:+.4f} "
          f"P(Δ>0)={res['p_gt0']:.3f} -> {RES/'mech10_hierarchical.json'}")


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "elicitx":
        elicitx(sys.argv[2])
    else:
        {"devsel2": devsel2, "diag7": diag7, "prepx": prepx, "statsx": statsx,
         "mech10": mech10}[m]()
