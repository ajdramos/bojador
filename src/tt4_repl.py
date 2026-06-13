"""
tt4 — REPLICAÇÃO independente do primário (pré-registo 2026-06-12).

Modos (cada elicitação corre num PROCESSO independente — exigência R=3):
  prep              — itens seed 5 n=400 (disjunção vs 2/3/4), base congelado
                      (greedy categórica + S1 + prompts), hash ANTES de elicitar
  elicit <alvo> <r> — alvo ∈ {s6-s11..joint-s13, base}; r ∈ {0,1,2}
  stats             — primário (perda média 3 seeds × 3 runs vs S6+Platt
                      congelado com loss média dos 3 runs do S6-base),
                      bootstrap só sobre itens, índices partilhados;
                      ensemble = secundário; ambiente registado

Uso (orquestração): ver bloco no fim do ficheiro / comando de lançamento.
"""
from __future__ import annotations

import hashlib
import json
import platform
import random
import re
import subprocess
import sys
from pathlib import Path

RES = Path("data/results/bakeoff/tt4_repl")
ARMS, TSEEDS, RUNS = ["s6", "joint"], [11, 12, 13], [0, 1, 2]
SEED_ITEMS, N = 5, 400
CONF_RE = re.compile(r"(\d{1,3})\s*%")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def prep():
    from mlx_lm import load
    from .infer import DEFAULT_MODEL
    from .eval_fidelity import held_out_items, categorical
    from .bakeoff_measure import signals
    RES.mkdir(parents=True, exist_ok=True)
    items = held_out_items(N, SEED_ITEMS)
    for s_old in (2, 3, 4):
        old = {i["body"] for i in held_out_items(200 if s_old == 2 else 150, s_old)}
        assert not old & {i["body"] for i in items}, f"colisão com seed {s_old}!"
    print(f"seed {SEED_ITEMS}: {N} itens, disjuntos de 2/3/4")
    model, tok = load(DEFAULT_MODEL)
    rows = []
    for j, it in enumerate(items):
        letter, _, probs = categorical(model, tok, it["body"])
        rows.append({"body": it["body"], "gold": it["gold"], "letter": letter,
                     "S1": signals(probs)["S1"],
                     "correct": int(letter == it["gold"])})
        if (j + 1) % 100 == 0:
            print(f"  [{j+1}/{N}]", flush=True)
    blob = json.dumps(rows, ensure_ascii=False)
    (RES / "base_frozen.json").write_text(blob)
    print(f"base congelado: acc={sum(r['correct'] for r in rows)/N:.3f} "
          f"hash={sha(blob.encode())}  << HASHEADO ANTES DAS ELICITAÇÕES")


def elicit(target: str, run_id: int):
    from mlx_lm import load, generate
    from .infer import DEFAULT_MODEL
    from .eval_fidelity import TEXT, CONF_Q
    import shutil, tempfile
    rows = json.loads((RES / "base_frozen.json").read_text())
    if target == "base":
        model, tok = load(DEFAULT_MODEL)
    else:
        arm, ts = target.split("-s")
        sel = json.loads(Path("data/results/bakeoff/tt4_dev_selection.json")
                         .read_text())["selection"][f"{arm}-s{ts}"]
        src = Path(f"adapters/tt4-{arm}-s{ts}")
        tmp = Path(tempfile.mkdtemp(prefix=f"repl_{target}_r{run_id}_"))
        shutil.copy(src / "adapter_config.json", tmp / "adapter_config.json")
        shutil.copy(src / f"{sel['ckpt']:07d}_adapters.safetensors",
                    tmp / "adapters.safetensors")
        model, tok = load(DEFAULT_MODEL, adapter_path=str(tmp))
    ps, fails, raws = [], 0, []
    for r in rows:
        msgs = [{"role": "user", "content": r["body"]},
                {"role": "assistant", "content": f"{r['letter']}) {TEXT[r['letter']]}"},
                {"role": "user", "content": CONF_Q}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
        out = generate(model, tok, prompt=prompt, max_tokens=24, verbose=False)
        raws.append(out)
        m = CONF_RE.search(out)
        if m:
            ps.append(min(100, max(0, int(m.group(1)))) / 100)
        else:
            fails += 1
            ps.append(0.5)
    (RES / f"elicit_{target}_r{run_id}.json").write_text(json.dumps(
        {"target": target, "run": run_id, "fails": fails, "ps": ps, "raws": raws},
        ensure_ascii=False))
    print(f"{target} r{run_id}: fails={fails} -> gravado")


def stats():
    from .bakeoff_stats import platt_apply, auroc
    rows = json.loads((RES / "base_frozen.json").read_text())
    y = [r["correct"] for r in rows]
    n = len(y)
    teachers = json.loads(Path("data/results/bakeoff/tt4_teachers_frozen.json").read_text())
    t = teachers["platt_s6"]

    def get(target, r):
        return json.loads((RES / f"elicit_{target}_r{r}.json").read_text())["ps"]

    # baseline: S6-base por run → Platt congelado → loss média dos 3 runs
    bl = [0.0] * n
    for r in RUNS:
        s6 = get("base", r)
        pp = platt_apply(t["w"], t["b"], [(v - t["mu"]) / t["sd"] for v in s6])
        for i in range(n):
            bl[i] += (pp[i] - y[i]) ** 2 / len(RUNS)
    # reporters: loss média sobre 3 seeds × 3 runs
    loss, all_ps = {}, {}
    for arm in ARMS:
        acc = [0.0] * n
        all_ps[arm] = []
        for ts in TSEEDS:
            for r in RUNS:
                ps = get(f"{arm}-s{ts}", r)
                all_ps[arm].append(ps)
                for i in range(n):
                    acc[i] += (ps[i] - y[i]) ** 2 / (len(TSEEDS) * len(RUNS))
        loss[arm] = acc

    rng = random.Random(0)
    idxs = [[rng.randrange(n) for _ in range(n)] for _ in range(10000)]

    def paired(d):
        bs = sorted(sum(d[i] for i in ix) / n for ix in idxs)
        return sum(d) / n, bs[int(.05 * len(bs))], [bs[250], bs[9750]]

    res = {"n": n, "prevalence": sum(y) / n,
           "env": {"python": sys.version.split()[0], "platform": platform.platform(),
                   "mlx_lm": __import__("mlx_lm").__version__,
                   "hw": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                        capture_output=True, text=True).stdout.strip()},
           "fails": {f"{t_}_r{r}": json.loads((RES / f"elicit_{t_}_r{r}.json")
                                              .read_text())["fails"]
                     for t_ in ["base"] + [f"{a}-s{s}" for a in ARMS for s in TSEEDS]
                     for r in RUNS}}
    print(f"== REPLICAÇÃO (n={n}, prev={res['prevalence']:.3f}) ==")
    print(f"Brier: S6+Platt(cong, média 3 runs)={sum(bl)/n:.4f} | "
          f"s6-reporter={sum(loss['s6'])/n:.4f} | joint-reporter={sum(loss['joint'])/n:.4f}")
    d_prim = [b - j for b, j in zip(bl, loss["joint"])]
    pt, lb, ci = paired(d_prim)
    res["primary"] = {"delta": pt, "lb95_onesided": lb, "ci95": ci, "passes": lb > 0}
    print(f"PRIMÁRIO joint vs S6+Platt: Δ={pt:+.4f} LB95={lb:+.4f} "
          f"CI{ci} => {'PASSA' if lb > 0 else 'FALHA'}")
    d_js = [s - j for s, j in zip(loss["s6"], loss["joint"])]
    pt2, lb2, ci2 = paired(d_js)
    res["joint_vs_s6"] = {"delta": pt2, "lb95_onesided": lb2, "ci95": ci2}
    print(f"joint vs s6-reporter: Δ={pt2:+.4f} LB95={lb2:+.4f} CI{ci2}")
    for arm in ARMS:
        aus = [auroc(ps, y) for ps in all_ps[arm]]
        res[f"{arm}_auroc_mean_per_run"] = sum(aus) / len(aus)
        ens = [sum(ps[i] for ps in all_ps[arm]) / len(all_ps[arm]) for i in range(n)]
        res[f"{arm}_ensemble"] = {"brier": sum((p - c) ** 2 for p, c in zip(ens, y)) / n,
                                  "auroc": auroc(ens, y)}
        print(f"{arm}: AUROC médio (9 vetores)={res[f'{arm}_auroc_mean_per_run']:.3f} | "
              f"ensemble[SECUNDÁRIO] Brier={res[f'{arm}_ensemble']['brier']:.4f} "
              f"AUROC={res[f'{arm}_ensemble']['auroc']:.3f}")
    (RES / "replication_results.json").write_text(json.dumps(res, indent=2))
    print(f"-> {RES/'replication_results.json'}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prep":
        prep()
    elif mode == "elicit":
        elicit(sys.argv[2], int(sys.argv[3]))
    elif mode == "stats":
        stats()
