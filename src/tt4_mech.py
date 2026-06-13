"""
Experimento de MECANISMO s6-9 vs joint-9 (pré-registo 2026-06-12, GO da 22ª msg).

Isola a INFORMAÇÃO POR-ITEM mantendo suporte/frequências/tokenização/batching/
orçamento iguais. Codebook (extraído do braço s6): {10:1, 15:17, 17:17, 19:22,
21:15, 71:31, 72:26, 73:46, 74:25}; desempate de rankings por SHA256(body).

Modos: data | prep <split> | elicit <arm> <ts> <split> | seldev | stats
(elicitações em processos frescos; holdout aberto 1×; bootstrap verbatim).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

RES = Path("data/results/bakeoff/tt4_mech")
ARMS, TSEEDS, CKPTS = ["s6_9", "joint_9"], [11, 12, 13], [30, 60, 90]
CODEBOOK = {10: 1, 15: 17, 17: 17, 19: 22, 21: 15, 71: 31, 72: 26, 73: 46, 74: 25}
SEED_DEV, SEED_HOLD = 6, 7
CONF_RE = re.compile(r"(\d{1,3})\s*%")


def sha(b) -> str:
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def crossfit_scores(rows):
    """idêntico ao tt4_data: 5 folds, seed 0 → scores cross-fitted por teacher."""
    from .bakeoff_stats import platt_fit, platt_apply
    from .bakeoff_r3_cheap import logreg, apply_lr, znorm_fit, znorm_apply
    n = len(rows)
    rng = random.Random(0)
    idx = list(range(n))
    rng.shuffle(idx)
    folds = [idx[k::5] for k in range(5)]
    y = [r["correct"] for r in rows]
    t_s6, t_joint = [0.0] * n, [0.0] * n
    for f in folds:
        tr = [i for i in idx if i not in set(f)]
        x6 = [rows[i]["S6"] for i in tr]
        mu = sum(x6) / len(x6)
        sd = ((sum((v - mu) ** 2 for v in x6) / len(x6)) ** 0.5) or 1.0
        w, b = platt_fit([(v - mu) / sd for v in x6], [y[i] for i in tr])
        Xj = [[rows[i]["S1"], rows[i]["S6"]] for i in tr]
        mus, sds = znorm_fit(Xj)
        wj = logreg(znorm_apply(Xj, mus, sds), [y[i] for i in tr])
        for i in f:
            t_s6[i] = platt_apply(w, b, [(rows[i]["S6"] - mu) / sd])[0]
            t_joint[i] = apply_lr(wj, znorm_apply([[rows[i]["S1"], rows[i]["S6"]]],
                                                  mus, sds))[0]
    return t_s6, t_joint


def data():
    from mlx_lm import load
    from .infer import DEFAULT_MODEL
    from .eval_fidelity import TEXT, CONF_Q
    RES.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path("data/results/bakeoff/tt4_train_rows.json").read_text())
    n = len(rows)
    t_s6, t_joint = crossfit_scores(rows)
    multiset = sorted(v for v, c in CODEBOOK.items() for _ in range(c))
    assert len(multiset) == n
    _, tok = load(DEFAULT_MODEL)
    for v in CODEBOOK:
        assert len(tok.encode(f"Confiança: {v}%")) == 7, f"{v}: ≠7 tokens"
    files, rendered = {}, {}
    for arm, scores in (("s6_9", t_s6), ("joint_9", t_joint)):
        order = sorted(range(n), key=lambda i: (scores[i], sha(rows[i]["body"])))
        tgt = [0] * n
        for rank, i in enumerate(order):
            tgt[i] = multiset[rank]
        recs = []
        for r, v in zip(rows, tgt):
            recs.append({"messages": [
                {"role": "user", "content": r["body"]},
                {"role": "assistant", "content": f"{r['letter']}) {TEXT[r['letter']]}"},
                {"role": "user", "content": CONF_Q},
                {"role": "assistant", "content": f"Confiança: {v}%"}]})
        blob = "\n".join(json.dumps(x, ensure_ascii=False) for x in recs)
        out = Path(f"data/train/tt4_{arm}.jsonl")
        out.write_text(blob, encoding="utf-8")
        files[arm] = sha(blob)
        rendered[arm] = [len(tok.apply_chat_template(x["messages"], return_dict=False))
                         for x in recs]
        cnt = {}
        for v in tgt:
            cnt[v] = cnt.get(v, 0) + 1
        assert cnt == CODEBOOK, f"{arm}: frequências ≠ codebook"
    # ASSERÇÕES PRÉ-TREINO (abortam)
    assert rendered["s6_9"] == rendered["joint_9"], "comprimentos renderizados ≠ item-a-item"
    # batching: split determinístico (seed 0) + ordenação por comprimento
    from .train_lora import split as split_fn
    for arm in ARMS:
        split_fn(f"data/train/tt4_{arm}.jsonl", f"data/train/mlx_tt4_{arm}")
    for part in ("train", "valid"):
        orders = []
        for arm in ARMS:
            rs = [json.loads(l) for l in
                  Path(f"data/train/mlx_tt4_{arm}/{part}.jsonl").read_text().splitlines()]
            lens = [len(tok.apply_chat_template(r["messages"], return_dict=False))
                    for r in rs]
            orders.append(sorted(range(len(lens)), key=lambda i: lens[i]))
        assert orders[0] == orders[1], f"ordem de batching ≠ em {part}"
    meta = {"codebook": CODEBOOK, "dataset_hashes": files,
            "codebook_hash": sha(json.dumps(CODEBOOK, sort_keys=True))}
    (RES / "mech_hashes.json").write_text(json.dumps(meta, indent=2))
    print(f"DATA OK + ASSERÇÕES OK. Hashes ANTES do treino: {json.dumps(meta['dataset_hashes'])}")


def prep(split):
    from mlx_lm import load
    from .infer import DEFAULT_MODEL
    from .eval_fidelity import held_out_items, categorical
    seed = SEED_DEV if split == "dev" else SEED_HOLD
    items = held_out_items(150, seed)
    for s_old, n_old in ((2, 200), (3, 150), (4, 150), (5, 400), (6, 150)):
        if s_old == seed:
            continue
        old = {i["body"] for i in held_out_items(n_old, s_old)}
        assert not old & {i["body"] for i in items}, f"colisão com seed {s_old}"
    model, tok = load(DEFAULT_MODEL)
    rows = []
    for it in items:
        letter, _, _ = categorical(model, tok, it["body"])
        rows.append({"body": it["body"], "gold": it["gold"], "letter": letter,
                     "correct": int(letter == it["gold"])})
    blob = json.dumps(rows, ensure_ascii=False)
    (RES / f"base_{split}.json").write_text(blob)
    print(f"{split} (seed {seed}): acc={sum(r['correct'] for r in rows)/len(rows):.3f} "
          f"hash={sha(blob)[:16]} << CONGELADO ANTES DE ELICITAR")


def elicit(arm, ts, split):
    import shutil, tempfile
    from mlx_lm import load, generate
    from .infer import DEFAULT_MODEL
    from .eval_fidelity import TEXT, CONF_Q
    rows = json.loads((RES / f"base_{split}.json").read_text())
    cks = CKPTS if split == "dev" else \
        [json.loads((RES / "selection.json").read_text())[f"{arm}-s{ts}"]["ckpt"]]
    for ck in cks:
        src = Path(f"adapters/tt4m-{arm}-s{ts}")
        tmp = Path(tempfile.mkdtemp(prefix=f"m{arm}{ts}c{ck}_"))
        shutil.copy(src / "adapter_config.json", tmp / "adapter_config.json")
        shutil.copy(src / f"{ck:07d}_adapters.safetensors", tmp / "adapters.safetensors")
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
            ps.append(min(100, max(0, int(m.group(1)))) / 100 if m else 0.5)
            fails += 0 if m else 1
        (RES / f"elicit_{split}_{arm}_s{ts}_c{ck}.json").write_text(json.dumps(
            {"ps": ps, "fails": fails, "raws": raws}, ensure_ascii=False))
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"{split} {arm}-s{ts} ck{ck}: fails={fails}")


def seldev():
    from .bakeoff_stats import auroc
    rows = json.loads((RES / "base_dev.json").read_text())
    y = [r["correct"] for r in rows]
    sel = {}
    for arm in ARMS:
        for ts in TSEEDS:
            best = None
            for ck in CKPTS:
                ps = json.loads((RES / f"elicit_dev_{arm}_s{ts}_c{ck}.json")
                                .read_text())["ps"]
                a = auroc(ps, y)
                print(f"dev {arm}-s{ts} ck{ck}: AUROC={a:.3f}")
                if best is None or a > best[1] + 1e-12:   # empate → mais cedo
                    best = (ck, a)
            sel[f"{arm}-s{ts}"] = {"ckpt": best[0], "dev_auroc": best[1]}
            print(f"SELECIONADO {arm}-s{ts}: ck{best[0]}")
    (RES / "selection.json").write_text(json.dumps(sel, indent=2))


def stats():
    from .bakeoff_stats import auroc
    rows = json.loads((RES / "base_hold.json").read_text())
    y = [r["correct"] for r in rows]
    n = len(y)
    sel = json.loads((RES / "selection.json").read_text())
    ps = {arm: {ts: json.loads(
        (RES / f"elicit_hold_{arm}_s{ts}_c{sel[f'{arm}-s{ts}']['ckpt']}.json")
        .read_text())["ps"] for ts in TSEEDS} for arm in ARMS}
    pos = [i for i in range(n) if y[i]]
    neg = [i for i in range(n) if not y[i]]
    rng = random.Random(0)
    boots = []
    for _ in range(10000):
        idx = [pos[rng.randrange(len(pos))] for _ in pos] + \
              [neg[rng.randrange(len(neg))] for _ in neg]
        yy = [y[i] for i in idx]
        ds = [auroc([ps["joint_9"][t][i] for i in idx], yy) -
              auroc([ps["s6_9"][t][i] for i in idx], yy) for t in TSEEDS]
        boots.append(sum(ds) / 3)
    boots.sort()
    point = sum(auroc(ps["joint_9"][t], y) - auroc(ps["s6_9"][t], y)
                for t in TSEEDS) / 3
    p5 = boots[int(.05 * len(boots))]
    res = {"n": n, "prevalence": sum(y) / n,
           "auroc": {arm: {str(t): auroc(ps[arm][t], y) for t in TSEEDS}
                     for arm in ARMS},
           "brier": {arm: {str(t): sum((p - c) ** 2 for p, c in
                                       zip(ps[arm][t], y)) / n for t in TSEEDS}
                     for arm in ARMS},
           "primary": {"delta_auroc": point, "p5_onesided": p5,
                       "ci95": [boots[250], boots[9750]], "passes": p5 > 0}}
    print(f"== MECANISMO holdout (n={n}, prev={res['prevalence']:.3f}) ==")
    for arm in ARMS:
        print(f"  {arm}: AUROC por seed = "
              f"{[round(res['auroc'][arm][str(t)], 3) for t in TSEEDS]}")
    print(f"PRIMÁRIO ΔAUROC(joint-9 − s6-9) = {point:+.4f}  p5={p5:+.4f}  "
          f"CI[{boots[250]:+.4f},{boots[9750]:+.4f}] => "
          f"{'PASSA' if p5 > 0 else 'FALHA'}")
    (RES / "mech_results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "data":
        data()
    elif m == "prep":
        prep(sys.argv[2])
    elif m == "elicit":
        elicit(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif m == "seldev":
        seldev()
    elif m == "stats":
        stats()
