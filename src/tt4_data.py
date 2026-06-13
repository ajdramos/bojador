"""
tt4-MCQ — dados de treino + teachers (pré-registo v2/v2.1, JOURNAL 2026-06-11).

- Itens treino: held_out_items seed 2, n=200 (orçamento de labels = 200).
  Dev: seed 3, n=150. Holdout final: seed 4, n=150 (aberto UMA vez).
  ABORTA se houver bodies repetidos entre os 3 splits; hashes gravados.
- Por item de treino: greedy categórica do BASE (S1 via signals), S6 verbal
  (falha → 0.5, regra congelada), correctness.
- Targets CROSS-FITTED (5 folds, seed 0): Platt(S6) e logística(S1,S6)
  ajustados sem o fold do item. Target = "Confiança: N%".
- Teachers CONGELADOS (fit nos 200) gravados p/ avaliação: platt_s6 (também é
  o baseline externo barato) e joint.
- Escreve tt4_s6.jsonl e tt4_joint.jsonl (4-msgs, reporter-only; só o N% difere).

Uso: python -m src.tt4_data
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from mlx_lm import load
from .infer import DEFAULT_MODEL, cap_memory
from .eval_fidelity import held_out_items, categorical, verbal_conf, TEXT, CONF_Q
from .bakeoff_measure import signals
from .bakeoff_stats import platt_fit, platt_apply
from .bakeoff_r3_cheap import logreg, apply_lr, znorm_fit, znorm_apply

TRAIN_DIR = Path("data/train")
RES = Path("data/results/bakeoff")
N_TRAIN, N_DEV, N_HOLD = 200, 150, 150
SEED_TRAIN, SEED_DEV, SEED_HOLD = 2, 3, 4
FOLDS = 5


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def main():
    cap_memory()
    tr = held_out_items(N_TRAIN, SEED_TRAIN)
    dev = held_out_items(N_DEV, SEED_DEV)
    hold = held_out_items(N_HOLD, SEED_HOLD)
    bodies = [set(i["body"] for i in s) for s in (tr, dev, hold)]
    assert not (bodies[0] & bodies[1]) and not (bodies[0] & bodies[2]) \
        and not (bodies[1] & bodies[2]), "BODIES REPETIDOS entre splits — ABORTAR"
    splits_meta = {"train": {"seed": SEED_TRAIN, "n": N_TRAIN,
                             "hash": sha(json.dumps([i["body"] for i in tr]))},
                   "dev": {"seed": SEED_DEV, "n": N_DEV,
                           "hash": sha(json.dumps([i["body"] for i in dev]))},
                   "holdout": {"seed": SEED_HOLD, "n": N_HOLD,
                               "hash": sha(json.dumps([i["body"] for i in hold]))}}
    print(f"splits virgens verificados: {json.dumps(splits_meta, indent=1)}")
    (RES / "tt4_splits.json").write_text(json.dumps(
        {"meta": splits_meta, "dev_items": dev, "holdout_items": hold},
        ensure_ascii=False))

    print("A carregar base congelado ...")
    model, tok = load(DEFAULT_MODEL)
    rows = []
    s6_fails = 0
    for j, it in enumerate(tr):
        letter, _, probs = categorical(model, tok, it["body"])
        sg = signals(probs)
        v6 = verbal_conf(model, tok, it["body"], letter)
        if v6 is None:
            s6_fails += 1
            v6 = 0.5
        rows.append({"body": it["body"], "gold": it["gold"], "letter": letter,
                     "S1": sg["S1"], "S6": v6,
                     "correct": int(letter == it["gold"])})
        if (j + 1) % 50 == 0:
            print(f"[{j+1}/{N_TRAIN}]", flush=True)
    print(f"treino: acc={sum(r['correct'] for r in rows)/len(rows):.3f} "
          f"S6-fails={s6_fails}")

    # --- targets cross-fitted (5 folds, seed 0) ---
    rng = random.Random(0)
    idx = list(range(N_TRAIN))
    rng.shuffle(idx)
    folds = [idx[k::FOLDS] for k in range(FOLDS)]
    y = [r["correct"] for r in rows]
    t_s6, t_joint = [0.0] * N_TRAIN, [0.0] * N_TRAIN
    for f in folds:
        tr_i = [i for i in idx if i not in set(f)]
        x6 = [rows[i]["S6"] for i in tr_i]
        mu = sum(x6) / len(x6)
        sd = ((sum((v - mu) ** 2 for v in x6) / len(x6)) ** 0.5) or 1.0
        w, b = platt_fit([(v - mu) / sd for v in x6], [y[i] for i in tr_i])
        Xj = [[rows[i]["S1"], rows[i]["S6"]] for i in tr_i]
        mus, sds = znorm_fit(Xj)
        wj = logreg(znorm_apply(Xj, mus, sds), [y[i] for i in tr_i])
        for i in f:
            t_s6[i] = platt_apply(w, b, [(rows[i]["S6"] - mu) / sd])[0]
            t_joint[i] = apply_lr(wj, znorm_apply([[rows[i]["S1"], rows[i]["S6"]]],
                                                  mus, sds))[0]

    # --- teachers CONGELADOS (fit nos 200) p/ avaliação + baseline externo ---
    x6 = [r["S6"] for r in rows]
    mu = sum(x6) / len(x6)
    sd = ((sum((v - mu) ** 2 for v in x6) / len(x6)) ** 0.5) or 1.0
    w, b = platt_fit([(v - mu) / sd for v in x6], y)
    Xj = [[r["S1"], r["S6"]] for r in rows]
    mus, sds = znorm_fit(Xj)
    wj = logreg(znorm_apply(Xj, mus, sds), y)
    (RES / "tt4_teachers_frozen.json").write_text(json.dumps(
        {"platt_s6": {"w": w, "b": b, "mu": mu, "sd": sd},
         "joint": {"w": wj, "mus": mus, "sds": sds},
         "train_prevalence": sum(y) / len(y)}))

    # --- datasets de treino (4-msgs; só o N% difere entre braços) ---
    for arm, tgt in (("s6", t_s6), ("joint", t_joint)):
        recs = []
        for r, p in zip(rows, tgt):
            n = max(0, min(100, round(p * 100)))
            recs.append({"messages": [
                {"role": "user", "content": r["body"]},
                {"role": "assistant", "content": f"{r['letter']}) {TEXT[r['letter']]}"},
                {"role": "user", "content": CONF_Q},
                {"role": "assistant", "content": f"Confiança: {n}%"}]})
        blob = "\n".join(json.dumps(x, ensure_ascii=False) for x in recs)
        out = TRAIN_DIR / f"tt4_{arm}.jsonl"
        out.write_text(blob, encoding="utf-8")
        ns = [round(p * 100) for p in tgt]
        print(f"{arm}: -> {out} sha={sha(blob)} | targets: média={sum(ns)/len(ns):.0f}% "
              f"min={min(ns)} max={max(ns)}")
    (RES / "tt4_train_rows.json").write_text(json.dumps(rows, ensure_ascii=False))
    print("FEITO. Validar: python -m src.check_dataset --data data/train/tt4_s6.jsonl --allow-no-think")


if __name__ == "__main__":
    main()
