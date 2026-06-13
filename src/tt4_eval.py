"""
tt4-MCQ — auditoria, dev, seleção e holdout (pré-registo v2/v2.1).

Fases (executadas em sequência; holdout abre UMA vez depois da seleção):
1. AUDIT: mask_prompt, seed no adapter_config, splits train/valid idênticos
   entre braços, 180 itens/época, hashes.
2. PREP <split>: base congelado nos itens do split → greedy, S1, S6, correct.
3. DEV: 6 adapters × checkpoints {30,60,90} → Brier do reporter; seleção por
   braço×seed = menor Brier (empate → checkpoint mais cedo). Falhas = 0.5.
4. HOLDOUT: 6 modelos selecionados + baselines (constante=prev. treino,
   S6 bruto, S6+Platt congelado [concorrente real], teacher joint congelado
   [referência]). Agregação v2.1: por item, loss média dos 3 seeds vs loss do
   baseline; bootstrap sobre os 150 itens; cada seed também reportado.
   PRIMÁRIO: Brier(joint-reporter) < Brier(S6+Platt congelado), LB95
   unilateral > 0. Secundários: AUROC, AURC, MAE vs teacher congelado.

Uso: python -m src.tt4_eval
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import tempfile
from pathlib import Path

from mlx_lm import load, generate
from .infer import DEFAULT_MODEL
from .eval_fidelity import categorical, verbal_conf, TEXT, CONF_Q
from .bakeoff_measure import signals
from .bakeoff_stats import platt_apply, auroc
from .bakeoff_r3_cheap import apply_lr

RES = Path("data/results/bakeoff")
ARMS, TSEEDS, CKPTS = ["s6", "joint"], [11, 12, 13], [30, 60, 90]
CONF_RE = re.compile(r"(\d{1,3})\s*%")


def audit():
    for arm in ARMS:
        for ts in TSEEDS:
            cfg = json.loads(Path(f"adapters/tt4-{arm}-s{ts}/adapter_config.json").read_text())
            assert cfg.get("mask_prompt") is True, f"{arm}-s{ts}: mask_prompt!=true"
            assert cfg.get("seed") == ts, f"{arm}-s{ts}: seed={cfg.get('seed')}≠{ts}"
    for part in ("train", "valid"):
        bodies = []
        for arm in ARMS:
            rows = [json.loads(l) for l in
                    Path(f"data/train/mlx_tt4_{arm}/{part}.jsonl").read_text().splitlines()]
            bodies.append([r["messages"][0]["content"] for r in rows])
        assert bodies[0] == bodies[1], f"split {part} difere entre braços!"
    n_train = len(Path("data/train/mlx_tt4_s6/train.jsonl").read_text().splitlines())
    assert n_train == 180, f"treino tem {n_train}≠180"
    hashes = {}
    for arm in ARMS:
        for ts in TSEEDS:
            p = Path(f"adapters/tt4-{arm}-s{ts}/adapters.safetensors")
            hashes[f"{arm}-s{ts}"] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    (RES / "tt4_audit.json").write_text(json.dumps(
        {"ok": True, "n_train": n_train, "adapter_hashes": hashes}, indent=2))
    print(f"AUDITORIA OK: 6 configs (mask+seed), splits idênticos, {n_train}/época, hashes gravados")


def prep(split):
    f = RES / f"tt4_{split}_base.json"
    if f.exists():
        return json.loads(f.read_text())
    items = json.loads((RES / "tt4_splits.json").read_text())[f"{split}_items"]
    print(f"PREP {split}: base congelado em {len(items)} itens ...")
    model, tok = load(DEFAULT_MODEL)
    rows = []
    for j, it in enumerate(items):
        letter, _, probs = categorical(model, tok, it["body"])
        v6 = verbal_conf(model, tok, it["body"], letter)
        rows.append({"body": it["body"], "gold": it["gold"], "letter": letter,
                     "S1": signals(probs)["S1"], "S6": v6,
                     "correct": int(letter == it["gold"])})
        if (j + 1) % 50 == 0:
            print(f"  [{j+1}/{len(items)}]", flush=True)
    f.write_text(json.dumps(rows, ensure_ascii=False))
    print(f"{split}: acc={sum(r['correct'] for r in rows)/len(rows):.3f} "
          f"S6-fails={sum(1 for r in rows if r['S6'] is None)}")
    return rows


def elicit_all(adapter_dir, step, base_rows, tag):
    src = Path(adapter_dir)
    tmp = Path(tempfile.mkdtemp(prefix=f"tt4_{tag}_"))
    shutil.copy(src / "adapter_config.json", tmp / "adapter_config.json")
    shutil.copy(src / f"{step:07d}_adapters.safetensors", tmp / "adapters.safetensors")
    model, tok = load(DEFAULT_MODEL, adapter_path=str(tmp))
    ps, fails, raws = [], 0, []
    for r in base_rows:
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
    shutil.rmtree(tmp, ignore_errors=True)
    return ps, fails, raws


def brier(ps, y):
    return sum((p - c) ** 2 for p, c in zip(ps, y)) / len(y)


def dev():
    f = RES / "tt4_dev_selection.json"
    if f.exists():
        return json.loads(f.read_text())
    base_rows = prep("dev")
    y = [r["correct"] for r in base_rows]
    table, sel = {}, {}
    for arm in ARMS:
        for ts in TSEEDS:
            best = None
            for ck in CKPTS:
                ps, fails, _ = elicit_all(f"adapters/tt4-{arm}-s{ts}", ck, base_rows,
                                       f"{arm}{ts}c{ck}")
                b = brier(ps, y)
                table[f"{arm}-s{ts}-c{ck}"] = {"brier": b, "fails": fails}
                print(f"  dev {arm}-s{ts} ck{ck}: Brier={b:.4f} fails={fails}", flush=True)
                if best is None or b < best[1] - 1e-12:   # empate → mais cedo
                    best = (ck, b)
            sel[f"{arm}-s{ts}"] = {"ckpt": best[0], "dev_brier": best[1]}
            print(f"SELECIONADO {arm}-s{ts}: checkpoint {best[0]}")
    out = {"table": table, "selection": sel}
    f.write_text(json.dumps(out, indent=2))
    return out


def holdout(selection):
    base_rows = prep("holdout")
    y = [r["correct"] for r in base_rows]
    n = len(y)
    teachers = json.loads((RES / "tt4_teachers_frozen.json").read_text())
    s6_fill = [r["S6"] if r["S6"] is not None else 0.5 for r in base_rows]
    t = teachers["platt_s6"]
    p_platt = platt_apply(t["w"], t["b"], [(v - t["mu"]) / t["sd"] for v in s6_fill])
    tj = teachers["joint"]
    Xj = [[(r["S1"] - tj["mus"][0]) / tj["sds"][0],
           (s - tj["mus"][1]) / tj["sds"][1]] for r, s in zip(base_rows, s6_fill)]
    p_joint_teacher = apply_lr(tj["w"], Xj)
    prev = teachers["train_prevalence"]

    rep = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for ts in TSEEDS:
            ck = selection["selection"][f"{arm}-s{ts}"]["ckpt"]
            ps, fails, raws = elicit_all(f"adapters/tt4-{arm}-s{ts}", ck, base_rows,
                                   f"H{arm}{ts}")
            import hashlib as _h
            ck_hash = _h.sha256(Path(f"adapters/tt4-{arm}-s{ts}/{ck:07d}_adapters.safetensors").read_bytes()).hexdigest()[:16]
            rep[arm][ts] = {"ps": ps, "fails": fails, "ckpt": ck, "ckpt_hash": ck_hash,
                            "raws": raws, "brier": brier(ps, y), "auroc": auroc(ps, y)}
            print(f"  holdout {arm}-s{ts} (ck{ck}): Brier={rep[arm][ts]['brier']:.4f} "
                  f"AUROC={rep[arm][ts]['auroc']:.3f} fails={fails}", flush=True)

    base_loss = {"constante(prev-treino)": [(prev - c) ** 2 for c in y],
                 "S6-bruto": [(s - c) ** 2 for s, c in zip(s6_fill, y)],
                 "S6+Platt(congelado)": [(p - c) ** 2 for p, c in zip(p_platt, y)],
                 "teacher-joint(ref)": [(p - c) ** 2 for p, c in zip(p_joint_teacher, y)]}
    print("\n== baselines (holdout) ==")
    for k, l in base_loss.items():
        print(f"  {k}: Brier={sum(l)/n:.4f}")

    res = {"y": y, "s6_fill": s6_fill, "p_platt_frozen": p_platt,
           "p_joint_teacher": p_joint_teacher,
           "baselines": {k: sum(l) / n for k, l in base_loss.items()},
           "per_seed": {arm: {str(ts): rep[arm][ts] for ts in TSEEDS}
                        for arm in ARMS},
           "primary": {}, "vs": {}}
    rng = random.Random(0)
    for arm in ARMS:
        mean_loss = [sum((rep[arm][ts]["ps"][i] - y[i]) ** 2 for ts in TSEEDS) / 3
                     for i in range(n)]
        res[f"{arm}_mean_brier"] = sum(mean_loss) / n
        for bname, bloss in base_loss.items():
            d = [b - m for b, m in zip(bloss, mean_loss)]   # >0 = reporter melhor
            boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n
                           for _ in range(10000))
            lb = boots[int(0.05 * len(boots))]
            res["vs"][f"{arm}_vs_{bname}"] = {"delta": sum(d) / n, "lb95_onesided": lb}
            flag = ""
            if arm == "joint" and bname == "S6+Platt(congelado)":
                res["primary"] = {"delta": sum(d) / n, "lb95": lb, "passes": lb > 0}
                flag = "  << PRIMÁRIO" + (" PASSA" if lb > 0 else " FALHA")
            print(f"  {arm} vs {bname}: Δ={sum(d)/n:+.4f} LB95={lb:+.4f}{flag}")
    (RES / "tt4_holdout_results.json").write_text(json.dumps(res, indent=2))
    print(f"-> {RES/'tt4_holdout_results.json'}")


def main():
    audit()
    selection = dev()
    holdout(selection)


if __name__ == "__main__":
    main()
