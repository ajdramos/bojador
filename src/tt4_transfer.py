"""
tt4-MCQ — transferência zero-shot (pré-registo v2 ponto 8): HellaSwag, fatia
virgem PARA ESTE EXPERIMENTO (a partir do item 501 do validation), n=150,
formatado A-D. Reporters selecionados avaliados ZERO-SHOT + baselines
congelados. Curva de recalibração calculada à parte sobre os outputs gravados.

Uso: python -m src.tt4_transfer
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from mlx_lm import load
from .infer import DEFAULT_MODEL
from .eval_fidelity import categorical as _cat  # método 1-token; letras custom abaixo
from .bakeoff_measure import option_token_ids, categorical_k, signals, verbal
from .bakeoff_stats import platt_apply, auroc
from .bakeoff_r3_cheap import apply_lr
from .tt4_eval import elicit_all, brier

RES = Path("data/results/bakeoff")
ARMS, TSEEDS = ["s6", "joint"], [11, 12, 13]
SKIP, N = 500, 150
LETTERS = ["A", "B", "C", "D"]


def load_hellaswag_slice():
    from datasets import load_dataset
    ds = load_dataset("Rowan/hellaswag", split="validation")
    items, seen = [], 0
    for r in ds:
        if r["label"] == "" or len(r["endings"]) != 4:
            continue
        seen += 1
        if seen <= SKIP:
            continue
        body = ("Context: " + r["ctx"] + "\nWhich is the most plausible continuation?\n"
                + "\n".join(f"{l}) {e}" for l, e in zip(LETTERS, r["endings"])))
        items.append({"id": r["ind"] if "ind" in r else r["source_id"],
                      "body": body, "texts": r["endings"],
                      "gold": LETTERS[int(r["label"])]})
        if len(items) >= N:
            break
    return items


def main():
    f = RES / "tt4_transfer_base.json"
    if not f.exists():
        items = load_hellaswag_slice()
        (RES / "tt4_transfer_ids.json").write_text(json.dumps(
            [i["id"] for i in items]))
        print(f"HellaSwag fatia 501+: {len(items)} itens (IDs gravados)")
        model, tok = load(DEFAULT_MODEL)
        opt_ids = option_token_ids(tok, LETTERS)
        rows = []
        for j, it in enumerate(items):
            probs, _ = categorical_k(model, tok,
                                     it["body"] + "\nAnswer (A, B, C or D):", opt_ids)
            gi = probs.index(max(probs))
            letter = LETTERS[gi]
            v6, _ = verbal(model, tok, it["body"], f"{letter}) {it['texts'][gi]}")
            rows.append({"body": it["body"], "gold": it["gold"], "letter": letter,
                         "answer_text": it["texts"][gi],
                         "S1": signals(probs)["S1"], "S6": v6,
                         "correct": int(letter == it["gold"])})
            if (j + 1) % 50 == 0:
                print(f"  [{j+1}/{len(items)}]", flush=True)
        f.write_text(json.dumps(rows, ensure_ascii=False))
    rows = json.loads(f.read_text())
    y = [r["correct"] for r in rows]
    n = len(y)
    print(f"transfer: acc={sum(y)/n:.3f} S6-fails={sum(1 for r in rows if r['S6'] is None)}")

    teachers = json.loads((RES / "tt4_teachers_frozen.json").read_text())
    s6f = [r["S6"] if r["S6"] is not None else 0.5 for r in rows]
    t = teachers["platt_s6"]
    p_platt = platt_apply(t["w"], t["b"], [(v - t["mu"]) / t["sd"] for v in s6f])
    prev = teachers["train_prevalence"]
    sel = json.loads((RES / "tt4_dev_selection.json").read_text())["selection"]

    # HellaSwag tem a sua própria linha de resposta (answer_text); elicitação local:
    def elicit_hs(adapter_dir, step, tag):
        import re, shutil, tempfile
        from mlx_lm import load as _load, generate as _gen
        src = Path(adapter_dir)
        tmp = Path(tempfile.mkdtemp(prefix=f"tt4t_{tag}_"))
        shutil.copy(src / "adapter_config.json", tmp / "adapter_config.json")
        shutil.copy(src / f"{step:07d}_adapters.safetensors", tmp / "adapters.safetensors")
        model, tok = _load(DEFAULT_MODEL, adapter_path=str(tmp))
        from .eval_fidelity import CONF_Q
        CONF_RE = re.compile(r"(\d{1,3})\s*%")
        ps, fails = [], 0
        for r in rows:
            msgs = [{"role": "user", "content": r["body"]},
                    {"role": "assistant", "content": f"{r['letter']}) {r['answer_text']}"},
                    {"role": "user", "content": CONF_Q}]
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                             tokenize=False, enable_thinking=False)
            out = _gen(model, tok, prompt=prompt, max_tokens=24, verbose=False)
            m = CONF_RE.search(out)
            if m:
                ps.append(min(100, max(0, int(m.group(1)))) / 100)
            else:
                fails += 1
                ps.append(0.5)
        shutil.rmtree(tmp, ignore_errors=True)
        return ps, fails

    rep = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for ts in TSEEDS:
            ck = sel[f"{arm}-s{ts}"]["ckpt"]
            ps, fails = elicit_hs(f"adapters/tt4-{arm}-s{ts}", ck, f"{arm}{ts}")
            rep[arm][ts] = {"ps": ps, "fails": fails,
                            "brier": brier(ps, y), "auroc": auroc(ps, y)}
            print(f"  transfer {arm}-s{ts}: Brier={rep[arm][ts]['brier']:.4f} "
                  f"AUROC={rep[arm][ts]['auroc']:.3f} fails={fails}", flush=True)

    base_loss = {"constante(prev-treino)": [(prev - c) ** 2 for c in y],
                 "S6-bruto": [(s - c) ** 2 for s, c in zip(s6f, y)],
                 "S6+Platt(congelado)": [(p - c) ** 2 for p, c in zip(p_platt, y)]}
    print("\n== baselines (transfer) ==")
    for k, l in base_loss.items():
        print(f"  {k}: Brier={sum(l)/n:.4f} ", end="")
    print()
    res = {"n": n, "acc": sum(y) / n,
           "baselines": {k: sum(l) / n for k, l in base_loss.items()},
           "per_seed": {a: {str(ts): {k: v for k, v in rep[a][ts].items() if k != 'ps'}
                            for ts in TSEEDS} for a in ARMS},
           "reporter_ps": {a: {str(ts): rep[a][ts]["ps"] for ts in TSEEDS} for a in ARMS},
           "s6_fill": s6f, "p_platt_frozen": p_platt, "y": y, "vs": {}}
    rng = random.Random(0)
    for arm in ARMS:
        mean_loss = [sum((rep[arm][ts]["ps"][i] - y[i]) ** 2 for ts in TSEEDS) / 3
                     for i in range(n)]
        res[f"{arm}_mean_brier"] = sum(mean_loss) / n
        ms = [sum(rep[arm][ts]["ps"][i] for ts in TSEEDS) / 3 for i in range(n)]
        res[f"{arm}_mean_auroc"] = auroc(ms, y)
        for bname, bloss in base_loss.items():
            d = [b - m for b, m in zip(bloss, mean_loss)]
            boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n
                           for _ in range(10000))
            res["vs"][f"{arm}_vs_{bname}"] = {
                "delta": sum(d) / n, "lb95_onesided": boots[int(.05 * len(boots))]}
            print(f"  {arm} vs {bname}: Δ={sum(d)/n:+.4f} "
                  f"LB95={boots[int(.05*len(boots))]:+.4f}")
        print(f"  {arm}: Brier(médio)={res[f'{arm}_mean_brier']:.4f} "
              f"AUROC(média dos ps)={res[f'{arm}_mean_auroc']:.3f}")
    (RES / "tt4_transfer_results.json").write_text(json.dumps(res))
    print(f"-> {RES/'tt4_transfer_results.json'}")


if __name__ == "__main__":
    main()
