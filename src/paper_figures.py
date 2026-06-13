"""
Figuras do paper (GO da auditoria final, especificação do Codex):
F1 - risk-coverage in separate panels (synthetic seed-7 | HellaSwag) with
     hierarchical uncertainty (items+seeds) and confirmatory/descriptive labels.
F2 - accuracy-compute: A0, A1, uniform vote, cascade; tokens on the main axis;
     non-inferiority margin shown.
F3 - per-train-seed delta distribution (heterogeneity made explicit).

Uso: python -m src.paper_figures   →  figures/*.png
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MECH = Path("data/results/bakeoff/tt4_mech")
FINAL = Path("data/results/bakeoff/tt4_final")
FIG = Path("figures")
SEEDS = list(range(11, 21))


import hashlib


def sha_priorities(bodies, ntie=100):
    """100 prioridades SHA partilhadas (protocolo oficial dos empates)."""
    return np.array([[int(hashlib.sha256(f"{b}||{t}".encode()).hexdigest()[:8], 16)
                      for b in bodies] for t in range(ntie)])


def risk_coverage(scores, y, grid, P):
    """média sobre as 100 ordenações SHA (empates do codebook são materiais)."""
    n = len(y)
    s = np.asarray(scores)
    yy = np.asarray(y)
    acc = np.zeros(len(grid))
    ks = [max(1, int(c * n)) for c in grid]
    for t in range(P.shape[0]):
        order = np.lexsort((P[t], -s))
        err = np.cumsum(1 - yy[order]) / np.arange(1, n + 1)
        acc += np.array([err[k - 1] for k in ks])
    return acc / P.shape[0]


def rc_band(ps_by_seed, y, grid, P, reps=300, seed=0):
    """banda hierárquica: reamostra itens (estratificado) e seeds; empates SHA."""
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        ss = rng.choice(SEEDS, len(SEEDS))
        per = {t: risk_coverage(np.asarray(ps_by_seed[t])[idx], y[idx], grid, P[:, idx])
               for t in set(ss)}
        w = {t: list(ss).count(t) for t in set(ss)}
        curves.append(np.average([per[t] for t in per], axis=0,
                                 weights=[w[t] for t in per]))
    curves = np.array(curves)
    mean = np.mean([risk_coverage(ps_by_seed[t], y, grid, P) for t in SEEDS], axis=0)
    return mean, np.percentile(curves, 5, axis=0), np.percentile(curves, 95, axis=0)


def load_mech_hold():
    rows = json.loads((MECH / "base_hold.json").read_text())
    y = [r["correct"] for r in rows]
    bodies = [r["body"] for r in rows]
    sel = json.loads((MECH / "selection.json").read_text())
    ps = {arm: {t: json.loads(
        (MECH / f"elicit_hold_{arm}_s{t}_c{sel[f'{arm}-s{t}']['ckpt']}.json")
        .read_text())["ps"] for t in SEEDS} for arm in ("s6_9", "joint_9")}
    return y, ps, bodies, None


def load_x():
    rows = json.loads((FINAL / "base_x.json").read_text())
    y = [r["correct"] for r in rows]
    bodies = [r["body"] for r in rows]
    ps = {arm: {t: json.loads((FINAL / f"elicitx_{arm}-s{t}.json").read_text())["ps"]
                for t in SEEDS} for arm in ("s6_9", "joint_9")}
    from .bakeoff_stats import platt_apply
    s6b = json.loads((FINAL / "elicitx_base.json").read_text())["ps"]
    t = json.loads(Path("data/results/bakeoff/tt4_teachers_frozen.json").read_text())["platt_s6"]
    p_ext = platt_apply(t["w"], t["b"], [(v - t["mu"]) / t["sd"] for v in s6b])
    return y, ps, bodies, p_ext


def f1():
    grid = np.linspace(0.1, 1.0, 19)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, (title, loader, tag) in zip(axes, [
            ("Synthetic seed-7 (descriptive, 10 pairs)", load_mech_hold, "synth"),
            ("HellaSwag 651-1050 (incremental gate not confirmed)", load_x, "hs")]):
        y, ps, bodies, p_ext = loader()
        P = sha_priorities(bodies)
        for arm, cor, nome in (("joint_9", "tab:blue", "joint-9 reporter"),
                               ("s6_9", "tab:orange", "s6-9 reporter (control)")):
            m, lo, hi = rc_band(ps[arm], y, grid, P)
            ax.plot(grid, m, color=cor, label=nome)
            ax.fill_between(grid, lo, hi, color=cor, alpha=0.18)
        if p_ext is not None:
            ax.plot(grid, risk_coverage(p_ext, y, grid, P), color="tab:green",
                    ls="--", lw=1.2, label="external S6+Platt (frozen)")
        ax.plot(grid, risk_coverage(np.asarray(y, dtype=float), y, grid, P),
                color="k", ls="-.", lw=1, label="oracle")
        ax.plot(grid, risk_coverage(np.zeros(len(y)), y, grid, P), color="gray",
                ls=":", lw=1.2, label=f"random (error={1-np.mean(y):.2f})")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("coverage")
        ax.set_ylabel("selective risk (error among accepted)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle("Risk\u2013coverage of the reporter (band: hierarchical uncertainty over items and seeds, 5\u201395%)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "f1_risk_coverage.png", dpi=160)
    print("F1 ->", FIG / "f1_risk_coverage.png")


def f2():
    r = json.loads(Path("data/results/bakeoff/cascade_block_results.json").read_text())
    n = r["n"]
    toks = {"A0 (thinking-disabled)": None, "A1 (thinking)": None}
    # tokens medianos por política a partir do bloco contrafactual
    recs = [json.loads(l) for l in
            Path("data/results/bakeoff/cascade_block.jsonl").read_text().splitlines()]
    a0t = sum(x["A0"]["tokens"] for x in recs)
    a1t = sum(x["A1"]["tokens"] for x in recs)
    from src.score_gsm8k import norm_num

    def nv(val):
        return norm_num(str(val)) if val is not None else None
    a0c = sum(1 for x in recs if x["A0"]["val"] is not None
              and nv(x["A0"]["val"]) == nv(x["gold"])) / n
    a1c = sum(1 for x in recs if x["A1"]["val"] is not None
              and nv(x["A1"]["val"]) == nv(x["gold"])) / n
    pts = [("A0", a0t / n, a0c, "tab:gray"),
           ("A1", (a0t + a1t) / n if False else a1t / n, a1c, "tab:orange"),
           ("uniform vote (6)", r["tokens"]["uniform"] / n, r["a2_uniform"], "tab:red"),
           ("cascade (confirmed)", r["tokens"]["cascade"] / n, r["cascade"], "tab:blue")]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for nome, x, yv, c in pts:
        ax.scatter(x, yv, color=c, s=90, zorder=3)
        ax.annotate(nome, (x, yv), textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax.axhspan(r["a2_uniform"] - 0.02, r["a2_uniform"], color="tab:red", alpha=0.10,
               label="non-inferiority margin (\u22120.02 vs uniform)")
    ax.set_xlabel("tokens per item (measured, GSM8K 190\u2013339)")
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy vs compute (confirmed: cascade non-inferior at 47% of tokens)",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "f2_accuracy_compute.png", dpi=160)
    print("F2 ->", FIG / "f2_accuracy_compute.png")


def f3():
    from src.bakeoff_stats import auroc
    y7, ps7, _, _ = load_mech_hold()
    yx, psx, _, _ = load_x()
    d7 = [auroc(ps7["joint_9"][t], y7) - auroc(ps7["s6_9"][t], y7) for t in SEEDS]
    dx = [auroc(psx["joint_9"][t], yx) - auroc(psx["s6_9"][t], yx) for t in SEEDS]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (d, nome, c) in enumerate([(d7, "synthetic seed-7\n(descriptive)", "tab:blue"),
                                      (dx, "HellaSwag\n(not confirmed)", "tab:purple")]):
        xj = np.full(len(d), i) + (np.arange(len(d)) - 4.5) * 0.03
        ax.scatter(xj, d, color=c, s=60, alpha=0.85)
        ax.hlines(np.mean(d), i - 0.22, i + 0.22, color=c, lw=2.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["synthetic seed-7\n(descriptive)", "HellaSwag\n(not confirmed)"])
    ax.set_ylabel("\u0394AUROC (joint-9 \u2212 s6-9) per train-seed")
    ax.set_title("Per-seed \u0394AUROC across 10 training-seed pairs (bar = mean)",
                 fontsize=10)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "f3_seed_heterogeneity.png", dpi=160)
    print("F3 ->", FIG / "f3_seed_heterogeneity.png")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    f1()
    f2()
    f3()
