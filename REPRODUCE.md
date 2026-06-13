# Reproducing Bojador

Every number in the paper maps to a versioned artifact and a command below.
Run them yourself.

## Environment

```
python -m venv .venv && ./.venv/bin/pip install -r requirements.txt
```

Pinned (audited config, 2026-06-12): `mlx-lm==0.31.3`, `datasets==5.0.0`,
`numpy==2.4.6`, `matplotlib==3.11.0`. Model at an **immutable revision**:
`mlx-community/SmolLM3-3B-8bit @ 316f091e34982bc6eaf7f6cc1db82bdb77ac2103`.
Requires Apple Silicon (MLX/Metal). Artifact hashes: `docs/MANIFEST.sha256`.

**Reproduction rule:** run final evaluations in fresh processes, one command per
elicitation. Chaining evaluations inside a single process can perturb greedy
outputs (Section 7.3 of the paper); `docs/JOURNAL.md` records how we found that.

## Pipeline (each stage → its artifacts)

**0. Inference core & scoring**
`infer.py` (MLX generation + thinking parse + `cap_memory` guardrail) ·
`score_gsm8k.py` (tolerant semantic scorer, validated blind: 98.1% binary,
0 false-corrects).

**1. Capability floor (the Pareto floor)**
`floor_gsm8k.py`, `floor_mcq.py` → baseline GSM8K / ARC /
HellaSwag / Winogrande for SmolLM3-3B.

**2. Bake-off — which signals predict errors? (Section 4)**
`bakeoff_measure.py` (S1/S2/S3/S6 per item) → `bakeoff_stats.py`
(AUROC/AURC/Brier, stratified bootstrap, Platt, Holm) → `bakeoff_r2.py`
(ARC confirmatory) · `bakeoff_r2c.py` / `bakeoff_d3.py` (GSM8K generation,
S4 self-consistency) · `bakeoff_r3_cheap.py` / `bakeoff_r3b.py` (conditional
information, multi-sample calibration) · `bakeoff_d2c.py` (replication).
Routers that *failed*: `a0_signals.py`, `router_s6a0.py` (documented negatives).

**3. Cascade — selective compute (Section 5, CONFIRMED)**
`cascade_block.py` → frozen disagreement policy, non-inferiority vs uniform
voting, token/time accounting. `bakeoff_a0.py` → A0/A1/A2 matrix.

**4. Reporter-only training (Section 6)**
`tt4_data.py` (cross-fitted teachers, frozen) → `train_lora.py`
(`--mask-prompt`, `--train-seed`) → `tt4_eval.py` (audit + dev selection +
holdout, opened once) → `tt4_transfer.py` (cross-domain) ·
`tt4_repl.py` (independent 400-item replication, fresh processes) ·
`tt4_metrics.py` (AURC/MAE/paired) · `tt4_recalib.py` (recalibration curve).
`check_dataset.py` asserts mask + supervised tokens before any training.

**5. Mechanism — per-item information vs target richness (Section 6)**
`tt4_mech.py` (matched 9-value codebook, SHA tie-break) → `tt4_final.py`
(10 seed-pairs + cross-domain AURC, hierarchical bootstrap).

**6. Figures** — `paper_figures.py` → `figures/f1-f3.png` (no MLX needed).

## Audit trail

`docs/JOURNAL.md` is the full append-only lab log: every pre-registration,
gate, the three retracted over-claims, the statistical-method fix
(bootstrap-null → permutation), and the memory incident. `docs/RUNBOOK.md`
holds the fixed test protocol. The project was adversarially audited by a
second AI system throughout.

## Data generators (synthetic, held-out)

`probe_disposition.py` / `eval_fidelity.py` (`held_out_items`) generate the
synthetic ordering domain with disjoint, hashed splits per seed. `gen_*.py`
and `build_disp*.py` are earlier-iteration generators kept for history.
