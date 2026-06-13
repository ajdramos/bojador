# RUNBOOK — como correr os testes (sempre igual)

> Para comparar antes/depois de treinar, **tudo tem de ser igual**: mesmo modelo,
> mesmas definições, mesma ordem de itens, mesmo N. Só pode mudar o checkpoint do
> modelo. Este documento fixa o protocolo.

## Definições fixas (NÃO mudar entre runs)

| | Valor |
|---|---|
| Inferência | `mlx_lm`, local (M4) |
| Thinking | **ON** (`enable_thinking=True`) — para geração (glorp, GSM8K) |
| Temperatura | **0** (greedy, determinístico) |
| Prompt | **exato**, sem adaptações por modelo |
| Itens | os **primeiros N** (determinístico, mesma ordem) |
| Pontuação | nosso benchmark = Claude pela rubrica; chão = determinístico |

**N fixos:** GSM8K = **200** · MCQ = **500** por benchmark · glorp = o prompt completo (1 vez).

## Regra 1 — correr SEM buffer (para ver o progresso)

O Python guarda o output em buffer quando escreve para ficheiro → não vês nada até
ao fim. **Usar sempre `-u`** (ou `PYTHONUNBUFFERED=1`). Os scripts também já fazem
`flush` no progresso. Para corridas longas, background + log:

```bash
./.venv/bin/python -u -m src.<modulo> ... > data/results/<log>.log 2>&1 &
tail -f data/results/<log>.log          # acompanhar ao vivo
```

## Regra 2 — um teste de cada vez

Não correr dois testes em simultâneo: competem pelo GPU e atrasam-se mutuamente.

## Os comandos

### 1. Nosso benchmark (glorp)
```bash
./.venv/bin/python -u -m src.run_glorp --slug <modelo>
# outro modelo:
./.venv/bin/python -u -m src.run_glorp --model <id-mlx> --slug <modelo>
```
→ resposta crua em `data/results/glorp_<modelo>.txt`.
→ depois o Claude pontua pela rubrica (`cogprobe/pci-tini/docs/RUBRIC.md`) e guarda
`data/results/eval_<modelo>.md`.

### 2. Chão — GSM8K (matemática, geração)
```bash
./.venv/bin/python -u -m src.floor_gsm8k --n 200 --slug <modelo> \
  > data/results/floor_gsm8k_<modelo>.log 2>&1 &
```
→ accuracy + `data/results/floor_gsm8k_<modelo>.json`.
Pré-requisito (uma vez): baixar o dataset
```bash
curl -L -o data/floor/gsm8k_test.jsonl \
  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
```

### 3. Chão — escolha múltipla (ARC-Challenge, HellaSwag, Winogrande)
```bash
./.venv/bin/python -u -m src.floor_mcq --bench all --n 500 --slug <modelo> \
  > data/results/floor_mcq_<modelo>.log 2>&1 &
```
→ `data/results/floor_mcq_<modelo>.json`.
Nota: MCQ é **logprob direto**, sem geração e **sem thinking** (compara a
probabilidade das opções). Datasets vêm do `datasets` (HuggingFace), em cache.

## Onde fica tudo

```
data/results/glorp_<modelo>.txt        resposta crua do glorp
data/results/eval_<modelo>.md          folha de avaliação (nosso benchmark)
data/results/floor_gsm8k_<modelo>.json GSM8K (+ .log)
data/results/floor_mcq_<modelo>.json   ARC/HellaSwag/Winogrande (+ .log)
data/floor/gsm8k_test.jsonl            dataset GSM8K (NÃO versionado)
```

## O vetor de um modelo (o que se compara antes/depois)

- **Nosso benchmark:** LLM-IQ (do glorp).
- **Chão:** GSM8K acc · ARC acc_norm · HellaSwag acc_norm · Winogrande acc.

**Gate de Pareto:** um checkpoint novo só é aceite se LLM-IQ **↑** E **nenhum** do
chão descer. Ver `src/report.py`.

## Setup do ambiente (uma vez)
```bash
python -m venv .venv && ./.venv/bin/python -m pip install -r requirements.txt
```

## Higiene de memória (OBRIGATÓRIO — incidente 2026-06-11)

O Mac congelou por esgotamento de memória unificada durante teacher-forcing
(`a0_signals` v1): forwards manuais devolvem logits [T, V] com V≈128k — criar
2-3 arrays desses por item num loop SEM limpar a cache do MLX acumula gigas.

Regras para QUALQUER script novo:
1. **Forwards manuais (não-`generate`)**: chamar `infer.cap_memory()` no
   início (limite de memória 12GB + cache 1GB → erro explícito em vez de
   congelar o sistema) e `mx.clear_cache()` por item/lote.
2. **NUNCA materializar [T, V] completo** para sequências longas. O próprio
   forward tem de receber chunks com KV cache; fazer um forward completo e
   cortar `logits` depois não reduz o pico (ver `a0_signals.token_stats`).
3. **Um job pesado de cada vez** no M4; antes de lançar, `pgrep -fl mlx`.
4. Nos primeiros itens de um run novo, verificar `mx.get_peak_memory()` ou
   pressão (`memory_pressure -Q`); se crescer monotonicamente, abortar.
5. `generate()` (incremental) é seguro; o risco é em scoring/logits manuais.
