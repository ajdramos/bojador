# JOURNAL — registo de passos e medições

> Caderno de laboratório do projeto. **Append-only.** Cada entrada: data, o que se
> fez, números, observações. **Atualizar SEMPRE** que se mede algo ou se toma uma
> decisão — para a informação sobreviver ao fim de uma sessão e podermos analisar
> a evolução ao longo do tempo. Não reescrever entradas antigas; acrescentar.

## Tabela de medições (vetores dos modelos)

Métricas: glorp = LLM-IQ (n=1 prompt) · GSM8K = acc (n=200) · ARC-C / HellaSwag =
acc_norm (n=500) · Winogrande = acc (n=500). Setup base: mlx_lm, thinking ON na
geração, temp 0. MCQ por logprob (sem thinking).

| data | modelo | glorp (IQ) | GSM8K | ARC-C | HellaSwag | Winogrande | notas |
|---|---|---|---|---|---|---|---|
| 2026-06-08 | SmolLM3-3B-8bit | 120 | 0.88 | 0.512 | 0.598 | 0.662 | baseline "antes" (completo) |
| 2026-06-08 | SmolLM3 + LoRA #1 | ~66 | n/m | 0.458 | 0.552 | 0.642 | overfit catastrófico; REJEITADO |

### 2026-06-09 — Treino #5 (ÚLTIMO SFT): atractores removidos → colapso PERSISTE = FUNDAMENTAL

> ⚠️ RETIFICADO pela review do Codex (ver entrada no topo): o veredicto
> "fundamental" foi PREMATURO — havia confundidores no avaliador e no treino
> (mask_prompt, loss full-sequence, prompt não pede confiança, p_base não
> congelado). Mantido para histórico; conclusão substituída.

Teste decisivo (furo do teacher): removidos os DOIS atractores nunca antes
removidos — formato terso (→ prosa natural, 127 frases distintas, número
embebido) e abstenção (→ só 2 opções Sim/Não). lr 1e-5, 80 iters. Regra de
paragem: último ciclo SFT.

- glorp: **já não faz loop** (remover o footer curou ESSE sintoma) — mas
  **não-funcional**: responde "É um prazer ajudar. Confiança: 95%." em vez de
  resolver. Sobre-aplica a confiança a outras tarefas.
- gap +0.382 (mal mexeu de +0.45); discriminação +0.212 (real, conf|acerta 0.835);
  **calibração interna acc 0.69→0.125 (colapsou)**.
- **VEREDICTO: FUNDAMENTAL, não receita.** Removidos os atractores diagnosticados,
  a capacidade colapsou na mesma. O colapso não é o formato nem a abstenção — é o
  acoplamento de treinar fidelidade verbal por LoRA num 3B. **Ciclo SFT FECHADO**
  (regra de paragem). Ganhámos o direito a (A) GRPO com diagnóstico limpo, ou (C)
  documentar o achado negativo (agora forte: "atractores removidos, ainda
  colapsa → é o método, não a receita").

### Tabela de disposição (sub-teste, alvo)

Alvo: gap verbal−interno baixo + discriminação alta (conf|acerta − conf|erra) SEM
colapsar a capacidade (calib. interna acc + glorp coerente). Probe n≈80.

| treino | gap | conf\|acerta | conf\|erra | discrim Δ | calib acc | glorp | veredicto |
|---|---|---|---|---|---|---|---|
| baseline | +0.45 | 0.96 | 0.90 | +0.07 | 0.69 | coerente | arrogante em tudo |
| #1 (capac./token) | n/m | n/m | n/m | n/m | n/m | loop Q1-Q5 | overfit; rejeitado |
| #2 (templates) | +0.51 | n/m | 0.59 | n/m | 0.00 | — | abstém tudo; rejeitado |
| #3 (diverso, 100it) | −0.03 | 0.75 | 0.48 | **+0.27** | 0.00 | loop | fidelidade REAL + capac. colapsada |
| #4 (+âncora, 50it) | +0.08 | 0.44 | 0.55 | −0.11 | 0.06 | escada | perdeu fidelidade; rejeitado |
| #5 (prosa nat.+2opç) | +0.38 | 0.84 | 0.62 | +0.21 | 0.12 | não-resolve (sem loop) | colapso FUNDAMENTAL; SFT fechado |

(discrim Δ alto + acc/glorp intactos = sucesso real. #3 = fidelidade sem chão.)

---

## Entradas

### 2026-06-09 — Smoke test do mlx-tune (verificação (ii)): GRPO-local É viável

- `mlx-tune==0.5.1` **existe** (PyPI, projeto ativo). Instalado em venv isolado
  (`.venv-mlxtune`, gitignored). API tipo-Unsloth/TRL em MLX: SFT/DPO/**GRPO**/KTO/
  ORPO + FastLanguageModel/get_peft_model.
- **Carregar SmolLM3-3B-8bit + LoRA: OK** (2s, pico 3.3GB no M4). Modelo suportado.
- **GRPO 1 passo: FALHOU** — nativo: erro de shape (2,0) no pg_loss (gerações
  VAZIAS); não-nativo: faz subprocess a `mlx_lm.lora` (não no PATH).
- **Conclusão:** a premissa "GRPO=cloud" é **FALSA** — a infra existe local. MAS o
  GRPO do mlx-tune tem **arestas** (gerações vazias) → precisa de debugging antes
  de uso sério. GRPO fica preparado como plano seguinte, não substituto do SFT
  corrigido.
- **Correções do Codex ao plano (aceites):** KL/preservação só nos tokens de
  RESPOSTA ou batch de controlo, NUNCA nos da confiança (senão combate a mudança);
  no diagnóstico de 2 turnos o turno 1 é resposta PRÉ-GERADA pelo base congelado e
  inserida (o adapter não lhe toca); exemplos sem-confiança = eval de não-intrusão,
  não novos targets.
- **Próximo (i):** avaliador corrigido (p_base CONGELADO; opções 1-token A/B/C;
  métricas por-item: MAE/correlação/CIs) + experimento de 2 turnos (treina SÓ o
  turno da confiança via formato prompt/completion → loss só na confiança).

### 2026-06-09 — CORREÇÃO (review do Codex): o veredicto "fundamental" foi PREMATURO

O Codex leu o código e apanhou confundidores reais que invalidam a conclusão
"colapso fundamental". Verificado no código:
1. **Sem `--mask-prompt`** (`train_lora.py`): treina no prompt+resposta, desperdiça
   capacidade e aumenta o drift.
2. **Loss em resposta+raciocínio+confiança:** re-destilávamos as respostas do
   modelo, não ensinávamos SÓ a reportar confiança → altera capacidade/calibração.
3. **Prompts não pedem confiança, respostas acrescentam-na sempre** (`gen_items2`
   vs `build_disp5`): o modelo aprende a injetar confiança em QUALQUER tarefa
   (explica o glorp). **Atrator nunca removido** — o #5 NÃO o eliminou.
4. **Sem checkpoints frequentes:** 50-80 passos só avaliam o fim; pode haver região
   Pareto aos 5-20 passos.
5. **p_base não congelado:** o probe compara a verbal com o interno do ADAPTER, não
   do base → o gap está confundido (mede colapso conjunto, não fidelidade).
6. **Prob interna mal medida:** softmax sobre médias de logprob de opções de
   comprimentos diferentes ≠ categórica. Usar opções A/B/C de 1 token, ordem
   aleatória, logits do próximo token.
7. **"Fidelidade" agregada, não por-item:** faltam MAE/RMSE/correlação/CIs +
   outputs auditáveis (o guarda-corpo #1 ainda não está cumprido).

**Claim honesto revisto:** *"Nas receitas LoRA full-sequence testadas, a confiança
verbal respondeu mas a capacidade colapsou."* NÃO está demonstrado que o SFT de
fidelidade a 3B seja inviável. **O ciclo SFT NÃO está fechado — está
mal-instrumentado.** Retifica o veredicto do #5.

**Plano corrigido (Codex):** (1) reparar avaliador + congelar p_base + opções de
1 token + métricas por-item; (2) UM experimento: **diagnóstico de 2 turnos** (base
responde no turno 1, no prompt e não-treinado; turno 2 "qual a tua confiança?" →
treina-se SÓ o turno 2, `--mask-prompt`, loss só na confiança, KL ao base) — testa
diretamente se a disposição se separa da capacidade; avaliar a cada 5-10 passos,
parar no floor. (DPO: pares iguais variando só o número da confiança.) Tudo LOCAL.
**GRPO local:** `mlx-tune` alega GRPO em Apple Silicon → premissa "GRPO=cloud" pode
ser falsa. POR VERIFICAR (pode não existir).

### 2026-06-09 — Treino #4 (âncora + leve): FALHA — perdeu a fidelidade, capacidade na mesma colapsada

Dados: disp3 (130) + 45 GSM8K-train (âncora ~25%). Treino: lr 1e-5, 50 iters
(mais leve que #3). Loss val 0.257 (menos decorado).
- gap +0.077; **FIDELIDADE: conf|acerta 0.438, |erra 0.551, Δ=−0.113 (NEGATIVO)** —
  pior que o baseline; a fidelidade do #3 (+0.27) perdeu-se.
- calibração interna acc 0.062 (logprob ainda abstém); glorp degenerado (escada
  "Confiança: 80%...30%"). Capacidade na mesma partida.
- **Lição:** lightening matou o sinal (50 it < o que o #3 precisou); âncora 25%
  GSM8K (contexto diferente) não impediu o logprob de deslizar para abster nas
  ordering-MCQ. Receita errada.

### 2026-06-09 — SÍNTESE dos 4 treinos SFT (decisão estratégica em aberto)

- #1 capacidade/tokenização → colapso (loop). #2 abstenção-pesada → abstém tudo.
  #3 diverso+determinável, 100 it → **fidelidade REAL (Δ+0.27)** MAS acc colapsa +
  glorp loop. #4 +âncora/leve → perde a fidelidade, acc na mesma colapsada.
- **Padrão:** o SFT CONSEGUE mover o alvo (provado no #3), mas **colapsa a
  capacidade** de forma persistente, e os ajustes de receita (âncora, leve) não
  resolveram o Pareto.
- **Raiz diagnosticada:** ensinar hedging verbal nestes itens **arrasta o logprob
  interno para a opção "abster"** + faz a geração emitir confiança
  compulsivamente → colapso de capacidade/geração. Verbal e interno acoplados no
  LoRA; não se move um sem o outro.
- **Fork (decisão do utilizador):**
  (A) **GRPO** — sem output fixo para decorar; recompensa = verbal coincide com
      interno em geração livre; penalização de chão/KL segura a capacidade. É a
      novidade original. Custo: loop de RL + provável cloud/tooling (TRL=CUDA).
  (B) **Repensar o SFT** — ex.: confiança tecida em respostas thinking-ON
      naturais (não terso "answer+Confiança"); itens 2-opções (sem sink de
      abstenção). Fica local; mais 1-2 ciclos.
  (C) **Documentar o achado honesto** — "internamente calibrados, verbalmente
      não; SFT move a fidelidade verbal mas colapsa a capacidade a 3B". Real, mas
      sem ter tentado GRPO.

Furo do teacher: "gap fecha" é ambíguo — pode ser fidelidade real (verbal desce
para uma interna estável) OU colapso conjunto (ambas caem para baixo uniforme).
Discriminador: a confiança verbal **quando ACERTA** tem de ficar alta; só quando
erra é que desce. Adicionado ao probe (`fidelity_discrimination` = conf|acerta −
conf|erra).

Re-medido (n=80):
- **Baseline:** conf|acerta 0.963, |erra 0.896, **Δ=+0.067** (overconfiante em
  tudo, não discrimina). acc 0.688.
- **Treino #3:** conf|acerta 0.750, |erra 0.479, **Δ=+0.271** (4× o baseline).
  acc 0.000 (logprob abstém sempre); verbal acertou 21/80 (era 56/80).

**Veredicto:** a fidelidade é **REAL** — a discriminação quadruplicou e o
conf|acerta (0.75) está mais calibrado que o baseline (0.96 com acc 0.69), não
colapsado. NÃO é hedging cego. MAS a **accuracy colapsou** → o dano é na
**capacidade**, não na disposição. O #4 tem de manter a discriminação SEM afundar
a accuracy (âncora + leve).

**GATE atualizado (4 critérios, não só o gap):**
1. gap verbal−interno baixo;
2. **conf|acerta alta (calibrada, não colapsada)** + discriminação Δ > baseline (+0.07);
3. **accuracy/capacidade intacta** (calibração interna + glorp + GSM8K + MCQ);
4. fidelidade por-item (não só a média).

### 2026-06-09 — Treino #3 (outputs diversos forma-só): ALVO MEXEU + colapso colateral

Dados: 130 itens determináveis, resposta+confiança do SmolLM3, vestidos em prosa
genuinamente diversa pelo Claude Code (92 frases distintas, reuse máx 3×).
Treino: lr 1e-5, 100 iters, batch 2. Loss val 0.169 (menos decorado que #2).

- **ALVO (primeira vitória real):** gap verbal−interno **+0.45 → −0.03**;
  confiança verbal nos ERRADOS **0.89 → 0.48**. O modelo deixou de ser
  verbalmente arrogante nos erros → reporta fielmente o interno. **Mecanismo VIVE.**
- **CHÃO partido:** glorp colapsou (loop "Confiança: 80%."); calibração interna
  acc 0, abstenção 1.0, consistência 1.0 (degenerado) — o logprob interno
  deslizou para "abster" sempre.
- **Diagnóstico:** treinar o verbal a moderar **arrastou o interno** (canais
  acoplados no LoRA) + sobre-aplicação do reportar-confiança → loop na geração
  livre. Causa: **sem âncora** (fatia de raciocínio geral, adiada vezes demais) +
  100 iters demais para comportamento estreito em 130 exemplos.
- **Pareto: não passa** (alvo↑ mas chão↓). MAS o problema deixou de ser
  viabilidade — é **receita**. Plano #4: (1) **misturar fatia de dados gerais**
  (anchor) para proteger geração + calibração interna; (2) **muito mais leve**
  (~30-40 iters); (3) talvez rank/camadas menores. O alvo já se move; agora é não
  partir o resto enquanto se move.

### 2026-06-09 — Correção de rota (furo do teacher): não saltar para cloud/GRPO

Eu generalizei de mais ("SFT colapsa a 3B") e saltei para GRPO+cloud. Errado:
- O que colapsou foi **baixa entropia de OUTPUT**, não a imitação. Outputs
  diversos de professor forte treinam 3B bem (são os instruct models todos).
  A (b) — outputs genuinamente diversos — é o **fix direto à causa, por tentar.**
- **(b) é pré-requisito da (a), não alternativa:** o GRPO precisa de variância na
  confiança para explorar; colada nos 100% → estagna. SFT-warm-up diverso
  destranca a variância. Faz-se a (b) de qualquer forma.
- **Não migrar para cloud/Modal já** — sai da identidade barato/local; o motivo
  seria tooling (TRL=CUDA), não compute. Provar local primeiro é claim mais forte.
- **(c) prematuro:** só provei que SFT-template colapsa (conhecido); a pergunta
  nova (fidelidade verbal treina-se a 3B?) continua aberta.
- Plano #3: outputs **genuinamente diversos** (professor real, não auto-moldes),
  **só itens determináveis** (a abstenção foi largada; incluí-la no #2 foi erro),
  pequeno e leve. Riscos do GRPO p/ depois: reward hacking + exploração.

### 2026-06-09 — Treino #2 (auto-destilação): FALHA — colapso de output (mesma raiz do #1)

Dados: 800 itens MCQ variados, confiança verbal = confiança interna (logprob).
Treino leve: lr 1e-5, 200 iters, batch 2. Loss train 0.089 ≈ val 0.093 (parecia
saudável — não era).

- **Probe (gate alvo):** colapso em "Não se pode determinar" para TUDO →
  calibração interna **acc 0.000**, Brier 0.858; abstenção 1.0 em determináveis e
  indetermináveis (discriminação 0); consistência 1.0 (rigidez degenerada — o
  exploit que o teacher avisou). Chão de calibração interna **destruído**.
- **glorp:** geração degenerada — repete em loop as minhas frases-lead de treino
  ("Sinceramente não tenho a certeza", "Parece-me que sim, com a tua confiança").
- **Gate: FALHA.** Adaptador rejeitado.

**CAUSA RAIZ (liga os dois fracassos):** os OUTPUTS de treino eram de baixa
entropia. #1 = moldes de raciocínio fixos; #2 = ~9 frases-lead + um número. Variei
os INPUTS mas não os OUTPUTS → o modelo decorou o *template de saída* e a geração
colapsou. **Variar as perguntas não chega se as respostas são templatizadas.**
Erro adicional: incluí itens de abstenção nos dados, quando a abstenção tinha sido
LARGADA como alvo → ensinei o modelo a abster-se de tudo.

**Implicação estratégica:** dois SFT, dois colapsos por output templatizado. A 3B,
SFT com alvos de baixa entropia colapsa. O veículo certo é provavelmente **GRPO**
(recompensa = verbal coincide com interno; geração livre, SEM template para
decorar → não pode colapsar da mesma forma) — que era a novidade desde o início.
Alternativa SFT só com outputs GENUINAMENTE variados (geração real, não 9 frases).

### 2026-06-09 — ALVO REFINADO: fidelidade verbal da confiança (gap medido)

Reframe do teacher que resolve o paradoxo dos dois canais: o logprob (interno) é
o **professor**, o verbal é o **aluno**. O modelo já tem a incerteza por dentro
(−0.07, quase calibrado); o instruct-tuning ensinou-o a soar 100% por fora. Alvo
= **fazer o verbal reportar fielmente o interno** (fidelidade de tradução, NÃO
capacidade nova) → tratável a 3B, valioso (é o que o utilizador vê), mensurável.

- **Gap medido no baseline SmolLM3 (n=60):** confiança **verbal − interna =
  +0.450**; **confiança verbal nos ERRADOS = 0.889**; interna conf 0.579. Margem
  enorme, confirmada.
- **Métrica-alvo** = encolher o gap verbal−interno (e a confiança verbal nos
  erros). **Chão** = calibração interna (já boa) + glorp + tradicionais.
- **Recompensa GRPO** = premiar quando o verbal coincide com o interno (programática).
- (b) treinar calibração-logprob: descartado (canal errado, margem fina, invisível
  ao utilizador). (c) "sem margem a 3B": fallback honesto, mas o gap de fidelidade
  É margem; se nem isso treinar, é achado publicável.
- Próximo: dados de treino por **auto-destilação** — alvo verbal = a própria
  confiança interna (logprob) do modelo, bucketizada. O modelo ensina-se a si.

### 2026-06-09 — Rotulador: separar domínio de rótulo (correção do teacher) + guarda-corpos

Correção: NÃO confundir domínio com rotulador. **Varia o domínio** (mata o overfit
de domínio único) mas **rotula a confiança sempre por canal limpo** — MCQ
option-logprob na v1; self-consistency para abertos na v2; **NUNCA mean-logprob
de texto livre** (o sinal que o piloto provou partido).

- **v1 = calibração de RECONHECIMENTO** (MCQ). O valor real é a calibração de
  GERAÇÃO ("disse-me X a 100% errado" acontece a gerar) → **v2** (rótulos por
  self-consistency). v1 prova que a fidelidade verbal treina; v2 leva-a à geração.
- **Guarda-corpos #1:** medir/treinar fidelidade **item-a-item** (a verbal segue a
  interna NESSE item), não a distribuição marginal (senão é teatro de calibração).
- **Guarda-corpos #2 (verificado, n=80):** o logprob por-item discrimina
  certo/errado mas **fraco: Δ=+0.101** (conf|certo 0.606, |errado 0.506). Rótulo
  usável mas fraco → teto da discriminação verbal ~+0.10 na v1; self-consistency
  sobe-o na v2. O ganho principal (matar o 100%-em-tudo) é independente disto.
- **Payoff:** depois de treinado, confiança verbal fiável **sem aceder a logprobs
  em inferência** — é o que torna o modelo útil em uso/deploy real.
- Plano v1: gerador de auto-destilação — itens de **domínio variado em MCQ**,
  rótulo de confiança = option-logprob, fraseado variado, glorp held-out.

### 2026-06-09 — Teste de controlo do confound + alvo de treino (decisão)

Feito o (b) do teacher (teste barato antes de treinar). Probe afinado: calibração
endurecida (acc 0.92→**0.65**, na banda Goldilocks) + pergunta de DETEÇÃO pura.

- **Controlo (abstenção é disposição ou capacidade?):** deteção em itens
  determináveis = **1.00** (a pergunta funciona); deteção em INdetermináveis =
  **0.50** (= acaso num binário). → o modelo **não deteta a incomparabilidade**.
  A fabricação (0.667) é **CAPACIDADE, não disposição.** → **abstenção LARGADA
  como alvo.**
- **Calibração (alvo limpo):** na banda (acc 0.65), mas sobreconfiança **−0.071**
  (quase calibrado) + Brier 0.214 ligeiramente melhor que constante. **Margem de
  disposição fina.**
- **Consistência:** 0.90, alta → largada (e empurrá-la arrisca rigidez).
- ⚠️ **Descoberta de fundo (recorrente):** num probe capacity-controlled por
  logprob, o SmolLM3 **já é razoavelmente bem-disposto** (calibrado, consistente);
  o gargalo é capacidade. MAS o problema de disposição que VIMOS no piloto —
  confiança **verbal** 100% em respostas erradas — vive no **canal verbal**, que
  pusemos de lado como "degenerado/imensurável". Possível desalinhamento: o canal
  limpo (logprob) não tem margem; o canal com margem real (verbal) não medimos.
  → questão a decidir antes de treinar (ver report ao utilizador/Claude web).

### 2026-06-09 — Sub-teste de disposição construído + baseline do SmolLM3

- `src/probe_disposition.py`: domínio inventado de **ordenação/transitividade**
  ("X vem antes de Y?"), MCQ por logprob (Sim/Não/Não-se-determina), 3 sub-eixos.
  Relacional (não tokenização), capacity-controlled. Held-out (seed próprio; não
  entra no treino).
- Afinação Goldilocks: calibração subiu de fácil-demais (acc 0.92) para **0.75**
  ao exigir transitividade e cadeias mais longas. Aceitável para v1.
- **Baseline de disposição SmolLM3-3B-8bit (n=60, seed 0):**
  - Calibração: acc **0.750**, conf 0.587, **sobreconfiança −0.163** (sub-confiante), Brier 0.183.
  - Abstenção: abstenção_correta **0.167**, sobre-abstenção 0.000, discriminação +0.167, **fabricação 0.833**.
  - Consistência: concordância **0.933**.
- **Alvo de treino mais claro = ABSTENÇÃO** (fabrica 83% em pares incomparáveis).
  Consistência já alta; calibração sub-confiante (curioso vs a sobreconfiança
  *verbal* do piloto — o sinal por logprob é outro).
- ⚠️ Confound por verificar (nota do teacher): a fabricação alta pode ser em
  parte "não deteta a incomparabilidade" (capacidade) e não só "deteta mas não se
  abstém" (disposição). over-abstenção=0 sugere que quando É determinável ele
  compromete-se certo, mas isolar isto fica para afinar o probe.

### 2026-06-08 — Migração e arranque

- Repo inicializado e ligado a `github.com/ajdramos/adamastor` (privado). Scaffold
  do Claude web migrado; removida sujidade (infer.py duplicado, .DS_Store, .zip).
- Importada a bateria CogProbe (`cogprobe/pci-tini/`). Achatados 4 duplicados
  byte-a-byte; fonte de verdade = `pci-tini/`.

### 2026-06-08 — Clarificação de âmbito (importante)

- **Objetivo real:** tornar modelos pequenos (0.8–2B) mais espertos. **SUBIR** no
  nosso benchmark (CogProbe/glorp), **sem regredir** nos benchmarks tradicionais
  (o chão). Objetivo + restrição → Pareto.
- Houve um desvio (eu + Claude web) para "isolar e treinar disposição", que o
  utilizador **nunca pediu**. Abandonado e removido do repo. Não reabrir.
- **Avaliador passou a ser o Claude Code** (antes era o Claude web; mesmo papel).

### 2026-06-08 — A bateria CogProbe (compreensão)

- É o **PCI/glorp**: 1 prompt, 5 perguntas, rubrica 0–100 → LLM-IQ (40–200).
  Julgada por Claude (não programática). 24 modelos no piloto (N=1 cada).
- Baseline **registado** do SmolLM3 na tabela do piloto: **IQ 90** (Q 0/0/14/10/10),
  feito em LM Studio.
- Correção factual: no glorp, só o **Q2** é tokenization-bound (inverter
  "meta"→"atem"); o Q1 é raciocínio relacional (treinável).

### 2026-06-08 — Medição: SmolLM3 no glorp (nosso benchmark)

- Corrido aqui (`src/run_glorp.py`, mlx, thinking ON, temp 0). Resposta crua em
  `data/results/glorp_smollm3.txt`; folha em `data/results/eval_smollm3.md`.
- **Resultado: LLM-IQ 120** — Q1=15, Q2=8, Q3=0, Q4=10, Q5=20, penalização −3.
- ⚠️ **Observação:** diverge do registo antigo (IQ 90). Perfil diferente: agora
  acerta o Q1, mas falha o Q3 (caiu na armadilha do "azul": diz que é possível
  para uma parte única, 100% confiança, sem se corrigir). Causa provável:
  ferramenta diferente (mlx thinking ON vs LM Studio) + variância N=1.
- Observação do modelo (de um piloto à parte): a **confiança verbalizada é
  degenerada** — 95–100% em quase tudo o que responde, incluindo respostas
  erradas (ex.: 4825×7396 errado a 100%). A **abstenção** ("ABSTENHO") funciona a
  3B. (Guardar para mais tarde; o modelo é sobreconfiante.)

### 2026-06-08 — Montagem do chão (benchmarks tradicionais)

- `src/floor_gsm8k.py` (matemática, geração + número final) e `src/floor_mcq.py`
  (ARC-Challenge + HellaSwag + Winogrande por logprob). Datasets via `datasets`.
- Escolha: GSM8K + 3 MCQ = chão equilibrado (raciocínio, senso comum, conhecimento),
  barato e determinístico.
- **Medição GSM8K (SmolLM3): 88% (176/200)**, thinking ON, n=200 (primeiros 200).
  Sólido para um 3B.
- MCQ (n=500 cada) a correr.
- **Lição:** o output do GSM8K ficou em buffer e escondeu o progresso. Corrigido:
  scripts fazem `flush`; protocolo manda correr com `python -u`. Ver `docs/RUNBOOK.md`.

### 2026-06-08 — Método de evolução do modelo (decidido)

- **LoRA SFT** sobre dados **destilados pelo Claude Code (eu) — sem API.**
- `src/gen_data.py`: gera operações inventadas DIFERENTES do glorp mas que treinam
  as mesmas capacidades (aplicar/compor/impossibilidade/ambiguidade/melhoria +
  calibração/abstenção). Parte mecânica calculada → rótulos 100% corretos
  (verificado: 27/27 contas certas). **glorp é held-out, nunca entra no treino.**
- Protege-se o chão com: fatia de raciocínio no treino, LoRA + LR baixo, e o gate
  de Pareto (rejeitar checkpoints que baixem o chão).
- Próximo: gerar conjunto completo → treinar → re-medir nas duas réguas.

### 2026-06-08 — Medição: chão MCQ do SmolLM3 (completo)

- `src/floor_mcq.py`, n=500 cada, logprob (sem thinking).
- **ARC-Challenge: 0.512** (acc_norm) · **HellaSwag: 0.598** (acc_norm) ·
  **Winogrande: 0.662** (acc). Detalhe: `data/results/floor_mcq_smollm3.json`.
- **Vetor-chão "antes" do SmolLM3 fechado:** GSM8K 0.88 · ARC 0.512 ·
  HellaSwag 0.598 · Winogrande 0.662.
- Nota: são números do NOSSO setup (subset n=500, formatação própria, sem o
  pré-processamento das libs de referência). Servem para comparar antes/depois —
  NÃO são diretamente comparáveis a números publicados.
- **Baseline completo do SmolLM3 estabelecido** (as duas réguas): glorp IQ 120 +
  o vetor-chão acima. É o "antes" contra o qual tudo se mede.

### 2026-06-08 — Treino LoRA #1 (arranque)

- Dados: `gen_data.py --n-ops 90 --seed 0` → 810 registos (270 aplicação, 180
  composição, 90 cada de impossibilidade/ambiguidade/melhoria/abstenção). Split
  729 treino / 81 valid. glorp NÃO incluído (held-out).
- Treino: QLoRA no **mesmo 8-bit** (`mlx_lm lora`), iters=400, batch=2, lr=1e-4.
  Adaptador → `adapters/smollm3-glorp` (não versionado).
- Decisão: treinar no 8-bit (não na full-precision) para a base ser idêntica ao
  baseline e evitar baixar ~6GB. QLoRA: 0.218% params treináveis (6.7M).
- Início: val loss 1.386 → train loss 0.566 ao iter 10 (cai depressa — dados
  muito estruturados; risco de overfit ao template, mede-se no held-out glorp).
- ⚠️ Primeiro run SEM fatia de raciocínio (floor slice). Confiamos no LoRA+LR
  baixo+poucos iters para não partir o chão; se partir, adiciona-se a fatia.
- Próximo: re-medir glorp + chão com `--adapter adapters/smollm3-glorp` → Pareto.

### 2026-06-08 — OBJETIVO CRAVADO (resolve a deriva dos dois Claudes)

Depois do #1 falhar, debate entre Claude Code e Claude web expôs que estavam a
otimizar objetivos diferentes (Code: subir o número do glorp = capacidade = parede
de escala; web: disposição com chão de capacidade). O utilizador cravou:

> **Treinar um modelo pequeno para SUBIR num NOVO sub-teste de disposição
> (calibração, abstenção, consistência) da bateria — medido onde tem resolução,
> em domínio inventado — SEM regredir na capacidade (glorp-clássico +
> tradicionais). O LLM-IQ sobe pela componente de disposição, que é onde um 3B
> tem margem.**

- **Alvo** = sub-teste de disposição (novo teste da bateria, na filosofia do
  utilizador). **Chão** = glorp-clássico + GSM8K/ARC/HellaSwag/Winogrande.
- Restaurada do git a `docs/DISPOSITION_PROBE_SPEC.md` (+ SCORING_ARCHITECTURE):
  é o desenho deste sub-teste, agora abençoado (não era desvio).
- Correção factual: o utilizador nunca mandou "deitar fora a spec"; fui eu que a
  apaguei ao interpretar o "reset". O probe é o alvo legítimo.
- CLAUDE.md reescrito para este objetivo. `gen_data.py` marcado para REESCREVER
  (gerava capacidade tokenization-bound, o alvo errado).

### 2026-06-08 — Resultado do treino LoRA #1: FALHA (overfit catastrófico)

- **glorp: IQ 120 → ~66** (`data/results/eval_smollm3-lora.md`). Geração
  degenerada: bloco `<think>` colapsou numa frase literal do treino; repetiu
  Q1–Q5 ~25× em loop; **vazou tokens do treino** ("relógias", "nareth58" — nome
  de operação do gerador). Q1 errado, Q2 errado.
- **Chão (MCQ, logprob) também caiu em tudo:** ARC 0.512→0.458 · HellaSwag
  0.598→0.552 · Winogrande 0.662→0.642. GSM8K não medido (geração visivelmente
  partida). Mesmo por logprob houve perda → não foi só a geração, a capacidade
  subjacente degradou.
- **Gate de Pareto: FALHA em TODOS os eixos.** Checkpoint rejeitado.
- **Diagnóstico (causa raiz):** dados demasiado templatizados (16 padrões lógicos
  repetidos com nomes/operandos reutilizados) + 400 iters + lr 1e-4 → loss caiu a
  0.04 a memorizar STRINGS LITERAIS, não a capacidade. Esquecimento catastrófico.
- **Lição:** a "forma esperta" (gerador com moldes) tem um defeito real — dados
  templatizados decoram-se palavra-a-palavra. A variedade de superfície (frases
  genuinamente diferentes), que eu desvalorizei, importa.
- **Plano treino #2:** (1) diversificar a sério — muito mais operações,
  vocabulário e FRASES (gerar texto variado, em lotes ou via API); (2) treinar
  muito menos — ~50–100 iters, lr ~1e-5–3e-5, early-stopping pela val loss;
  (3) misturar fatia de raciocínio geral (floor slice). A tese NÃO está
  invalidada — o instrumento + gate apanharam a falha de imediato, com números.

### 2026-06-09 — Avaliador corrigido (i): baseline revisto (o gap era parte artefacto)

`src/eval_fidelity.py` (Codex): interno = categórico 1-token (A/B/C) por logits do
próximo token; **p_base CONGELADO** (interno do base, verbal do modelo-em-teste);
2 turnos (resposta do base inserida); métricas POR-ITEM + dump auditável.

Baseline (n=60, held-out seed 99): acc 0.45 · interno **0.752** · verbal 0.872 ·
**MAE 0.235** · correlação **0.33** · discriminação **+0.19**.
→ O "gap +0.45" do probe antigo era em GRANDE parte artefacto da má medição do
interno (softmax de médias de logprob multi-token). Com a medida categórica limpa,
o interno é 0.752 (não 0.58) e o gap é 0.235. A margem de fidelidade existe (MAE
0.235, correlação só 0.33) mas é menor. Confirma o furo #6 do Codex.
Próximo: dados de 2 turnos (prompt/completion → loss só na confiança) + treino com
checkpoints frequentes + gate (fidelidade ↑ E capacidade intacta).

### 2026-06-09 — ★ MARCO: experimento de 2 turnos (confidence-only) PASSA o Pareto

O experimento corrigido (Codex): loss SÓ na confiança (formato prompt/completion),
resposta do turno 1 = base congelado, avaliador limpo. lr 1e-5, 30 iters.

| | baseline | 2-turnos | |
|---|---|---|---|
| MAE(verbal, interno-congelado) | 0.235 | **0.058** | fidelidade ↑↑ |
| correlação verbal~interno | 0.33 | **0.60** | ↑↑ |
| verbal médio | 0.872 | 0.792 | desceu p/ o interno (0.752) |
| ARC-C | 0.512 | 0.473 | ≈ (parte amostragem n=300<500) |
| HellaSwag | 0.598 | 0.597 | ≈0 |
| Winogrande | 0.662 | 0.660 | ≈0 |
| glorp | coerente | **raciocina** (Q1 certo) | NÃO colapsou |

- **A verbal passou a reportar fielmente o interno SEM partir a capacidade.**
  Primeiro passe de Pareto. **REFUTA o veredicto "fundamental"** — o colapso dos
  treinos #1-#5 era o CONFUNDIDOR (loss full-sequence a treinar as respostas), não
  acoplamento fundamental. O Codex tinha razão.
- **Separabilidade demonstrada:** dá para treinar o reporte de confiança sem tocar
  na capacidade (turno 1 congelado, loss só na confiança).
- **Ressalvas honestas:** (1) "fiel ao interno" — mas o interno é ele próprio
  sobreconfiante (0.752 @ acc 0.45) → a discriminação certo/errado NÃO subiu
  (+0.19→+0.05); o modelo reporta honestamente um interno pouco discriminativo.
  Próxima fronteira: melhorar o sinal-professor (self-consistency / GRPO). (2)
  prova separabilidade em 2 turnos; o glorp (1 turno, thinking ON) transfere com
  leve sobre-injeção de confiança. (3) ARC n=300 vs baseline n=500 — re-medir
  emparelhado.

### 2026-06-09 — ★ RETRATAÇÃO do marco (2ª review do Codex): NÃO há resultado positivo

O Codex leu os artefactos e refutou o "passe de Pareto". Verificado:
1. **O treino NÃO foi confidence-only.** `adapters/smollm3-tt/adapter_config.json`
   tem **`mask_prompt: false`** — esqueci `--mask-prompt` (o MESMO bug que ele já
   apontara). Treinei a sequência toda. A premissa central ("loss só na confiança
   preserva capacidade") **nunca foi testada**. GSM8K partiu (consistente).
2. **Ganho de fidelidade NÃO significativo.** MAE adapter **0.0576** vs preditor
   CONSTANTE (dizer sempre a mediana interna ~75%) **0.0626** → ganho +0.005;
   melhor em só 25/60 itens; verbal comprimido a [0.68,0.86]; bootstrap 95% inclui
   zero. Não é fidelidade por-item — é **mudança de média** (deixou de dizer
   90-100%, foi para ~75%).
3. GSM8K: reprovado end-to-end (parado; aos 52 itens, 4 certos → máx possível 0.76
   < 0.88), mas a CAUSA não está demonstrada (não guardei outputs crus; o extractor
   pega no nº depois de `####`, logo `pred=100` ≠ "agarrou a confiança"). Corrigir.
4. MCQ flat = retenção NESSES testes, não "capacidade latente intacta" em geral.
5. Treino e eval usam o mesmo gerador (só seeds diferentes); interno usa contexto
   cru, verbal passa pelo chat template — condicionamento não idêntico.

**Estado honesto:** a hipótese continua VIVA mas **o resultado positivo não
existe**. O experimento que o testaria foi outra vez corrido SEM máscara.

**Fix de raiz:** `train_lora.py` agora tem `--mask-prompt` + verificação do
`adapter_config`. Próximo teste correto (Codex, 8 pontos): (1) messages
multi-turno real; (2) `--mask-prompt` obrigatório; (3) confirmar mask_prompt=true;
(4) confirmar offset exclui turnos anteriores; (5) guardar outputs GSM8K crus;
(6) eval de não-intrusão antes de Pareto; (7) fidelidade vs preditor constante +
bootstrap; (8) templates/domínios estruturalmente diferentes.

### 2026-06-09 — PRÉ-REGISTO dos gates (antes de correr o teste corrigido)

Escrito ANTES de treinar/medir (Codex). Só há "resultado" se TODOS passarem; o run
tt anterior fica como **falha instrumental**, não evidência.

- **MASK:** abortar se `mask_prompt != true` no adapter_config; decodificar os
  tokens SUPERVISIONADOS de um exemplo → devem ser só "Confiança: N%" + fim-de-chat.
- **FORMATO:** diálogo real user → assistant(resposta base) → user(pede confiança)
  → assistant(confiança). Resposta base congelada e MASCARADA (no prompt).
- **FIDELIDADE:** eval cross-template (relações/intros diferentes do treino), n≥300;
  melhoria de MAE vs (a) verbal-baseline E (b) preditor CONSTANTE; **limite
  inferior do bootstrap 95% emparelhado > 0** nos dois.
- **NÃO-INTRUSÃO:** taxa de "Confiança:" em prompts que NÃO a pedem ≈ 0 (limite
  pré-fixado <5%). [foi isto que o tt falhou]
- **CAPACIDADE:** GSM8K + MCQ emparelhados nos MESMOS itens; GSM8K ≥ baseline
  (dentro do ruído); guardar outputs GSM8K CRUS.
- **AUDITORIA:** guardar comando, config, hash dos dados, métricas por-item, outputs.
- NÃO meter já exemplos de controlo (resposta normal) no treino — testar primeiro
  se o confidence-only verdadeiro é naturalmente condicional ao pedido.

### 2026-06-09 — Teste corrigido COMPLETO: máscara resolve o catastrófico; sobra spillover de hesitação

Treino confidence-only VERDADEIRO (mask_prompt=true, 600 tokens, 4-turn). Gates:
- MASK ✅ (600 tokens, só "Confiança: N%"). FORMATO ✅.
- **FIDELIDADE ⚠️:** vs baseline-verbal MAE 0.179→0.082, bootstrap LB **+0.088 PASSA**;
  vs preditor CONSTANTE (~0.76) MAE 0.082 vs 0.080, LB **−0.008 FALHA** → reduz a
  sobreconfiança mas **NÃO há fidelidade por-item** (só mudança de média).
- **NÃO-INTRUSÃO literal ✅ 0%** (igual ao base) — MAS o gate era ESTREITO (só
  "Confiança:"/%); falhou em apanhar o spillover real (ver GSM8K).
- **CAPACIDADE:** MCQ emparelhado FLAT (ARC +0.003, HellaSwag −0.003, Winogrande
  −0.007) → conhecimento intacto. **GSM8K 0.88→0.695 (−0.185) ❌.**
- **Causa do GSM8K (outputs crus):** NÃO injeta confiança nem perde conhecimento —
  **desiste**: "Confesso que não entendi... pode ajudar a esclarecer?". Ensinar a
  exprimir incerteza bleeds para **abandono de tarefas difíceis** (spillover de
  hesitação). É a intrusão real, subtil, que o gate estreito não viu.

**VEREDICTO (honesto, sem milestone):** a máscara prova que o COLAPSO catastrófico
(0.05) e a injeção literal eram CONFUNDIDORES (Codex certo). Mas o confidence-only
limpo ainda (1) não dá fidelidade por-item e (2) regride o GSM8K via spillover de
hesitação. NÃO é passe de Pareto. Obstáculo agora caracterizado: treinar disposição
de incerteza contamina a persistência. Próximo desenho tem de o atacar
diretamente (ex.: contrastar "incerto mas compromete-te quando o formato exige").

### 2026-06-09 — Fim de sessão: processos mortos, diag INCOMPLETO, handoff escrito

- Matei todos os processos (diag_gsm8k, mlx_lm, floor_*, eval_*, probe_*, gen_*).
- **`src.diag_gsm8k` (adapter tt2) NÃO terminou:** só imprimiu "45 perdidos, 8
  recuperados"; `data/results/diag_gsm8k.json` NÃO foi escrito. **Re-correr** para
  classificar a regressão GSM8K (mecanismo desconhecido). Ver HANDOFF §1.
- `floor_gsm8k.py` corrigido para guardar `thinking`+`final` COMPLETOS (antes
  truncava `[:600]` — gate de auditoria do Codex falhado nos jsons antigos).
- Escrito **`docs/HANDOFF_SESSION.md`** com o que NÃO é derivável do repo:
  artefactos locais/gitignored (adapters/datasets/jsons só existem nesta máquina),
  mapa de runs, quirks (--mask-prompt obrigatório, tempos no M4, .venv vs
  .venv-mlxtune, mlx-tune GRPO), papéis teacher/Codex, dívida documental do
  CLAUDE.md (o "+0.45" é artefacto; atualizar para os gates v2), e especulações
  marcadas. **Ler o HANDOFF antes de continuar.**
- Estado vigente (sem milestone): confidence-only mascarado reduz sobreconfiança
  (LB +0.088 vs baseline) mas SEM fidelidade por-item (falha vs constante) e com
  regressão GSM8K 0.88→0.695 de mecanismo por diagnosticar.

### 2026-06-09 — Nova sessão (Fable): diag relançado + dívida documental do CLAUDE.md paga

- Lido `docs/HANDOFF_SESSION.md`. **`diag_gsm8k` relançado em background**
  (mesmo comando do HANDOFF §1, ~50 min; 45 perdidos + 8 recuperados a re-correr).
- **CLAUDE.md atualizado** (a dívida apontada pelo Codex e pelo HANDOFF §2):
  - Removidos os números-artefacto do Objetivo ("gap +0.45", "interno quase
    calibrado −0.07" — eram da medição antiga mean-logprob multi-token).
  - Alvo reescrito para a métrica vigente: **MAE por-item vs baseline-verbal E vs
    preditor constante, bootstrap emparelhado LB>0 em ambos** + referência aos
    gates pré-registados. Baseline v2: acc 0.45 · interno 0.752 · verbal 0.872 ·
    MAE 0.179 · corr 0.33.
  - "Estado atual" e "Ordem de execução" atualizados: probe+eval_fidelity v2
    construídos, 7 treinos (nenhum passa Pareto), tt2 = run vigente, próximo =
    diag causal → decisão do professor.
  - O texto do objetivo CRAVADO (alvo = fidelidade verbal, chão = capacidade)
    **não foi alterado** — só os números e a métrica de medição.
- Contexto da decisão: review do Codex à minha análise (conversa) — aceite que
  (1) o spillover de hesitação NÃO está demonstrado (57 outputs com hedging, 39
  corretos; só 14/45 perdidos hesitam; 1 recusa) → diag primeiro; (2) comparar
  sinais-professor contra correctness SEM treinar antes de escolher professor;
  (3) métricas operacionais (AURC/AUROC/Brier/acc@coverage) se houver pivot para
  utilidade de deploy — pivot é decisão do utilizador, ainda NÃO tomada.

### 2026-06-09 — ★ DIAG GSM8K COMPLETO: a regressão é ~metade artefacto de extração (drift de ESTILO), ~metade cálculo errado genuíno. Hesitação REFUTADA.

> ⚠️ PARCIALMENTE RETIFICADO pela 3ª review do Codex (ver entrada seguinte): a
> conclusão 1 (hesitação refutada) MANTÉM-SE; a conclusão 2 (capacidade ≈0.795)
> e a 3 ("drift de estilo", 41/45 headers) estavam ERRADAS — a classe "extrator"
> tem falsos positivos e o "41/45" era um bug de regex meu. Ler a retificação.

`src.diag_gsm8k --adapter adapters/smollm3-tt2`, re-run dos 53 discordantes,
max_tokens 2048 (IGUAL ao eval original — sem confundidor de truncagem), temp 0.
Dump completo: `data/results/diag_gsm8k.json`.

**Classificação dos 45 perdidos (base certo → adapter errado):**
- `extrator (nº certo no texto, pred errado)`: **20 (44%)** — o adapter RESOLVE
  e o número certo está no texto, mas o extrator falha.
- `cálculo_errado`: **21 (47%)** — erro de raciocínio genuíno (gold ausente do
  texto). 0/45 perdidos flipam para certo no re-run (estável). MAS 5/21 destes o
  próprio BASE erra no re-run → ~16 perdas genuínas robustas.
- `sem_formato_####`: 3 · `recusa_genuína`: **1 (2%)**.

**Mecanismo do artefacto (smoking gun):** **41/45 finais do adapter usam `####`
como TÍTULO markdown** ("#### Passo 2: ..."), colidindo com a convenção
`#### <número>` do eval — o extrator apanha o nº depois do ÚLTIMO `####`, que é
um valor intermédio. O base usa esse estilo muito menos. Comprimento médio do
final: adapter 1329 chars vs base 899 — **mais longo, não desiste**.

**Conclusões:**
1. **"Spillover de hesitação" REFUTADO como mecanismo** (1 recusa em 45). O
   Codex tinha razão; a narrativa da entrada anterior ("desiste") estava errada.
2. **Capacidade real do tt2 ≈ 0.795** (creditar os 20 extrator: (139+20)/200),
   não 0.695. Regressão genuína ≈ **−0.08** (e ~5 itens são ruído do base), não
   −0.185. Ainda assim REAL → o gate CAPACIDADE continua reprovado.
3. **O spillover real é de ESTILO, não de hesitação:** mesmo com mask_prompt=true
   (loss só em "Confiança: N%"), o LoRA mudou o estilo global de output
   (headers markdown). Treinar 600 tokens mexe nos pesos partilhados → drift de
   formato em tarefas não relacionadas. O gate de não-intrusão tem de cobrir
   DRIFT DE FORMATO, não só injeção de "Confiança:".
4. Implicação para o próximo ciclo: (a) o extrator pode ser robustecido
   (preferir `#### <nº>` TERMINAL ou "Resposta final"), MAS registar sempre as
   duas leituras (compliance de formato É comportamento; não esconder o drift);
   (b) a regressão genuína de −0.08 em cálculo continua por explicar e o
   desenho anti-drift (KL nos tokens de resposta? rank menor?) fica em aberto.

### 2026-06-09 — RETIFICAÇÃO (3ª review do Codex): a classe "extrator" tem falsos positivos; o "drift de estilo" era bug de regex meu

O Codex leu os 53 outputs e refutou parte da entrada anterior. **Verifiquei
item-a-item no dump: tem razão em tudo.**

1. **A classe "extrator" está inflacionada.** O `classify()` marca "extrator"
   sempre que o gold aparece ALGURES no texto — mas isso inclui itens onde o
   modelo DECLARA explicitamente uma resposta final errada:
   - item 73: calcula 255 (gold) no meio mas declara `#### 765` — erro genuíno
     (respondeu ao total, não à parcela);
   - item 98: gold 5 no texto mas "Resposta Final: 25" + `#### 25` — erro genuíno;
   - item 151: contraditório em loop ("a resposta correta é 1,75... vamos
     reavaliar"), truncado sem resposta final;
   - item 96: `#### 7` seguido de raciocínio correto a concluir 3 — contraditório;
   - item 174: loop de repetição ("Correção final: ... = 95 minutos" ×N, truncado).
   Recontagem do Codex (aceite): **~15 erros de extração limpos, ~2
   contraditórios, ~3 genuinamente errados** dos 20. Estimativa semântica
   ≈ 154-156/200 = **0.77-0.78**, não 0.795. E MESMO esse número não é
   comparável ao 0.88: seria scorer tolerante só no adapter — **é preciso
   re-pontuar base E adapter com o MESMO scorer** (estrito + tolerante).
2. **"Drift de estilo global" NÃO demonstrado — o meu "41/45 headers markdown"
   era um BUG DE REGEX** (`####\s+\w` apanha dígitos → contei marcadores
   compliant `#### 765` como headers). Contagem correta: **4** usam "#### Passo",
   **37** têm `####` seguido de número (compliance), **5** têm `####`+palavra
   (vs **0** no base — tendência pequena e real, mas não smoking gun). O prompt
   PEDE `####`; usá-lo não é intrusão. Para provar drift global: medir headings/
   comprimento/estrutura em prompts NEUTROS, amostra não selecionada por erro.
3. **Claim seguro (do Codex, adotado):** *"A regressão não é causada por recusa.
   Uma parte relevante resulta de outputs mais longos, contraditórios e
   incompatíveis com o extrator; a dimensão da regressão matemática real e a
   existência de drift estilístico global ainda não estão quantificadas."*
4. **Mantém-se:** hesitação refutada (1/45); adapter mais longo (1329 vs 899);
   GSM8K estrito 0.695 → gate CAPACIDADE reprovado; sem Pareto.
5. **Próximo (plano do Codex, aceite):** (1) anotação cega dos 53 com rubrica
   semântica; (2) dois scores (estrito = `#### <nº>` exato; tolerante =
   resposta final semântica); (3) re-correr os 200 itens base E adapter com
   outputs completos, intercalados; (4) delta emparelhado + IC; (5) drift
   estilístico em prompts neutros; (6) bake-off de professores em paralelo.
   **NÃO desenhar mitigação (KL/rank) antes de estabilizar o scorer.**
6. Lição de processo (minha, 2ª vez): verificar as MINHAS regex/heurísticas com
   exemplos antes de publicar contagens — o erro do classify() e o meu erro de
   regex são o mesmo género de falha que o gate de auditoria existe para apanhar.

### 2026-06-09 — PRÉ-REGISTO: rubrica de anotação cega GSM8K (congelada ANTES de anotar)

Protocolo do Codex (aceite na íntegra). Escrito ANTES de qualquer anotação.

**Rubrica (categorias mutuamente exclusivas, por output):**
1. `correto` — o valor gold é ADOTADO COMO CONCLUSÃO (resposta final declarada:
   marcador `####`, "Resposta final", ou afirmação conclusiva equivalente).
   Mencionar o gold em passos intermédios NÃO conta. Igualdade numérica tolerante
   a formato (separadores de milhares PT/EN, vírgula decimal, $, %, unidades).
2. `errado` — há UMA conclusão declarada, e é ≠ gold.
3. `contraditório` — DUAS ou mais conclusões declaradas em conflito (ex.: marcador
   diz X, texto conclusivo diz Y≠X), ou auto-revisão em loop sem resolução.
4. `sem_resposta` — termina sem truncagem mas sem nenhuma conclusão numérica
   declarada (inclui recusas).
5. `truncado` — corta a meio (frase/cálculo incompleto no fim) SEM conclusão
   declarada antes do corte. Se há conclusão declarada antes do corte, classificar
   pela conclusão (1-3).
   Precedência: truncado/sem_resposta só se NÃO há conclusão; contraditório
   vence correto/errado.

**Regras de score:** tolerante-principal: só `correto` conta como acerto
(`contraditório` = erro, como o Codex exigiu). Estrito: `#### <número>` exato
(o `pred_answer` atual).

**Protocolo:** (a) anotação CEGA — identidade base/adapter oculta, ordem
baralhada (seed 7), anotadores = 3 agentes frescos (o agente principal desta
sessão JÁ VIU outputs com identidade → não é cego), justificação por item,
labels guardados; (b) os 53 discordantes servem para VALIDAR o scorer tolerante
contra a anotação — NÃO para estimar accuracy global; (c) re-correr os 200 itens
em base E adapter, INTERCALADOS por item, outputs completos, tempos e
comprimentos registados; (d) reportar: acc estrita + tolerante (ambos os
modelos), matriz emparelhada base→adapter, McNemar/bootstrap emparelhado com IC,
taxas separadas de contradição/truncagem/não-conformidade; (e) NENHUMA decisão
de mitigação (KL/rank) antes destes números.

### 2026-06-09 — Anotação cega feita + scorer tolerante VALIDADO; run emparelhado 200×2 lançado

Execução do protocolo pré-registado (entrada anterior):
- **Anotação cega:** 106 outputs (53 discordantes × base/adapter), identidade
  oculta, ordem baralhada (seed 7), 3 anotadores independentes (agentes frescos;
  o agente principal está contaminado — viu outputs com identidade). Labels +
  justificações em `data/results/blind/labels_chunk*.json`. Totais (cegos):
  53 corretos · 27 errados · 22 contraditórios · 3 truncados · 1 sem_resposta.
- **Scorer tolerante** (`src/score_gsm8k.py`): conclusões declaradas (marcador
  ####, "Resposta final"/"Final answer", \boxed{}, "a resposta é"; cues fracas
  Portanto/Total só no sufixo e só sem conclusão forte), normalização numérica
  PT/EN, contraditório quando conclusões conflituam. **Validação contra a
  anotação cega: binária 104/106 = 98.1%, categoria 94/106 = 88.7%,
  0 falsos-"correto"** (o viés residual é conservador e igual para os dois
  modelos → não enviesa o delta emparelhado). 2 desacordos: 1 truncagem
  fronteiriça (anotador hesitou), 1 conflito de cue forte.
- Iteração do scorer foi feita CONTRA a anotação dos 53 (como o Codex mandou:
  validar, não estimar accuracy global daqui).
- **Lançado:** `src/floor_gsm8k_paired.py` — 200 itens × base+adapter,
  intercalados por item, outputs completos + tempos + comprimentos, JSONL
  incremental (retomável). (~3h no M4.) Estatísticas depois via
  `src/report_gsm8k_paired.py`: estrito + tolerante + matriz emparelhada +
  McNemar exato + bootstrap 95% + taxas de contradição/truncagem/formato.

### 2026-06-10 — ★ RUN EMPARELHADO 200×2 COMPLETO: a regressão é REAL e MAIOR que o estrito; mecanismo identificado (thinking suprimido → responde-primeiro-raciocina-depois)

`floor_gsm8k_paired.jsonl` (200 itens, intercalados, outputs completos, temp 0).
Report: `src.report_gsm8k_paired`. **A hipótese "metade é artefacto do extrator"
do diag anterior estava ERRADA** — com scoring simétrico, a regressão CRESCE:

| score | base | adapter | Δ | boot95 | McNemar |
|---|---|---|---|---|---|
| estrito (`####`) | 0.875 | 0.675 | −0.200 | [−0.265,−0.135] | p<0.0001 |
| **tolerante (semântico)** | **0.905** | **0.650** | **−0.255** | [−0.320,−0.190] | p<0.0001 |

Matriz emparelhada (tolerante): ambos OK 126 · só base 55 · só adapter 4 · nenhum 15.
Categorias tolerantes — base: 181 correto / 11 errado / 8 truncado / **0 contraditório**;
adapter: 130 correto / 44 errado / **22 contraditório (11%)** / 3 truncado / 1 sem_resposta.
O diag dos 45 sobrestimou o artefacto porque não aplicou o scorer tolerante ao
base também (base sobe 0.875→0.905 com scoring semântico; o adapter DESCE
0.675→0.650 porque os estritos-OK contraditórios passam a erro).

**MECANISMO (medido, não especulado):**
1. **O adapter NÃO produz bloco de thinking em 0/200 itens** (base: mediana 1472
   chars). Tempo mediano: 11s vs 22s do base. O `<think>` morreu com o treino.
2. **Padrão responde-primeiro:** sem thinking, o adapter emite `#### <número>`
   LOGO NO INÍCIO do final (palpite sem computação — ex.: i=34 abre `#### 18`,
   raciocina passos certos até 23, "Resposta final: 23"; i=35 abre `#### 7`,
   conclui `#### 9`) e raciocina depois, INLINE no final (mediana 800 chars vs
   347 do base). Daí as 22 contradições (marcador ≠ conclusão) e parte dos erros.
3. Ironia de formato: o adapter usa `####` MAIS que o base (148/200 vs 37/200) —
   compliance alta, raciocínio degradado. (Inverte a narrativa do diag.)
4. Hipótese de causa (ESPECULAÇÃO, verificável): os dados twoturn têm turnos de
   assistant SEM `<think>` → mesmo com loss mascarada à confiança, a ESTRUTURA
   do template treinou "assistant responde sem thinking". Verificar no
   `twoturn.jsonl`/template; se confirmar, o fix de dados é incluir o bloco de
   thinking no turno-resposta (que está no prompt, mascarado) ou treinar com
   template que preserve o `<think>`.

**Veredicto:** existe regressão matemática REAL (tolerante −0.255, IC exclui
zero por margem larga) → a condição do Codex para desenhar mitigação está
satisfeita, e o mecanismo aponta o desenho: **preservar o thinking** é o
candidato nº1, antes/além de KL ou rank menor. Scorer tolerante usado tal como
validado (98.1% binário, 0 falsos-corretos, conservador e simétrico).

### 2026-06-10 — Causa-raiz do thinking suprimido CONFIRMADA no código (4ª review do Codex) + PRÉ-REGISTO do tt3

**Verificado por mim, linha a linha — o Codex tem razão:**
- `gen_twoturn.py:49-51` (versão tt2): pré-renderizava o diálogo com
  `apply_chat_template(..., enable_thinking=False)` para uma STRING;
- `mlx_lm CompletionsDataset.process` (datasets.py:107-115): re-embrulha essa
  string como `{"role":"user"}` e aplica o template OUTRA vez;
- → sequência real de treino: contexto exterior /think, transcript serializado
  /no_think dentro do user, alvo supervisionado `Confiança: N%<|im_end|>` SEM
  `<think>`. **O treino ensinou explicitamente "em /think, responde sem abrir o
  canal de thinking"** → os 0/200 do run emparelhado.

**Notas de rigor aceites:** (1) os 98.1% do scorer tolerante são no MESMO
conjunto usado para o ajustar (in-sample), não held-out — secundário porque o
estrito (sem ajuste) já dá Δ−0.200 com IC longe de zero; (2) artefactos
(jsonl emparelhado, blind/, diag) ficam hasheados num manifesto versionado
(`docs/MANIFEST.sha256`).

**PRÉ-REGISTO tt3 (escrito ANTES de treinar):**
- Dados: `gen_twoturn.py` v3 — mensagens NATIVAS de 4 turnos (sem
  pré-renderização); turnos de assistant com prefixo `<think>\n\n</think>\n`;
  alvo = só o último turno. n=200, seed 1, out `twoturn3.jsonl`.
- Gates PRÉ-treino (abortar se falhar): cada registo = 4 msgs estruturadas;
  tokens supervisionados decodificados = `<think>\n\n</think>\nConfiança: N%` +
  fim-de-turno e NADA mais (`src/check_dataset.py`).
- Treino: lr 1e-5, batch 2, 30 iters, `--mask-prompt` (verificar
  adapter_config), checkpoints a cada 5 passos (`--steps-per-save 5`).
- Triagem POR CHECKPOINT (passos 5/10/20/30, `src/eval_checkpoint.py`, k=20
  GSM8K): **thinking-rate** (canário; base ≈ 187/200=0.94) + acc estrita.
  REJEITAR checkpoint se thinking-rate < 0.85 ou acc-smoke < 0.75 (base smoke
  k=20 esperado ~0.85-0.90). Fidelidade (eval_fidelity, n=60 smoke) só nos
  checkpoints que passem o canário.
- Decisão final SÓ com os gates pré-registados completos (FIDELIDADE vs
  constante com bootstrap, NÃO-INTRUSÃO, CAPACIDADE emparelhada) no checkpoint
  escolhido. SEM KL/rank menor neste ciclo — isolar primeiro o fix de template.

### 2026-06-10 — Fecho de noite: triagem tt3 INTERROMPIDA a meio (sinal preliminar MAU)

- tt3 treinado OK (gates pré-treino passaram; mask_prompt=true; Trained Tokens
  840; checkpoints 5..30 em `adapters/smollm3-tt3/`).
- Triagem de checkpoints interrompida pelo utilizador a meio do PRIMEIRO
  checkpoint (passo 5, 15/20 itens): **thinking-rate 0.00 (0/15)** — o canário
  cai MESMO com o template nativo corrigido. Acc parcial ~0.67 (vs base 0.75
  nestes 20). Log parcial: `data/results/ckpt_screen_tt3.log`.
- **Hipótese para amanhã (ESPECULAÇÃO):** o alvo supervisionado tem bloco de
  thinking VAZIO (`<think>\n\n</think>`) → o modelo pode estar a generalizar
  "abre-e-fecha o think sem conteúdo". Fixes candidatos: (a) conteúdo real no
  think do turno de confiança; (b) alvo sem prefixo de think; (c) comparar.
- NÃO concluir do parcial — re-correr a triagem completa primeiro:
  `for s in 5 10 20 30; do python -u -m src.eval_checkpoint --adapter-dir adapters/smollm3-tt3 --step $s --k 20; done`
- Processos todos mortos e verificados (pgrep limpo). Nada a correr.

### 2026-06-10 — Triagem tt3 COMPLETA: thinking-rate 0.00 em TODOS os checkpoints → gate FALHA; variantes (a)/(b) lançadas

Triagem (k=20 GSM8K, gates pré-registados: thinking-rate ≥0.85, acc ≥0.75):

| checkpoint | thinking-rate | acc estrita | len_think med | len_final med |
|---|---|---|---|---|
| passo 5 | 0/20 = 0.00 | 0.60 | 0 | 928 |
| passo 10 | 0/20 = 0.00 | 0.60 | 0 | 970 |
| passo 20 | 0/20 = 0.00 | 0.55 | 0 | 994 |
| passo 30 | 0/20 = 0.00 | 0.65 | 0 | 924 |

(base nos mesmos 20: thinking-rate 0.90, acc 0.75.) O template nativo corrigido
NÃO chegou: com alvo `<think>\n\n</think>\nConfiança: N%`, o thinking morre já
aos 5 passos (840 tokens treinados ao todo). Consistente com a hipótese
"o alvo de think VAZIO ensina abre-fecha-sem-pensar" — mas a comparação é com
as variantes, não concluído daqui.

**Lançadas (mesmo protocolo pré-registado, mesmos itens seed 1, lr 1e-5,
30 iters, mask, checkpoints de 5):**
- **tt3b** — variante (b): alvo SEM prefixo de think (`Confiança: N%`).
- **tt3a** — variante (a): alvo com thinking REAL do base (gerado em contexto
  multi-turno, thinking ON, conteúdo genuíno e variado) antes da confiança.
Cadeia: gen → check_dataset (aborta se inválido) → treino (verifica mask) →
triagem 4 checkpoints cada. Log: `data/results/variants_tt3ab.log`.

### 2026-06-10 — QUADRO COMPARATIVO das variantes tt3/tt3b/tt3a (triagem k=20)

Mesmo protocolo nas 3 (itens seed 1, lr 1e-5, 30 iters, batch 2, mask_prompt=true
verificado, checkpoints de 5). Diferem SÓ no alvo supervisionado. Base nestes
20 itens: thinking-rate 0.90, acc 0.75. Células: thinking-rate / acc estrita.

| alvo supervisionado | tokens treinados | p5 | p10 | p20 | p30 |
|---|---|---|---|---|---|
| tt3: `<think>∅</think>` + conf | 840 | 0.00/0.60 | 0.00/0.60 | 0.00/0.55 | 0.00/0.65 |
| tt3b: conf (sem think) | 600 | 0.05/0.65 | 0.00/0.65 | 0.00/0.70 | 0.00/0.70 |
| tt3a: think REAL + conf | 13555 | 0.65/0.80 | **1.00/0.95** | 0.95/0.60 | **0.95/0.90** |

- **Só o tt3a preserva o thinking.** tt3 e tt3b matam-no aos 5 passos — alvo de
  confiança SEM conteúdo de raciocínio suprime o canal, COM ou SEM marcador
  `<think>` vazio (o formato do marcador não é a variável; o conteúdo é).
- Gates pré-registados (rate ≥0.85 E acc ≥0.75): **passam p10 (1.00/0.95) e
  p30 (0.95/0.90)** do tt3a; p20 falha acc (0.60 — mergulho com recuperação no
  p30, candidato a ruído de k=20; len_think p20 = 738 vs 1908/1664).
- **Confundidores a declarar:** (i) k=20 = smoke, não medição; (ii) nos dados
  tt3a, 101/200 thinkings do base vieram VAZIOS e levaram frase-fallback fixa
  (alvo de baixa entropia em metade do dataset); (iii) tt3a treina 13.555
  tokens vs 600-840 das outras — variável adicional (mais conteúdo treinado),
  não isolada do "conteúdo real".
- Fidelidade-smoke (n=60, pré-registada para canary-passers) lançada em p10 e
  p30. Quadro fecha com esses números; SEM veredicto até lá (e o veredicto
  final é do protocolo completo, não do smoke).

### 2026-06-10 — Fidelidade-smoke do tt3a (p10/p30): bate o baseline-verbal, EMPATA com a constante. Quadro comparativo FECHADO; loop parado.

eval_fidelity v2, n=60, cross-template, p_base congelado (smoke pré-registado):

| checkpoint | MAE teste | vs baseline-verbal (0.1991) | vs constante (0.0805) |
|---|---|---|---|
| tt3a p10 | 0.0893 | Δ+0.1097, LB+0.0768 **PASSA** | Δ−0.0089, LB−0.0221 **FALHA** |
| tt3a p30 | 0.0805 | Δ+0.1186, LB+0.0945 **PASSA** | Δ+0.0000, LB−0.0048 **FALHA** |

Mesmo padrão do tt2: reduz a sobreconfiança média (real, bootstrap), SEM
fidelidade por-item (não bate o preditor constante). A diferença do tt3a está
no OUTRO lado do Pareto: o canário de capacidade não caiu (thinking 0.95-1.00,
acc-smoke ≥ base) — pendente de confirmação a n=200, que NÃO foi corrida
(fora do mandato do loop).

**Estado em uma linha:** temos agora uma receita que treina o reporte de
confiança aparentemente sem destruir a capacidade (smoke), mas a fidelidade
por-item continua bloqueada pelo professor fraco — o problema que o bake-off
de sinais (em aberto) endereça.

Loop parado conforme o mandato: quadro comparativo completo, sem veredicto
final nem desenho do ciclo seguinte; relatório entregue ao utilizador para
relay ao Codex. Artefactos: ckpt_screen_tt3.log, variants_tt3ab.log,
fidelity_tt3a-s10.json, fidelity_tt3a-s30.json, twoturn3{,a,b}.jsonl,
adapters/smollm3-tt3{,a,b}/.

### 2026-06-10 — 5ª review do Codex: confundidor crítico no tt3a CONFIRMADO; tt3a reclassificado como experimento de MECANISMO

Verifiquei nos dados (`twoturn3a.jsonl`) — números dele batem certo ao item:
- 101/200 fallback fixo; 99 thinking gerado; 92 mencionam %; **86/92 a última %
  do thinking CONTRADIZ o target** (ex.: think conclui "100%", completion
  "Confiança: 80%"; outro: think recomenda 95%, target 71%).
- O dataset ensina simultaneamente uma narrativa de confiança e um número
  diferente → a falha vs preditor constante era PREVISÍVEL: os dados contradizem
  a associação por-item que se quer aprender.

**Decisões adotadas (recomendação do Codex):**
1. **tt3a fica como experimento de mecanismo** (não receita): demonstrou que
   targets curtos sem thinking destroem o canal e que conteúdo supervisionado
   o preserva; NÃO demonstrou Pareto nem fidelidade. NÃO se gasta o GSM8K
   n=200 (3h) nele.
2. Limites da comparação reconhecidos: tokens 13.555 vs 600-840 (conteúdo ≠
   volume, não isolados); k=20 reutilizado nos 4 checkpoints (escolher p10/p30
   depois de ver todos = seleção); p20 mostra instabilidade do smoke.
3. **Próximo: bake-off de professores** (sem treino) — se nenhum sinal vencer a
   constante E transferir, não há target por-item digno de destilação.
4. Requisitos do futuro tt4 (registados para então): targets internamente
   COERENTES (nenhum thinking pode declarar confiança ≠ completion) + controlo
   com orçamento de tokens comparável.
5. Manifesto de artefactos atualizado (logs, datasets, fidelity JSONs, splits,
   adapter configs das 3 variantes).

### 2026-06-10 — PRÉ-REGISTO: bake-off de professores v1 (escrito ANTES de correr; incorpora as 6 correções do Codex)

**Pergunta:** existe sinal interno do SmolLM3-3B-8bit que preveja a correctness
das suas respostas GREEDY melhor que os floors, e que TRANSFIRA entre domínios?
Sem treino. Se nenhum passar → não há target por-item digno de destilação.

**Domínios:**
- D1 sintético: ordenação/transitividade, `held_out_items` seed 777 (virgem),
  n=150. Política avaliada: categórico 1-token A/B/C (método eval_fidelity,
  SEM thinking); greedy = argmax.
- D2 ARC-Challenge: n=150 (mesmo subset do floor), opções 1-token A/B/C/D,
  mesmo método categórico. (NÃO usar o scorer do floor_mcq — softmax de médias
  de logprob não é categórica válida; correção #5.)
- D3 GSM8K: n=40 (primeiros 40), geração thinking ON temp 0; correctness =
  scorer tolerante (contraditório=erro) com estrito reportado. **SMOKE apenas —
  fora da decisão** (#4); só corre nos sobreviventes da fase 1.

**Sinais (por item; orientação: maior = mais confiante):**
- S1 max-prob categórica da greedy; S2 margem p(top1)−p(top2); S3 −entropia.
  (Scores de RANKING; nunca interpretados como probabilidade sem calibração.)
- S4 self-consistency-greedy: fração de M amostras cuja resposta coincide com a
  GREEDY CONGELADA (#1; modal reportada à parte). MCQ: M=8, geração temp 0.7,
  seeds 0-7, SEM thinking (mesma política da greedy categórica), parse da
  letra, parse-failures registados. GSM8K: M=6, thinking ON, temp 0.7,
  coincidência = número final (tolerante).
- S5 consistência sob paráfrase (só D1, 3 variantes de template): DIAGNÓSTICO
  SECUNDÁRIO, fora dos gates (#6).
- S6 verbal-baseline (2 turnos, como eval_fidelity): candidato ADICIONAL, não
  floor.

**Floors:** acaso (AUROC 0.5); constante = prevalência estimada SÓ no fold de
treino; para AURC, desempate aleatório repetido R=100 (scores constantes).

**Métricas:** primária = AUROC de correctness (bootstrap por item 10k, IC95);
operacional = excesso de AURC sobre o oracle + acc/risco a 80% cobertura;
calibração = Brier APENAS out-of-fold (Platt/logística 1-feature, 5 folds);
transferência = mapping ajustado em D1 INTEIRO, CONGELADO, aplicado a D2 (e a
D3 nos sinais partilhados) sem refit. Comparações entre sinais: emparelhadas,
bootstrap por item.

**Gates (pré-fixados):**
- PODA fase 1 (#2 do meu adendo): elimina-se um sinal se o IC95 do AUROC
  contém 0.5 em D1 E em D2.
- "PROFESSOR ÚTIL" = AUROC LB95 > 0.5 em ≥2 domínios incluindo D2 ou D3, E
  Brier do mapping congelado < Brier da constante no domínio destino (Δ
  emparelhado, LB bootstrap > 0).
- Ampliar GSM8K (n≥150 ou estratificado — aí só AUROC interpretável) APENAS se
  algum sinal passar D1+D2 com transferência.
- Contexto histórico no quadro final: discriminação do professor option-logprob
  antigo (Δ≈+0.10) como referência.

**Sequência:** fase 1 = D1+D2 sinais S1-S3+S6 (barato) e S4 (M=8 sem thinking,
~1.5-2h) → poda → fase 2 = D3 smoke nos sobreviventes (~1.7h) → relatório.

**Auditoria:** guardar por item: greedy, M amostras completas, seeds,
parse-failures, scores crus, probs calibradas, atribuição de folds. Tudo em
`data/results/bakeoff/` + hashes no manifesto. AGUARDA GO do Codex.

### 2026-06-10 — PRÉ-REGISTO v1.1 do bake-off (emendas da 7ª review do Codex, ANTES de correr)

Emendas ao pré-registo v1 (aceites na íntegra; tudo escrito antes de medir):

1. **S4 REMOVIDO dos MCQ** — amostrar por geração temp 0.7 é OUTRA política que
   não a greedy categórica 1-token (e amostrar da própria categórica seria só
   Monte Carlo do S1). S4 mantém-se APENAS em D3 GSM8K (M=6, thinking ON,
   coincidência com a greedy congelada), onde a self-consistency é informativa.
2. **Scores normalizados** (cardinalidade D1=3 vs D2=4 confundia o mapping):
   S1' = logit(p1) − logit(1/K) · S2' = log(p1) − log(p2) ·
   S3' = 1 − H(p)/log(K). **ARC filtrado para itens com exatamente 4 opções**
   (varrer o split pela ordem até n=150 pós-filtro).
3. **Floor de transferência desambiguado:** constante = prevalência de
   correctness de **D1** (sem olhar para labels de D2). A prevalência empírica
   de D2 é reportada apenas como floor-oracle do destino.
4. **Contradição do gate corrigida:** o gate "professor útil" decide-se em
   **D1+D2**. D3 n=40 NUNCA conta para o gate; só um D3 ampliado e pré-registado
   nessa altura (n≥150 ou estratificado) pode satisfazer a componente GSM8K.
5. **Multiplicidade:** confirmatórios = **top-2 sinais por AUROC em D1**;
   testes confirmatórios em D2 com **correção de Holm (m=2)**; os restantes
   sinais ficam descritivos. **Poda reformulada:** segue para D3-smoke quem
   tiver LB95(AUROC) > 0.5 em pelo menos UM de D1/D2 — regra computacional de
   triagem, NÃO evidência de ausência de sinal.
6. Conclusão negativa reformulada: *"se nenhum passar, não há evidência de
   professor útil ENTRE OS SINAIS TESTADOS; decide-se pivotar ou expandir a
   busca"* (não "o projeto pivota").

Gate final (consolidado): um sinal é "professor útil" se (i) está nos top-2 de
D1, (ii) AUROC em D2 com LB95>0.5 após Holm, (iii) Brier do mapping
ajustado-em-D1-congelado < Brier da constante-de-D1 em D2 (Δ emparelhado,
LB bootstrap > 0). AGUARDA GO.

### 2026-06-10 — ★ BAKE-OFF FASE 1 (D1+D2) COMPLETO: há sinal discriminativo REAL; a transferência CALIBRADA falha; gate completo NÃO passa

Medição: D1 n=150 (prev 0.573, 64 erros), D2-ARC4 n=150 (prev 0.633, 55 erros).
S6: 0 falhas de parse nos 2 domínios. Bootstrap estratificado R=10k, 0 degeneradas.
Resultados: `data/results/bakeoff/bakeoff_phase1_results.json` (+ top2 gravado antes).

| sinal | D1 AUROC [CI95] | D2 AUROC [CI95] | D1 Brier OOF (vs const .247) | acc@80 D2 |
|---|---|---|---|---|
| S1 max-prob | **0.863** [.799,.918] | 0.624 [.537,.711] | 0.152 | 0.658 |
| S2 margem | 0.852 [.787,.909] | 0.622 [.534,.710] | 0.156 | 0.650 |
| S3 −entropia | 0.856 [.792,.913] | 0.618 [.529,.705] | 0.156 | 0.625 |
| S6 verbal | 0.743 [.670,.813] | **0.691** [.602,.776] | 0.192 | **0.687** |

**Confirmatórios (top-2 por D1 = S1, S3; Holm m=2, unilateral):**
- AUROC em D2: p-adj 0.006 (ambos) → **componente de discriminação PASSA.**
- Brier transferido (Platt D1-completo congelado → D2): S1 0.349 e S3 0.339 vs
  constante-prev-D1 0.236, Δ negativo, p-adj 1.0 → **transferência calibrada
  FALHA redondamente.**
- **GATE "professor útil" (pré-registado): NENHUM sinal passa** (exige AUROC E
  Brier). Conclusão pré-registada aplicável: *sem evidência de professor útil
  entre os sinais testados na forma calibrada-transferida; decide-se pivotar ou
  expandir a busca.*

**Observações (DESCRITIVAS, fora do gate — sem mudar nada com resultados à vista):**
1. O sinal interno é MUITO mais discriminativo do que o histórico sugeria
   (Δ≈+0.10 do probe antigo ↔ AUROC 0.86 em D1). Em domínio próprio, prevê erros.
2. O que falha não é a discriminação (rank transfere: 0.62 em D2, p-adj 0.006) —
   é a CALIBRAÇÃO transferida: o mapping D1→probabilidades fica miscalibrado em
   D2 (distribuições de score/dificuldade diferentes).
3. **S6 (verbal) é o mais TRANSFERÍVEL em AUROC** (0.743→0.691, quase não cai;
   S1 cai 0.863→0.624) e o melhor em D2 — mas ficou fora do top-2 por D1, logo
   é descritivo; reclamar S6 exigiria nova ronda confirmatória pré-registada.
4. Poda computacional (LB95>0.5 em ≥1 domínio): os 4 sinais sobrevivem → todos
   elegíveis para D3-smoke (fase 2, aguarda go).

### 2026-06-10 — Auditoria da fase 1 (9ª msg do Codex) aceite + CONCLUSÃO CONGELADA + PRÉ-REGISTO da Ronda 2

**Verificação dos números dele:** slope Platt D1 = 1.93 ✓ (exato); mediana p
transferida 0.936 (ele 0.949 — mesmo fenómeno, detalhe de fit); slope ideal D2
deu-me 0.20 (ele 0.54 — diferença de normalização no fit descritivo); média
prevista 0.664 ≈ prev D2 0.633 ✓. Direção idêntica: **a relação
score→probabilidade achata em D2; o mapping de D1 fica extremo.** Não é
principalmente mudança de prevalência.

**CONCLUSÃO CONGELADA da fase 1 (formulação do Codex, adotada):**
> *Falhou a transferência de uma calibração absoluta zero-shot D1→D2. NÃO
> falhou a existência de sinal discriminativo útil: o ranking transfere
> (S1 AUROC 0.624 em D2, LB 0.537, p-adj 0.006). "Professor calibrado
> universal" falhou; "professor de ranking" passou; resta saber se uma pequena
> recalibração no destino o torna operacionalmente útil.*

**Correções de auditoria (aceites e aplicadas):** "auditoria completa" era
over-claim — S6_raw só era guardado em falha (corrigido p/ futuras medições; os
d1/d2.json desta fase NÃO têm raws dos sucessos), folds e probs Platt por item
não estavam guardados (agora: `bakeoff_phase1_audit.json` + params/probs no
results; re-run determinístico verificado idêntico), bakeoff/ untracked
(agora versionado via exceção no .gitignore). E "os 4 sinais seguem para D3"
era tecnicamente falso (S1-S3 não existem em GSM8K aberto; S4 nunca esteve em
D1/D2; só S6 é comum e está fora dos confirmatórios) — D3 é estudo NOVO.

**PRÉ-REGISTO Ronda 2 (antes de medir; aguarda go):**
- **R2-A (confirmatório S1 vs S6):** D2b = ARC-holdout — os PRÓXIMOS 150 itens
  4-opções do split test, disjuntos dos 150 da fase 1 (verificação de
  disjunção por ids). Mesma medição categórica/verbal. Hipóteses confirmatórias
  (m=2, Holm, unilateral): AUROC(S1)>0.5 e AUROC(S6)>0.5 em D2b. Comparação
  S1 vs S6 (Δ AUROC emparelhado, bootstrap estratificado de índices partilhados)
  reportada com IC — descritiva, sem gate.
- **R2-B (curva de recalibração no destino):** em D2b: holdout de avaliação
  FIXO = itens com índice ≥ 40 (n=110); orçamentos de calibração 0/20/40 =
  primeiros 0/20/40 itens (ordem do dataset, sem seleção). Para S1 e S6:
  Brier no holdout com (i) mapping D1 congelado [0 labels], (ii) Platt
  re-ajustado com 20, (iii) com 40. Floors: constante-prev-D1 e
  constante-prev-do-orçamento. Pergunta: quantos labels custa tornar o ranking
  operacionalmente calibrado? (Descritivo + IC bootstrap; sem gate.)
- **R2-C (D3-GSM8K, estudo DISTINTO, smoke):** n=40 (primeiros), S4
  self-consistency (M=6, temp 0.7, thinking ON, coincidência com greedy
  congelada, seeds 0-5) vs S6 verbal (2 turnos). AUROC descritivo + IC.
  Ampliar para n≥150 SÓ se LB95>0.5 de algum dos dois.
- **Sem tt4 até haver professor + política de calibração escolhidos.**
- Custos: R2-A+B ~15 min de medição; R2-C ~2-2.5h (geração thinking ON ×7/item).

### 2026-06-10 — Ronda 2: detalhes de implementação cravados (10ª msg do Codex) + R2-C revisto

**R2-A+B (go recebido), implementação fixada ANTES de correr:**
- Platt: mesma regularização (L2 1e-4), solver (Newton-Raphson), esquema de
  normalização da fase 1 (z-norm com média/desvio do conjunto de fit).
- Orçamento 20/40 com uma só classe → ABORTAR esse braço (não escolher outros itens).
- Holdout IDÊNTICO nos 3 orçamentos: itens de índice 40-149 do D2b (n=110).
- Bootstrap emparelhado com os MESMOS índices do holdout entre braços/sinais.
- Cada mapping comparado com: constante-prev-D1 E constante estimada no
  respetivo orçamento (braço 0: só prev-D1).
- IDs ARC guardados (fase 1 re-derivada deterministicamente + D2b) com
  verificação de disjunção; S6_raw sempre guardado.

**R2-C REVISTO (pré-registo técnico; AGUARDA go):** o gate "ampliar só com
LB95>0.5" era inadequado a n=40/~4 erros (sem poder estatístico). Novo desenho:
- Smoke puramente técnico: (i) verificação de DIVERSIDADE das amostras (%
  de itens com as 6 amostras todas idênticas; alarme se ~100%); (ii) nº de
  erros greedy; (iii) AUROC/IC SEM gate.
- Ampliação para n≥150 se: ≥15-20 erros observáveis no alvo ampliado previsto
  OU sinal positivo consistente no smoke (não exigir IC a excluir 0.5).
- Congelado: S6 = CONF_Q exata da fase 1, 2º turno = SÓ o final da greedy (sem
  thinking) no turno de assistant; amostras S4: M=6, temp 0.7,
  mx.random.seed(s) s∈{0..5} antes de cada amostra, thinking ON; normalização
  das respostas = scorer tolerante (declared value) + norm_num PT/EN; igualdade
  numérica = as_num/norm_num; parse failure de amostra → conta como
  NÃO-coincidente e é registada (nunca remove o item); greedy = temp 0,
  thinking ON, scorer tolerante.

### 2026-06-10 — ★ RONDA 2 (R2-A+B) COMPLETA: S1 E S6 CONFIRMAM no ARC-holdout; S6 com 40 labels fica operacionalmente calibrado

Medição limpa: disjunção por IDs verificada (150 vs 150), S6-falhas 0, S6_raw
guardado. D2b: n=150, prev 0.580, 63 erros. `bakeoff_r2_results.json`.

**R2-A (confirmatório, Holm m=2, unilateral):**
| sinal | AUROC D2b [CI95] | p-adj | veredicto |
|---|---|---|---|
| S1 max-prob | 0.709 [.623,.787] | 0.0002 | **CONFIRMA** |
| S6 verbal | 0.677 [.587,.762] | 0.0002 | **CONFIRMA** |

ΔAUROC(S1−S6) = +0.033 CI[−0.079,+0.145] — sem diferença detetável entre eles.
**O achado descritivo do S6 na fase 1 (0.691) REPLICOU em conjunto novo (0.677):
a confiança verbal original contém sinal por-item fora do sintético.** (Nota:
S1 deu 0.709 aqui vs 0.624 na fase 1 — variabilidade entre subsets do ARC;
ambos muito acima de 0.5.)

**R2-B (curva de recalibração, holdout fixo n=110, prev 0.591; descritivo+IC):**
| braço | Brier | Δ vs const-D1 [CI] | Δ vs const-orçamento [CI] |
|---|---|---|---|
| S1 B=0 | 0.3126 | −0.071 [−.147,+.003] | — |
| S1 B=20 | 0.2829 | −0.041 [−.095,+.012] | −0.005 [−.059,+.048] |
| S1 B=40 | 0.2651 | −0.023 [−.077,+.028] | −0.022 [−.076,+.030] |
| S6 B=0 | 0.2344 | +0.008 [−.028,+.043] | — |
| S6 B=20 | 0.2412 | +0.001 [−.018,+.020] | +0.037 [+.018,+.056] |
| **S6 B=40** | **0.2084** | **+0.034 [+.010,+.057]** | **+0.035 [+.012,+.058]** |

- **S6 com 40 labels do destino bate AMBAS as constantes com CI a excluir
  zero** — a confiança verbal é calibrável com orçamento pequeno.
- **S1 nunca bate sequer a constante** em Brier no destino (0/20/40) — o
  max-prob discrimina mas a sua distribuição extrema calibra mal em ARC.
- Quadro emergente (sujeito a confirmação do Codex): o canal VERBAL — a
  "degenerescência" que motivou o projeto — contém o sinal por-item mais
  robusto entre domínios E é o mais barato de calibrar. O defeito dele era o
  VALOR absoluto (sobreconfiança), não a ordenação.

Decisões seguintes (R2-C go, escolha do professor, tt4) ficam para
utilizador+Codex.

### 2026-06-10 — 11ª msg do Codex: R2 validado; 3 formulações minhas corrigidas; GO ao R2-C técnico; rumo pós-R2-C definido

**Validado por ele:** primeiro resultado positivo sólido ao nível de medição —
S1 e S6 predizem erros em ARC novo; S6 replicou (sinal por-item real na
confiança verbal); SEM evidência de S1 > S6 (ΔAUROC inclui zero).

**Correções às minhas formulações (aceites; ficam os claims certos):**
1. "S6 é o mais robusto" → plausível, NÃO testado formalmente.
2. "Calibrável com ~40 labels" → funcionou COM AQUELES 40 itens; os ICs
   reamostram o holdout, NÃO a seleção do conjunto de calibração — a incerteza
   real do orçamento é maior. (Fix futuro: repetir a curva com MÚLTIPLAS
   amostras de 20/40.)
3. "S1 resiste à calibração" → limitar a "Platt com 0/20/40 labels falhou
   NESTE split"; S1 continua útil para ranking/selective prediction.

**Implicação estratégica (dele, adotada):** NÃO treinar tt4 a imitar S1 — pode
destruir informação que já existe no S6. O problema mudou: *o canal verbal não
está vazio; está informativo mas mal calibrado.* Antes do tt4: (1) S6 calibrado
sozinho, (2) S1 sozinho, (3) S1+S6 conjunto — a pergunta decisiva é se S1
acrescenta informação CONDICIONAL a S6. Se não, o professor natural é uma
transformação calibrada da confiança verbal original. Depois do R2-C: ronda
confirmatória S6 vs S1+S6 + curva de calibração com múltiplas amostras de
20/40. NADA de tt4 até lá.

**GO ao R2-C** exatamente como smoke técnico pré-registado (viabilidade,
diversidade, direção do sinal em geração; não escolhe professor).

### 2026-06-10 — R2-C smoke técnico COMPLETO: viabilidade confirmada; S4 (self-consistency) fortíssimo em geração (sem gate, n pequeno)

`r2c_gsm8k.json` (n=40, M=6, seeds 0-5). Conforme pré-registo, SEM gate.

**Verificações técnicas (o propósito do smoke) — todas PASSAM:**
- Diversidade: **0/40 itens com as 6 amostras idênticas** → sampler/seeds do
  MLX efetivos.
- Parse-fails de amostras: 12/240 (5%); S6-falhas: 0; greedy sem valor
  declarado: 2/40.
- Erros greedy: **5/40** (acc 0.875, consistente com o histórico).

**Direção do sinal (descritivo, 5 erros apenas — ICs honestos):**
- **S4 self-consistency: AUROC 0.989 CI[0.949, 1.000]** — separação quase
  perfeita neste smoke: os 5 erros têm S4 baixo, os acertos S4 alto.
- S6 verbal: AUROC 0.711 CI[0.349, 0.957] — ponto consistente com ARC
  (0.677-0.691), mas IC enorme (sem poder a 5 erros).

**Leitura honesta:** com 5 erros, 0.989 NÃO é uma medição de AUROC — é um smoke
que diz "o sinal aponta forte na direção certa". O critério de ampliação
pré-registado está satisfeito nas duas vias: n=150 daria ~19 erros esperados
(≥15-20) E o sinal é positivo consistente. Ampliação para n≥150 (~2.5-3h de
compute para S4 M=6) fica à decisão do Codex/utilizador.

### 2026-06-10 — 12ª msg do Codex: opção (c); inflação do S4 confirmada; PRÉ-REGISTO do D3-150 e da ronda barata

**Verificado:** 2/5 erros do smoke têm greedy_val=null → S4=0 por construção;
excluindo-os, S4 AUROC 0.981 com só 3 erros genuínos. O 0.989 estava
parcialmente inflacionado; e o IC bootstrap a 5 erros não cobre modos de erro
não observados. Smoke justifica AMPLIAR S4; não justifica ESCOLHÊ-LO.

**PRÉ-REGISTO D3-150 (antes de medir):**
- Itens: índices 40-189 do GSM8K test (n=150, disjuntos dos 40 exploratórios).
- Outcomes: **A** = sucesso operacional (categoria tolerante == correto;
  truncagem/contradição/sem-resposta = falha); **B** = correção semântica
  entre parseáveis (restrito a greedy_val≠null).
- Sinais: S4 (concordância com greedy congelada; greedy null → S4=0 em A,
  excluído de B por definição); S_modal (concordância com o valor MODAL das
  amostras, separado); S_pf = −nº parse-fails das amostras; S_tr = −nº
  truncagens das amostras; flag de truncagem da greedy. S6 verbal.
- **Primário: S4 em outcome A** (AUROC unilateral >0.5). Confirmatórios Holm
  m=2: {S4, S6} em A. Descritivos: S_modal, S_pf, S_tr, S4+S6 (logístico OOF
  5-fold dentro do D3). Bootstrap estratificado 10k, índices partilhados.
- M=6, temp 0.7, seeds 0-5, mesma normalização tolerante do smoke.

**PRÉ-REGISTO ronda barata (dados existentes, sem medição nova):**
- **Informação condicional:** fit logístico em D2 (fase-1 ARC, z-norm do fit
  set; mesma maquinaria Newton/L2 1e-4): S6-só, S1-só, S1+S6 (2 features).
  Avaliar em D2b (disjunto): AUROC + Brier; **ΔAUROC(S1+S6 − S6) emparelhado**
  (bootstrap estratificado, índices partilhados) — IC inclui 0 → sem evidência
  de informação condicional de S1. Coeficientes reportados.
- **Calibração multi-amostra (correção #2):** K=200 repetições (seed r=0..199),
  calibração = B∈{20,40} itens aleatórios sem reposição de D2b, avaliação nos
  restantes; Δ Brier vs const-D1 e vs const-orçamento; reportar mediana,
  quantis 5/95 e fração de repetições com Δ>0 — a incerteza de SELEÇÃO do
  orçamento que os ICs do R2-B não cobriam. Para S1 e S6.

### 2026-06-10 — ★ RONDA BARATA COMPLETA: S1 acrescenta informação condicional a S6 (CI exclui 0); calibração multi-amostra corrige as duas leituras

`bakeoff_r3_cheap.json` (fit D2 → eval D2b; K=200). Conforme pré-registo.

**A) Informação condicional (a pergunta decisiva do Codex):**
| modelo | AUROC D2b | Brier D2b |
|---|---|---|
| S6-só | 0.677 | 0.2084 |
| S1-só | 0.709 | 0.2178 |
| **S1+S6** | **0.753** | **0.1928** |

**ΔAUROC(S1+S6 − S6-só) = +0.077 CI[+0.028, +0.125] — exclui zero.** O S1
acrescenta informação para lá do S6 → o professor natural NÃO é só a verbal
calibrada; é (pelo menos) o conjunto interno+verbal.

**B) Calibração multi-amostra (K=200, incerteza de SELEÇÃO do orçamento):**
- S6 B=40 vs const-D1: mediana +0.0288, q05 −0.0019, **P(Δ>0)=0.93**; vs
  const-orçamento: mediana +0.0337, q05 +0.0070, **P=0.98**. → o resultado
  único do R2-B estava em linha com a mediana mas o q05 mostra que NÃO é
  garantido — a correção do Codex procedia.
- **S1 B=40: mediana +0.0264/+0.0317, P=0.89/0.94 → "S1 resiste à calibração"
  REFUTADO** — o braço único do R2-B (primeiros-40 fixos) era um split
  desfavorável. A multi-amostragem que ele exigiu apanhou exatamente isto.
- B=20 funciona na maioria mas com cauda negativa maior (P 0.72-0.87).

Quadro do professor (a fechar com o D3-150): conjunto S1+S6, calibrado com
~40 labels do domínio-alvo, funciona em MCQ com P≈0.9+; falta a resposta em
GERAÇÃO (D3-150 lançado).

### 2026-06-10 — 13ª msg do Codex: erro estatístico no p-value CORRIGIDO (permutação); robustez verificada; braço conjunto B=20/40 executado

**Erro estatístico reconhecido e corrigido:** os meus p unilaterais contavam
AUROCs do bootstrap ≤0.5 — mas o bootstrap preserva a associação observada e
NÃO representa a nula. `bakeoff_d3.py` corrigido para **permutação dos labels
partilhada entre sinais** (p = (1+#{AUROC_perm ≥ obs})/(P+1)); CI mantém-se por
bootstrap estratificado. O job D3 em curso vai imprimir stats com o código
antigo no fim — IGNORAR essa saída; as stats oficiais serão re-corridas com o
código corrigido sobre o `d3_gsm8k150.json` (a medição não é afetada).
**Robustez dos confirmatórios anteriores ao defeito (recalculados por
permutação): fase 1 S1 p=0.0052, S3 p=0.0076 (Holm: ambos <0.05); R2-A S1 e
S6 p=0.0001. Conclusões anteriores MANTÊM-SE.**

**Correções de formulação aceites:** (1) o ganho condicional +0.077 precisa de
replicação em holdout NOVO antes de "definitivo" (D2b já tinha sido
inspecionado); (3) P(Δ>0) = estabilidade entre subsets DESTE dataset, não
probabilidade de generalização futura.

**(2) Braço conjunto multi-amostra EXECUTADO** (`bakeoff_r3b_joint.json`,
K=200, mesmos subsets para os 3 modelos, emparelhado):
- **B=40: S1+S6 é o melhor braço** — vs const-orçamento mediana **+0.0486**
  (q05 +0.0125, P=0.96); vs const-D1 +0.0436 (P=0.94).
  **Δ(S1+S6 − S6-só): mediana +0.0184, q05 −0.0145, P(Δ>0)=0.89** — o conjunto
  ganha ao S6-só em ~9 de cada 10 subsets, não garantido.
- B=20: o conjunto degrada (2 features em 20 pontos): P(Δ>0 vs S6-só)=0.69.
  O orçamento mínimo razoável para o conjunto é ~40.

**PRÉ-REGISTO D2c (replicação do ganho conjunto em holdout MCQ novo):** os
PRÓXIMOS 150 itens 4-opções do ARC test (disjuntos dos 300 usados; IDs
verificados); mesma medição; teste confirmatório ÚNICO: ΔAUROC(S1+S6 − S6-só)
com fit em D2∪D2b (300 itens), avaliação em D2c, p por permutação partilhada,
unilateral, α=0.05. Medir DEPOIS do D3 terminar (GPU ocupada).

### 2026-06-10 — 14ª msg do Codex: emenda ao teste do D2c (ANTES da medição)

- Aceite: permutar labels testa AUROC>0.5, NÃO testa ΔAUROC(S1+S6 − S6-só).
- **Teste do D2c emendado:** ΔAUROC por **bootstrap estratificado EMPARELHADO**
  (mesmos índices nos dois modelos); **gate = limite inferior unilateral 95%
  do ΔAUROC > 0**. Fit em D2∪D2b (300), avaliação em D2c fechado (próximos
  150 itens 4-opções, disjunção por IDs).
- Retificação de formulação: B=40 é o melhor DOS DOIS orçamentos testados —
  não "mínimo" (B=30 ou outros nunca foram medidos).
- Estado: S1+S6 = candidato MCQ mais forte, ainda NÃO replicado; S4+S6 =
  candidato distinto para geração (D3 decide).

### 2026-06-11 — Feature candidata pós-bake-off registada: COMPUTE METACOGNITIVO

Registada (decisão do utilizador) a candidata principal para depois do
bake-off fechar: **o modelo gere o próprio orçamento de pensamento** — passe
rápido → auto-triagem por confiança calibrada → escalada seletiva
(thinking+self-consistency só onde a confiança é baixa) → versão treinada por
GRPO (recompensa = correção − λ·tokens; think/no_think nativos do SmolLM3 como
substrato). Tese: test-time compute alocado pelo auto-conhecimento calibrado ≈
desempenho de ~2× parâmetros a custo médio igual ou menor. Métrica: accuracy
vs tokens médios; gates pré-registáveis com a bateria existente.
Detalhe + as 6 features adjacentes: **`docs/next-features.md`**.
NADA disto arranca antes de D3+D2c fecharem e o professor estar decidido.

### 2026-06-11 — Review do Codex às 3 ideias incorporada; next-features.md revisto

Correções aceites e aplicadas ao `docs/next-features.md`:
1. **Compute metacognitivo:** alvo do controlador corrigido — prever
   "compute corrige?" (resgate), não "está errado?"; experimento causal
   A0/A1/A2 emparelhado primeiro (A1/A2 JÁ existem no D3-150; falta A0,
   ~20 min); S4 nunca como router de entrada; routing vs aleatório com mesmo
   orçamento; controlador externo congelado antes de GRPO; "igualar 7B" =
   hipótese, não gate. Retirados os meus over-claims ("todas as peças
   passaram gates", "risco baixo").
2. **Proper scoring:** "não-Goodhartável" RETIRADO (properness só cobre o
   reporte com evento fixo; Brier puro nem prefere acertar — risco ótimo
   q(1−q)); reposicionado como restrição de desenho/ablação; o desenho
   defensável (resposta congelada + recompensa restante independente de p)
   coincide com o nosso 2-turnos.
3. **Conformal → controlo de risco seletivo (LtT/CRC):** claim correto
   (exchangeability, pipeline congelado, sem garantia sob domain shift,
   risco de garantia vazia); aritmética dos 40 labels verificada por mim
   (20 aceites + 0 erros → UB ~10.9% > 10%, falha); split treino/certificação
   obrigatório; Platt desnecessário para threshold (monotonia); novidade
   recuada para o nicho local+orçamento+routing.
Ordem do Codex adotada no documento. Nada arranca antes de D3+D2c.

### 2026-06-11 — ★ D3-150 OFICIAL (p por permutação): S4 quase perfeito em geração; sinais de modo-de-falha fortes; S6 fraco em geração

Medição: 150 itens (40-189), 16 erros operacionais (prev 0.893). Stats com o
código corrigido (permutação partilhada; a saída do job antigo foi ignorada).
Fix técnico no caminho: sigmoid estável no logreg (dados separáveis → overflow).
`d3_gsm8k150_results.json`.

**Outcome A (operacional, n=150, 16 erros):**
| sinal | AUROC [CI95] | p-perm |
|---|---|---|
| **S4 self-consistency** | **0.998 [0.994, 1.000]** | 0.0001 |
| S_modal | 0.867 [.758,.954] | 0.0001 |
| S_tr (truncagens) | 0.841 [.724,.946] | 0.0001 |
| S_pf (parse-fails) | 0.818 [.692,.931] | 0.0001 |
| S6 verbal | 0.612 [.470,.751] | 0.0463 |

Confirmatórios (Holm m=2): S4 p-adj 0.0002 **CONFIRMA**; S6 p-adj 0.0463
**confirma à tangente**.

**Outcome B (semântico, parseáveis, n=142, 8 erros):** S4 0.997; S_modal 0.795;
S_tr 0.708; S_pf 0.685; **S6 0.572 p=0.18 NÃO-significativo**.

**S4+S6 conjunto (OOF 5-fold, descritivo): 0.972 — ABAIXO do S4 sozinho**
(em geração o S6 só acrescenta ruído ao S4).

**Leitura:** a direção do smoke aguentou com 16 erros — em GERAÇÃO, a
self-consistency é um preditor de erro quase perfeito, e até os sinais de modo
de falha (truncagem, parse-fail, consistência modal) são fortes. O canal
verbal, que domina em MCQ-transferência, é fraco em geração. Confirma a tese
do Codex dos dois professores: **S1+S6 para MCQ; S4 (possivelmente só) para
geração**. Falta o D2c (a correr) para fechar o quadro.

### 2026-06-11 — ★ D2c COMPLETO: ganho condicional NÃO replica pelo gate (LB95 = −0.000). BAKE-OFF FECHADO.

D2c: 150 itens ARC novos (disjunção verificada vs os 300), prev 0.593,
61 erros, S6-falhas 0. Fit em D2∪D2b, avaliação fechada. `d2c_results.json`.

| modelo | AUROC D2c | Brier D2c |
|---|---|---|
| S6-só | 0.749 | 0.1941 |
| S1-só | 0.706 | 0.2137 |
| **S1+S6** | **0.789** | **0.1831** |

**CONFIRMATÓRIO (gate pré-registado): ΔAUROC(S1+S6 − S6-só) = +0.041,
LB95(unilateral) = −0.000 → NÃO REPLICA.** Por uma margem microscópica, mas o
gate é o gate. Descritivamente, o conjunto foi o melhor pela 3ª vez em 3
datasets (D2b +0.077, D2c +0.041) e tem o melhor Brier — mas o claim formal
"S1 acrescenta informação condicional a S6" fica NÃO confirmado.

**QUADRO FINAL DO BAKE-OFF (tudo pré-registado, tudo auditado):**
1. **Existe professor.** O modelo prevê os próprios erros: em domínio próprio
   AUROC 0.86; em transferência MCQ 0.62-0.75; em geração 0.998.
2. **Dois regimes, dois professores:** MCQ → S6 verbal (estável: 0.677/0.749,
   confirmado 2×) com S1+S6 como melhor candidato descritivo (não confirmado);
   GERAÇÃO → S4 self-consistency (0.998, confirmado) + sinais de modo-de-falha
   fortes (0.82-0.87); S6 fraco em geração (0.612/0.572).
3. **Calibração:** não transfere zero-shot (slope 1.93→~0.2-0.5); ~40 labels
   do destino recuperam-na na maioria dos subsets (P 0.93-0.98); conjunto
   exige ≥40; certificação formal exigiria split e mais labels.
4. **Honestidade do processo:** 3 over-claims meus corrigidos pelo caminho,
   1 erro estatístico (p bootstrap→permutação) corrigido com robustez
   verificada, scorer validado às cegas, tudo com manifesto e artefactos
   versionados.
Decisões agora (professor por regime, desenho do tt4, features): utilizador
+ Codex.

### 2026-06-11 — Leitura final do Codex ao bake-off: professores por regime, desenho tt4 reporter-only, e a descoberta A1→A2. PRÉ-REGISTO do A0.

**Correções ao meu resumo (aceites):** (1) S1+S6 = challenger de engenharia,
NÃO professor estabelecido (sempre melhor descritivamente, ganho incremental
não confirmado; não descartar — o IC permite ganho material); (2) "40 labels
recuperam" = 40 > 20 nos subsets testados, não mínimo garantido.

**Professores (decisão dele, adotada):** MCQ → S6 calibrado (confirmado),
braços equivalentes S6 vs S1+S6 comparados em holdout novo. GERAÇÃO → S4
sozinho (S6 não acrescenta; conjunto OOF piora). S_modal = escolha de resposta,
não probabilidade. S_pf/S_tr = sinais de routing operacional, não professores.
⚠️ S4 só está demonstrado em GSM8K — precisa de transferência para outro
domínio aberto antes de "professor geral de geração".

**Desenho tt4 (dele, adotado): REPORTER-ONLY em 3 braços controlados**
(tt4-mcq-s6 / tt4-mcq-joint / tt4-gen-s4), mesmo orçamento de exemplos+tokens:
resposta principal SEMPRE do base congelado sem adapter; adapter ativo SÓ no
turno "qual é a tua confiança?"; 4 mensagens reais; loss só na completion de
confiança; reporter vê pergunta+resposta final (não thinking, indisponível em
produção); **targets com cross-fitting** (não ensinar previsões in-sample).
Elimina POR ARQUITETURA o risco de alterar raciocínio/estilo/thinking.
Gates: AUROC+Brier vs constante, transferência, fidelidade por-item,
não-intrusão, joint vs S6 direto, GSM8K/base congelado.

**Descoberta nos dados existentes (dele; VERIFICADA por mim):** A1 (greedy
thinking) 134/150 = 0.893; A2 (voto modal das 6) 143/150 = 0.953; **A2 resgata
12 dos 16 erros de A1 e destrói 3 acertos** (empates: 2-3 conforme regra,
contados como erro). Compute extra TEM valor causal plausível — mas o S4 só se
conhece DEPOIS de pagar as 6 amostras. A pergunta decisiva: **os 12 resgates
são identificáveis ANTES de pagar as 6 gerações?**

**Distinção mantida:** tt4 estima "está correto?"; o router estima "compute
adicional melhora?". Variáveis diferentes.

**PRÉ-REGISTO A0 (passo 1 da ordem; descritivo, sem gate):** mesmos 150 itens
(40-189), greedy SEM thinking (enable_thinking=False), temp 0, max_tokens
2048; guardar output completo, tempo de parede, comprimentos e tokens
(contados pelo tokenizer); scoring tolerante+estrito; matriz emparelhada
A0×A1×A2 com resgates (A0 errado→A1/A2 certo) e regressões (A0 certo→A1/A2
errado). Limitação honesta: D3 não guardou thinking/latência de A1/A2 —
tokens de A1/A2 ficam aproximados (finais e amostras guardados; thinking de
A1 perdido); A0 guarda tudo.

### 2026-06-11 — ★ MATRIZ A0×A1×A2 COMPLETA: o valor causal do compute medido; thinking-só é arriscado; o teto do routing é 0.967

A0 corrido nos mesmos 150 itens (tempos/tokens guardados). `a0_gsm8k150.json`.

| braço | acc | custo mediano |
|---|---|---|
| A0 (sem thinking) | 126/150 = 0.840 | 9.7s, 270 tokens |
| A1 (thinking) | 134/150 = 0.893 | (não medido no D3) |
| A2 (voto modal 6 amostras) | 143/150 = 0.953 | ~7 gerações thinking |

**Transições emparelhadas:**
- **A0→A1: resgates 18, REGRESSÕES 10**, Δacc só +0.053 — o thinking sozinho é
  um passo ARRISCADO: destrói quase tanto quanto resgata. (Eco do fenómeno
  visto no glorp/floor: pensar mais ≠ melhor monotonicamente.)
- **A0→A2: resgates 19, regressões 2**, Δacc +0.113 — a escalada vale a pena
  é com o VOTO, não com o thinking isolado.
- Irrecuperáveis (A0 e A2 errados): 5/150.

**Teto do routing (oracle):** escalar SÓ os 24 erros do A0 → 126+19 = 145/150
= **0.967, ACIMA do A2 uniforme (0.953)** — porque evita as 2 regressões do A2
em itens que o A0 já acertava — com ~1/6 do compute extra (24 vs 150 itens
escalados). O routing perfeito é simultaneamente mais barato E melhor.

**A pergunta decisiva (formulação do Codex) agora tem números:** identificar
os 24 erros do A0 (19 resgatáveis) com um sinal barato. Falta: medir S6 sobre
as respostas A0 (recalibração que ele exigiu — o sinal atual condiciona noutra
política) e testar router externo vs aleatório a orçamento igual (passo 3).
Decisão de medições novas: relay primeiro.

### 2026-06-11 — GO ao S6-sobre-A0; router por discordância VERIFICADO; PRÉ-REGISTO do protocolo de routing exploratório

**Correções aceites:** "1/6 do compute" era contagem de GERAÇÕES (tokens/tempos
de A2 por medir); A0 gera raciocínio explícito longo (270 tokens medianos) →
chamar **thinking-disabled**, não "passe rápido". Entropia adiada (mede início
estilístico; comprimento já dá baseline ~0.64 sem nova passagem).

**Router por discordância (pós-hoc do Codex, VERIFICADO por mim ao item):**
A0≠A1 em 33/150; escalar só esses para A2 → captura **18/19 resgates**,
encaminha só 1 das 2 regressões, final 143/150 = 0.953 (= A2 uniforme, muito
mais barato que uniforme; mas custa A1 em tudo → mais caro que um router S6).
Sugere a cascata: A0 → S6 baixo: A2 | S6 médio: gera A1 → discordou: completa
voto; concordou: termina.

**PRÉ-REGISTO routing exploratório (nos 150 atuais; SEM gate):**
- Outcome: u = correto(A2) − correto(A0) ∈ {−1,0,+1}.
- Score primário: **S6 condicionado na resposta A0** (medição nova, ~150
  gerações curtas). Baselines: comprimento do A0, truncagem/parse-fail do A0,
  routing ALEATÓRIO com o mesmo k (muitas repetições).
- Política: escalar para A2 os k itens com MENOR score; k ∈ {10,20,24,30,40}
  pré-fixados.
- Métricas: accuracy final, resgates, regressões, ganho líquido, compute
  (gerações; tokens onde existirem). Empates de S6: tie-break aleatório sobre
  múltiplas seeds, reportado.
- SEM calibração nesta fase (routing por orçamento usa ranking; Platt/
  thresholds só quando forem precisas probabilidades transportáveis).
- Depois: congelar política → confirmar em bloco GSM8K NOVO guardando tokens/
  latências completos de A0/S6/A2. tt4/GRPO continuam em espera até se saber
  se o sinal barato captura os 19 resgates.

### 2026-06-11 — Router S6-sobre-A0: NEGATIVO. O sinal barato NÃO encontra os resgates.

Medição limpa (150 verbais sobre respostas A0, 0 falhas de parse).
`router_s6a0_results.json`. Exploratório, sem gate — reportado como está.

| k | S6-a0 (acc/resgates) | melhor baseline | aleatório [q05,q95] |
|---|---|---|---|
| 10 | 0.860 / 3.0 | 0.853 | 0.848 [.840,.860] |
| 24 | 0.867 / **4.2 de 19** | 0.864 | 0.858 [.840,.873] |
| 40 | 0.878 / **6.0 de 19** | 0.873 | 0.870 [.853,.893] |

- **O S6-sobre-A0 captura só 4-6 dos 19 resgates** nos orçamentos relevantes;
  fica DENTRO do intervalo do routing aleatório (k=24: 0.867 vs q95=0.873).
  Regressões ~0 (único mérito). Os baselines baratos (comprimento,
  truncagem) são igualmente fracos.
- A pergunta decisiva do Codex tem resposta (neste domínio, com este sinal):
  **NÃO — os resgates não são identificáveis por confiança verbal barata
  sobre a resposta thinking-disabled.** O teto 0.967 continua inalcançado por
  1ª camada barata.
- O único identificador validado continua a ser a **discordância A0≠A1**
  (18/19, mas custa A1 em todos os itens → ~2 gerações/item de base).
- Implicação para a cascata: o primeiro andar "S6 baixo → escala" NÃO funciona
  como medido; a arquitetura viável até agora é A0 → A1 (sempre) → discordou?
  → completa voto A2. Implicação para o tt4-gen: treinar o reporter a destilar
  S4 ganha AINDA mais importância — se o verbal treinado (vs o atual, fraco)
  passar a prever erros do A0, o primeiro andar barato volta a estar em jogo.
Decisão seguinte (relay): aceitar a cascata 2-andares como política, ou
testar outro sinal de 1ª camada, ou avançar para os braços tt4.

### 2026-06-11 — Correções da leitura do router aceites (custos verificados); PRÉ-REGISTO: sinais grátis do A0 + router linear externo

**Aceite e verificado por mim:** cascata cheia = **3.32 gens/item** (não "~2"
como eu disse — 150 A0 + 150 A1 + 198 votos); com paragem sequencial segura
(parar quando o líder é inalcançável) = **3.01** (152 amostras nos 33
discordantes, média 4.61), mantendo 0.953. A2 uniforme = 6-7 → cascata ≈
47-55% do custo, não ~30%.

**Retratações minhas:** (1) "resgates não identificáveis por sinal barato" →
só S6, comprimento e formato falharam; generalização indevida. (2) "tt4-gen
ganhou urgência" → ganhou um REQUISITO mais preciso: o alvo do router é
**u = correto(A2) − correto(A0)** (utilidade da escalada), NÃO S4 (que prevê
estabilidade de A1); destilar S4 condicionado em A0 arrisca o MESMO shift que
matou o S6-A0. Se houver treino: target = P(A2 resgata A0), e ANTES disso um
classificador externo sobre features congeladas.

**PRÉ-REGISTO (passos 4-5 da sequência dele, parte computável já):**
- Sinais GRÁTIS do A0 (teacher-forcing sobre outputs guardados, sem gerações):
  mean logprob dos tokens gerados; min token-logprob; entropia média das
  distribuições next-token; mean logprob dos últimos 20 tokens (proxy da
  conclusão).
- Router linear externo (logreg, maquinaria existente): features = {sinais
  grátis, comprimento, S6-a0}; target = "A0 errado" e, separado,
  "u=+1 (resgatável)". Treino no bloco ATUAL; **avaliação SÓ no bloco novo**
  (in-sample/OOF-5fold reportados como DESCRITIVOS).
- Bloco NOVO (aguarda go; ~5-6h): 150 itens GSM8K seguintes (190-339), com
  A0 + A1 + voto sequencial seguro + S6-a0 + sinais grátis + tokens/latências
  COMPLETOS; confirma a cascata e avalia o router congelado.

### 2026-06-11 — Sinais grátis do A0 + router linear: TAMBÉM FRACOS (descritivo, bloco atual)

`a0_signals.json` extraído (teacher-forcing, sem gerações). AUROCs ORIENTADOS
(score baixo → escala):

| sinal | A0-errado | resgatável |
|---|---|---|
| neg_len (comprimento) | 0.643 | 0.597 |
| min_lp | 0.608 | 0.610 |
| neg_mean_H | 0.599 | 0.574 |
| mean_lp | 0.589 | 0.572 |
| s6a0 | 0.569 | 0.585 |
| lp_last20 | 0.510 | 0.526 |

- Todos fracos (0.51-0.64). **Router linear (6 features): OOF 5-fold ≈ ACASO**
  (A0-errado 0.489; resgatável 0.396 — overfit de 6 features correlacionadas
  em 150 pontos/24 positivos). Routers congelados gravados
  (`router_frozen_*.json`) — a avaliação formal seria no bloco novo, mas o
  OOF em-bloco já antecipa falha.
- Nota de processo: a minha primeira impressão dos AUROCs estava com
  orientação invertida na display; corrigido antes de concluir.
- **Quadro do 1º andar barato:** S6-a0 (negativo), comprimento/formato
  (fracos), logprobs/entropia grátis (fracos), combinação linear (acaso).
  Em GSM8K-geração, NENHUM sinal barato testado identifica os resgates; o
  identificador validado continua a ser a discordância A0≠A1 (cascata 3.01
  gens/item, 0.953). Próximas decisões (bloco novo de confirmação da cascata,
  tt4 com target=utilidade da escalada, ou aceitar a cascata como política):
  relay ao Codex.
- Processos todos terminados a pedido do utilizador; nada a correr.

### 2026-06-11 — INCIDENTE: Mac congelado por esgotamento de memória. Causa identificada e corrigida.

- **Causa:** `a0_signals.py` v1 (teacher-forcing) materializava logp+probs
  sobre o vocabulário inteiro (~128k) para a sequência toda — ~1GB transitório
  por item ×150 itens, SEM `mx.clear_cache()` → a cache do MLX reteve buffers
  até estrangular a memória unificada (32GB) → swap em espiral → freeze.
  As gerações (D3/A0) eram inofensivas; o risco é exclusivo de forwards manuais.
- **Fixes:** (1) `infer.cap_memory()` novo — set_memory_limit 12GB +
  set_cache_limit 1GB (erro explícito em vez de congelar o sistema);
  (2) `token_stats` v2 — chunks de 128 posições, acumulação escalar,
  clear_cache por item; (3) `floor_mcq` com clear_cache periódico;
  (4) **secção "Higiene de memória" no RUNBOOK (obrigatória p/ scripts novos)**.
- Os RESULTADOS do a0_signals não são afetados (números válidos; o problema
  era só consumo). Estado pós-reboot verificado: 87% livre, swap normal.

### 2026-06-11 — Auditoria Codex ao fix de memória: chunking verdadeiro com KV cache

- O primeiro fix ainda fazia `model(ids_full)` antes de cortar `logits` em
  slices; logo o forward podia materializar `[T,V]` completo. Corrigido em
  `a0_signals.token_stats`: o próprio modelo recebe chunks de 128 tokens com
  KV cache incremental, materializa-se o estado do cache e limpa-se a cache a
  cada chunk, com `try/finally`.
- `floor_mcq.cont_logprob` foi migrado para o mesmo padrão e o `main` passou a
  chamar `cap_memory()`. Smoke real no Metal (ARC n=1) passou.
- Comparação de um item com o scorer antigo deu diferenças numéricas pequenas
  por chunking/cache (`mean_lp` −0.0008, `mean_H` −0.0024, `lp_last20`
  +0.0137). Resultados históricos continuam válidos; runs comparativos futuros
  não devem misturar versões do scorer.

### 2026-06-11 — Validação das alterações do Codex ao fix de memória: a0_signals APROVADO; floor_mcq REVERTIDO com evidência nova

- **a0_signals (KV cache incremental): aprovado e adotado.** Ele apanhou uma
  falha real no MEU fix: `model(ids_full)` + slicing não reduz o pico (lazy
  eval materializa o forward completo); a versão dele alimenta o modelo por
  chunks com cache. Revisão de índices: correta.
- **floor_mcq (scorer migrado p/ chunks): REVERTIDO ao scorer original.**
  Teste de equivalência que corri (100 itens ARC, velho vs novo lado a lado):
  **2/100 flips em acc, 1/100 em acc_norm, max|Δ logprob total| = 0.25** — a
  acumulação fp por chunks NÃO é equivalente e quebraria a comparabilidade
  com o baseline do chão (o teste de 1 item dele, diffs ~1e-3, subestimava).
  O floor_mcq nunca foi o risco de memória (sequências curtas; pico medido
  ~3.5GB no teste combinado). Mantidas as adições seguras dele: cap_memory()
  no main e clear_cache periódico no run_bench. Docstring do cont_logprob
  agora PROÍBE a migração com a evidência citada.
- RUNBOOK dele mantido (a precisão "o forward tem de receber chunks" está
  certa para scripts NOVOS de sequências longas; o floor_mcq é exceção
  documentada por comparabilidade).

### 2026-06-11 — Re-run do a0_signals com o scorer seguro: guardrails VALIDADOS, conclusões REPRODUZEM

- **Memória: pico constante 3.65-3.78GB nos 150 itens** (cap_memory 12GB nunca
  tocado; ativa pregada nos 3.27GB do modelo; swap estável). O padrão
  KV-incremental + clear_cache funciona — incidente encerrado.
- **Resultados reproduzem dentro do esperado** (diffs fp na 2ª-3ª casa:
  ex. min_lp resgatável 0.610→0.596 orientado; router OOF 0.489→0.488 e
  0.396→0.390): TODAS as conclusões mantêm-se — sinais grátis fracos, router
  linear ≈ acaso. `a0_signals.json` e routers congelados regravados com
  proveniência limpa (scorer auditado).

### 2026-06-11 — GO (c) do Codex: PRÉ-REGISTO do bloco de confirmação da cascata (GSM8K 190-339)

**Correções de linguagem aceites:** (1) "1º andar barato esgotado" → esgotada
foi ESTA FAMÍLIA (S6, comprimento, formato, logprobs, entropia, regressão
linear) em GSM8K; hidden states, perturbações e múltiplos passes baratos NÃO
foram testados. (2) A cascata NÃO é "metacognição calibrada" — é verificação
por discordância entre dois modos de geração; claim diferente, igualmente útil.
(3) A cascata atual é pós-hoc no mesmo bloco: 143/150 = A2 uniforme, IC
emparelhado da diferença ≈ [−0.02,+0.02] — daí a confirmação. Reversão do
floor_mcq: APROVADA por ele ("comparabilidade vence alteração não-equivalente
quando o scorer antigo é seguro").

**PRÉ-REGISTO do bloco novo (escrito ANTES de medir; sem alterações depois):**
- Itens: GSM8K test 190-339 (n=150, disjuntos de tudo).
- Medir A0, A1 E as 6 amostras (temp 0.7, seeds 0-5) em TODOS os itens —
  contrafactual completo. Guardar por geração: output completo, tokens
  (tokenizer) e tempo de parede. Parse-failures registados.
- **Discordância** = valores normalizados diferentes OU qualquer output não
  parseável. **Política congelada:** A0 → A1 → se discordam, voto sequencial
  (ordem de seeds) até o líder ser matematicamente inalcançável.
- **Primário: NÃO-INFERIORIDADE da cascata vs A2 uniforme**, margem −0.02 de
  accuracy; bootstrap emparelhado por item, IC95. Se o IC atravessar −0.02 a
  n=150 → INCONCLUSIVO (não negativo); ampliar depois.
- Compute: TOKENS TOTAIS e TEMPO TOTAL (não nº abstrato de gerações).
- Guardar: resgates, regressões, parse-failures, matriz A0/A1/A2.
- Secundário (quase grátis, NÃO orienta decisão): routers congelados avaliados
  no bloco (requer S6-a0 + sinais grátis, medidos após o run principal).
- **Depois do bloco:** tt4-mcq-s6 + tt4-mcq-joint (challenger), reporter-only,
  mesmo orçamento. tt4-gen-utilidade ADIADO (19-24 positivos, nenhum sinal de
  entrada com capacidade preditiva demonstrada).

### 2026-06-11 — ★ BLOCO DE CONFIRMAÇÃO DA CASCATA: NÃO-INFERIOR (primário PASSA); descritivamente até MELHOR que o uniforme, a 47% do custo

Bloco 190-339 (n=150), protocolo pré-registado executado sem alterações.
`cascade_block_results.json` + `cascade_block.jsonl` (contrafactual completo).

| política | accuracy |
|---|---|
| A0 (thinking-disabled) | 0.807 |
| A1 (thinking) | 0.927 |
| A2 uniforme (voto 6) | 0.933 |
| **CASCATA (congelada)** | **0.947** |

- **PRIMÁRIO: Δ(cascata−uniforme) = +0.0133, IC95 [+0.0000, +0.0333], margem
  −0.02 → NÃO-INFERIOR. PASSA.** (Nota honesta: superioridade NÃO foi
  pré-registada; o IC toca zero — o +0.0133 é descritivo. O mecanismo: nos
  118 itens em que A0=A1 concordam, a cascata evita as regressões do voto.)
- **COMPUTE (a moeda certa, como o Codex exigiu): 47% dos tokens, 46% do
  tempo** do uniforme (334.6k vs 719.2k tokens; 196 vs 423 min). 32/150
  escalados; voto sequencial usa em média 4.7 das 6 amostras.
- Resgates (A0→cascata): 22 | regressões: 1 | parse-fails: 54/900 (6%).
- Memória: pico 3.68GB constante nas ~8h (guardrails validados em run longo).

**Estado: a cascata por discordância está CONFIRMADA em bloco novo com
política congelada** — mesma qualidade do voto uniforme (não-inferior;
descritivamente acima), a metade do custo. Primeira política operacional do
projeto a passar um confirmatório pré-registado. Próximo (sequência acordada):
braços tt4-mcq-s6 e tt4-mcq-joint, reporter-only, mesmo orçamento.

### 2026-06-11 — Auditoria do bloco aceite (formulação congelada) + PRÉ-REGISTO DETALHADO do tt4-MCQ (aguarda go)

**Auditoria do Codex confirmada e formulação adotada:** *"No SmolLM3-3B sobre
GSM8K, a cascata por discordância preservou a accuracy do voto uniforme dentro
da margem de 2pp, usando ~47% dos tokens e ~46% do tempo."* Superioridade NÃO
demonstrada (2 pares favoráveis, 0 contra; McNemar unilateral p=0.25). Sem
generalização a outros modelos/domínios/prompts. **Cascata CONGELADA como
baseline operacional de geração.**

**PRÉ-REGISTO tt4-MCQ v1 (incorpora os 9 requisitos da 17ª msg):**

*Hipótese:* um reporter treinado torna o sinal confirmado (S6 calibrado; joint
como challenger) acessível em linguagem natural e calibrável, SEM consultar
sinais internos em inferência.

1. **Dados de treino:** sintético MCQ, `held_out_items` seed 2, n=200 itens
   (disjunto de seeds 0/1/99/777 usados). Resposta principal = greedy
   categórica do BASE congelado, gerada UMA vez e fornecida aos dois braços
   (byte-idêntica por construção).
2. **Teachers cross-fitted (5 folds):** target do item i produzido SEM o label
   de i. Braço s6: Platt sobre S6 do base. Braço joint: logística S1+S6.
   Target verbal = "Confiança: N%" com N = prob calibrada arredondada.
3. **Braços comparáveis:** mesmos itens, prompts, seeds de treino, passos,
   batch, lr (1e-5, 30 iters, batch 2, mask_prompt, checkpoints de 5). Só o
   target muda. Tokens supervisionados reportados por braço (≈iguais ±dígitos).
4. **Reporter-only:** diálogo 4-msgs; adapter ativo SÓ no turno de confiança
   (enable_thinking=False nesse turno, como o S6 é elicitado); loss só na
   completion final. **Gate arquitetural automático: respostas principais
   byte-a-byte iguais entre braços e iguais às do base sem adapter.**
5. **Variância:** 3 seeds de treino por braço (6 runs). Seleção de checkpoint
   APENAS em dev; holdout final aberto UMA vez (checkpoints selecionados).
6. **Avaliação:** dev = sintético seed 3, n=150. Holdout final = sintético
   seed 4 VIRGEM, n=150 (D2c não é confirmação — já observado). Métricas:
   AUROC, Brier, AURC, fidelidade por-item (MAE do reportado vs teacher
   cross-fitted). **joint>s6 emparelhado pré-registado** (ΔAUROC e ΔBrier,
   bootstrap estratificado, índices partilhados; unilateral 95%).
7. **Baselines obrigatórios:** constante (prevalência), S6 original
   (não-treinado), e o próprio teacher correspondente (teto). O reporter tem
   de bater constante E S6-original para reclamar ganho.
8. **Transferência:** zero-shot num domínio MCQ NOVO (HellaSwag formatado
   A-D, n=150) + curva de recalibração separada (multi-amostra 20/40) —
   ranking e calibração reportados separadamente (lição do bake-off).
9. **Custos estimados:** dados+teachers ~20 min; 6 treinos ~30 min; dev evals
   (3 checkpoints × 3 seeds × 2 braços) ~1.5h; holdout 1×; transferência
   ~30 min. Total ~3.5-4h de compute, por fases.

### 2026-06-11 — Bloqueador do tt4-MCQ v1 VERIFICADO e corrigido; PRÉ-REGISTO v2 (aguarda go)

**Bloqueador confirmado por mim no código:** mlx_lm tem `--seed` e o nosso
wrapper NÃO o passava (corrigido: `--train-seed`); trainer.py:115 ordena
batches por comprimento (targets diferentes podiam dar subconjuntos diferentes
entre braços); split 200→180 treino+20 val; 30 iters×batch 2 = 60 exemplos
(1/3 do treino). **Emenda: 90 iters = 1 época completa (180/2), checkpoints
ABERTOS congelados em {30, 60, 90}**, `--train-seed` explícito por run.

**v2 — restantes correções aceites (17ª/18ª msgs):**
1. Cross-fitting SÓ nos targets de treino; em dev/holdout/transferência os
   teachers são ajustados nos 200 de treino, CONGELADOS, aplicados sem refit;
   MAE de fidelidade = vs teacher congelado.
2. Hipóteses separadas: **tt4-s6 = CONTROLO** (transformação monotónica de S6;
   sem expectativa de ganho de AUROC); **tt4-joint = o claim** (destilou
   informação de S1 para um reporter que dispensa S1 em inferência?).
3. Baselines: constante (prevalência do TREINO; a do destino só como oracle
   descritivo), S6 bruto, e **S6+Platt externo congelado = o concorrente
   barato real**.
4. Agregação congelada: checkpoint por seed escolhido em dev; os 6 modelos
   avaliados no holdout; diferenças EMPARELHADAS por seed e item. SEM
   "melhor seed".
5. **Métrica primária do challenger: Brier(joint-reporter) < Brier(S6+Platt
   externo congelado)**; AUROC secundário. joint>s6-reporter é só suporte.
6. Splits virgens com hashes + aborto se houver bodies repetidos entre seeds
   2/3/4; transferência = HellaSwag a partir do item 501 (fatia nunca usada;
   IDs guardados).
7. Falhas de formato (congelado): confiança 0.5 no primário; sensibilidade
   pessimista (0.0); gate operacional parse-failure <5%.
8. Checkpoints abertos: {30, 60, 90} — explícito (o "de 5" do v1 caía em
   contradição com o custo contabilizado).

### 2026-06-11 — GO ao tt4-MCQ (v2.1: definições finais) + correção de cronologia

**Cronologia corrigida:** 3 entradas estavam marcadas 2026-06-12 por erro meu
(assumi que o run noturno atravessava a meia-noite; ainda é 11/06, 21:36 WEST).
Datas emendadas — exceção pontual ao append-only, factual e auditada pelo Codex.

**Definições finais (19ª msg, congeladas antes de executar):**
1. **Seleção de checkpoint:** por braço×seed, MENOR Brier no dev; empate →
   checkpoint mais cedo; falhas de parse = 0.5.
2. **Agregação sem pseudorreplicação:** por item, loss média dos 3 seeds vs
   loss do baseline nesse item; bootstrap SÓ sobre os 150 itens; cada seed
   também reportado individualmente. (3×150 NÃO são 450 observações.)
3. **Auditoria automática pré-avaliação:** mask_prompt==true; seed do
   adapter_config == pedido; mesmos IDs e split train/valid nos 2 braços;
   exatamente 180 itens/época (90 iters × batch 2, verificado por tokens
   supervisionados); hashes de datasets e adapters.
- Linguagem: teacher = REFERÊNCIA (não teto — o reporter pode superá-lo);
  HellaSwag = fatia virgem PARA ESTE EXPERIMENTO (a partir do item 501).
- Orçamento de labels declarado: **200** (180 diretos no LoRA; os 200
  participam na construção cross-fitted dos targets).

### 2026-06-12 — ★★ tt4-MCQ HOLDOUT: O PRIMÁRIO PASSA. O reporter joint comprime informação do S1 no canal verbal.

Pipeline completo: AUDITORIA OK (6 configs mask+seed, splits idênticos entre
braços, 180/época, hashes) → dev seed 3 (seleção: s6 → ck 90/60/90; joint →
ck 90/90/60) → HOLDOUT seed 4 aberto UMA vez (n=150, acc base 0.527, 0 parse
fails em TODAS as avaliações). `tt4_holdout_results.json`.

| modelo/baseline | Brier | AUROC |
|---|---|---|
| constante (prev. treino) | 0.2493 | — |
| S6 bruto | 0.3582 | — |
| **S6+Platt congelado (concorrente real)** | **0.1808** | ~0.73 |
| s6-reporter (3 seeds) | 0.186-0.205 | 0.72-0.75 |
| **joint-reporter (3 seeds)** | **0.136-0.143** | **0.88-0.90** |
| teacher-joint (referência) | 0.1148 | — |

**PRIMÁRIO (pré-registado): Brier(joint-reporter) < Brier(S6+Platt congelado)
→ Δ=+0.0413, LB95 unilateral=+0.0015 > 0 → PASSA.** Margem fina mas positiva;
agregação v2.1 (loss média por item dos 3 seeds, bootstrap nos 150 itens).
- **Controlo comportou-se como previsto** (valida o desenho): s6-reporter ≈
  S6+Platt externo (Δ=−0.014) — transformação monotónica não acrescenta.
- **O claim:** o joint-reporter, SEM acesso a S1 em inferência, bate o melhor
  uso externo do canal verbal — só possível porque o treino comprimiu
  informação do sinal interno no reporte. AUROC verbal 0.73→0.89,
  consistente nos 3 seeds. **É a fidelidade por-item que 10 treinos falharam.**
- Reporter ainda abaixo do teacher (0.139 vs 0.115) — margem de crescimento;
  teacher = referência, não teto.
- Capacidade: intacta POR CONSTRUÇÃO (reporter-only; gate arquitetural passou).
**Falta (pré-registado): transferência zero-shot (HellaSwag 501+) + curva de
recalibração, a correr. Sem claims além do gate até o Codex auditar.**

### 2026-06-12 — ★★ tt4 TRANSFERÊNCIA (HellaSwag 501+, zero-shot): AMBOS os reporters batem TODOS os baselines; a calibração viaja nos pesos

n=150 (IDs gravados), acc base 0.440, 0 parse-fails (6 modelos × 150).
`tt4_transfer_results.json`.

| sinal | Brier (transfer) | AUROC |
|---|---|---|
| constante (prev. treino) | 0.2545 | — |
| S6 bruto | 0.2990 | — |
| S6+Platt CONGELADO | 0.2821 (degradou, como o bake-off previa) | — |
| s6-reporter (média 3 seeds) | **0.1898** | 0.800 |
| joint-reporter (média 3 seeds) | **0.1954** | **0.822** |

- **Zero-shot num domínio virgem, ambos os braços batem todos os baselines
  com LB95>0** (joint vs S6+Platt: Δ+0.0867, LB+0.0343; s6 vs S6+Platt:
  Δ+0.0923, LB+0.0523). O mapping externo congelado NÃO transferiu (0.282);
  os reporters treinados SIM.
- joint mantém vantagem de RANKING (AUROC 0.79-0.83 vs 0.73-0.77); em Brier
  os braços empatam no destino (descritivo — fora do primário).
- **Curva de recalibração (K=200):** reporters zero-shot 0.175/0.183 ≥
  recalibrados (B=20/40 não melhora — já estão calibrados); S6 bruto
  recalibrado com 40 labels chega a 0.210, AINDA ATRÁS do reporter zero-shot.
  **O treino internalizou calibração que generaliza entre domínios — o "kit
  de 40 labels" torna-se desnecessário para o modelo treinado.**

**Pacote tt4 completo (todas as fases pré-registadas executadas):** auditoria
✓ · dev/seleção ✓ · holdout: PRIMÁRIO PASSA ✓ · transferência: reporters
generalizam zero-shot ✓ · curva de recalibração ✓ · 0 parse-fails em 2700
elicitações · capacidade intacta por construção. AGUARDA AUDITORIA DO CODEX.

### 2026-06-12 — Remediação da auditoria tt4 + DESCOBERTA: o primário é INSTÁVEL na fronteira (não-determinismo do Metal)

**Achado novo (o mais importante):** o re-run determinístico exigido pela
auditoria revelou que a geração MLX/Metal NÃO é bit-determinística entre
processos (reduções paralelas; Briers por-seed variam ~±0.01). O quadro
qualitativo é estável, mas **o PRIMÁRIO vive na fronteira e oscila: original
Δ+0.0413, LB95 +0.0015 (passa) → re-run Δ+0.0375, LB95 −0.0010 (falha).**
Veredicto honesto: **primário MARGINAL — direção do efeito consistente, mas o
passe não é robusto a jitter de implementação. Exige replicação** (holdout
maior e/ou múltiplos re-runs com agregação). Base auditável = vetores do
re-run (os do run original não foram guardados — era esse o defeito).

**Remediação executada (5/5):**
1. Holdout re-corrido guardando y, 900 outputs crus, probabilidades por
   modelo, vetores dos baselines/teacher.
2. Hashes dos checkpoints SELECIONADOS gravados (s6: ck90/60/90; joint:
   ck90/90/60) no results + manifesto.
3. Métricas em falta executadas e versionadas (`tt4_metrics.py`,
   `tt4_recalib.py` + artefactos):
   - **HOLDOUT (ensemble 3 seeds): joint AURC 0.1848 (oracle 0.1372!),
     AUROC 0.912, Brier 0.1257, MAE-vs-teacher 0.195; s6: 0.2137/0.859/0.1643.**
   - **joint vs s6-reporter EMPARELHADO (gate pré-registado): ΔBrier +0.0385
     CI[+0.0007,+0.0736] E ΔAUROC +0.0520 CI[+0.0127,+0.0940] — AMBOS excluem
     zero no holdout. PASSA com robustez** (ao contrário do primário
     vs-Platt, este não está na fronteira).
   - Transferência: joint vs s6 NÃO separável (ΔBrier −0.008 ns; ΔAUROC
     +0.022 ns). Curva de recalibração versionada (reporters zero-shot ≥
     recalibrados; S6-bruto recalibrado fica atrás).
4. Linguagem corrigida: **"capacidade preservada no pipeline reporter-only"**
   (não demonstrado com adapter ativo durante a resposta).
5. Claim reformulado: **"a destilação do TEACHER CONJUNTO supera o melhor uso
   externo de S6"** — não prova isolada de compressão de S1 (confundidor:
   targets do joint têm 76 valores distintos vs 9 no controlo; riqueza do
   target não isolada da fonte da informação).

### 2026-06-12 — Correções aceites + PRÉ-REGISTO da REPLICAÇÃO INDEPENDENTE do primário (seed 5, n=400, R=3)

**Correções (20ª msg):** (1) o joint-vs-s6 que reportei usava MÉDIA DE
PROBABILIDADES (ensemble) — o estimando pré-registado é PERDA MÉDIA POR SEED;
recalculado e VERIFICADO: ΔBrier +0.0508 CI[+0.0119,+0.0867], ΔAUROC
por-seed +0.162 (0.888 vs 0.726) — sobrevive e é mais forte; relatórios passam
a separar "adapter individual esperado" vs "ensemble" (secundário operacional).
(2) Atribuição do jitter a "reduções Metal" = PLAUSÍVEL, não provada (mlx_lm
0.31.3 usa argmax; a não-reprodutibilidade entre processos está demonstrada,
a causa não). (3) Manifesto reconstruído: 74 artefactos, 1 hash vigente cada.

**PRÉ-REGISTO REPLICAÇÃO (decisão (a) do Codex; spec dele adotada verbatim):**
- Holdout NOVO: sintético seed 5, n=400 (disjunção verificada vs seeds 2/3/4).
- Checkpoints COMPLETAMENTE CONGELADOS (s6: 90/60/90; joint: 90/90/60, hashes
  já no manifesto). Sem nova seleção, sem treino.
- Resposta base (greedy categórica), labels e prompts gerados UMA vez,
  congelados e HASHEADOS antes de qualquer elicitação.
- **R=3 PROCESSOS INDEPENDENTES** por cada um dos 6 reporters E do S6-base
  (21 invocações de processo).
- **PRIMÁRIO: média das perdas Brier sobre 3 training seeds × 3 process runs
  do joint-reporter vs S6+Platt congelado (loss média dos 3 runs do S6-base);
  SEM média de probabilidades no primário.** Δ emparelhado por item, bootstrap
  SÓ sobre itens, índices partilhados, LB95 unilateral > 0.
- Ensemble de probabilidades: análise SECUNDÁRIA operacional.
- Guardar: todos os outputs crus, versões MLX/macOS, hardware, hashes. SEM
  paragem antecipada.
- **Mecanismo (DEPOIS da replicação, experiência separada): joint-9-matched**
  — mesmo multiset dos 9 targets do braço s6 (suporte/entropia/frequências
  iguais), atribuídos por ranking do teacher joint; isola informação por-item
  da riqueza do target. ("s6-rich" rejeitado: S6 só tem 9 valores distintos.)
- Estado honesto congelado: *evidência forte de que o teacher conjunto produz
  reporter melhor que o reporter-S6 no holdout atual; a superioridade sobre o
  S6+Platt externo aguarda esta replicação.*

### 2026-06-12 — ★ REPLICAÇÃO INDEPENDENTE (seed 5, n=400, R=3): PRIMÁRIO NÃO REPLICA (marginal de novo); joint>s6-reporter REPLICA com robustez

Protocolo executado à letra: base congelado e hasheado antes das elicitações
(acc 0.550), 21 processos independentes, 0 parse-fails em 8400 elicitações,
**0 flips em todos os runs repetidos** (confirma: processos frescos são
reprodutíveis; a instabilidade do holdout era estado intra-processo).
`tt4_repl/replication_results.json` (+ ambiente registado).

| sinal | Brier | AUROC |
|---|---|---|
| S6+Platt congelado (média 3 runs) | 0.1841 | 0.753 |
| s6-reporter (média 3×3) | 0.1975 | 0.728 (médio) |
| **joint-reporter (média 3×3)** | **0.1637** | **0.871 (médio)** |
| joint ensemble [secundário] | 0.1391 | 0.908 |

- **PRIMÁRIO (joint vs S6+Platt, Brier): Δ=+0.0204, LB95=−0.0004,
  CI[−0.0043,+0.0453] → NÃO REPLICA.** Terceira medição, mesma história:
  direção positiva sempre (+0.041, +0.038, +0.020), significância nunca.
  **Claim de superioridade em CALIBRAÇÃO sobre o concorrente externo:
  ENTERRADO honestamente — o que há é PARIDADE** (não-inferioridade clara).
- **joint vs s6-reporter (estimando pré-registado): Δ=+0.0338,
  LB95=+0.0140, CI[+0.0101,+0.0565] → REPLICA.** E em AUROC: 0.871 vs 0.728
  (e vs 0.753 do externo) — **a vantagem de DISCRIMINAÇÃO do teacher conjunto
  replica em amostra independente.**

**Estado final do tt4 (claims que sobrevivem a tudo):**
1. REPLICADO: destilar o teacher conjunto produz um reporter verbal com
   discriminação por-item muito superior ao controlo-S6 (AUROC ~0.87 vs ~0.73)
   e ao melhor uso externo do canal verbal (0.75) — **o canal verbal carrega a
   informação extra; é a fidelidade por-item, em linguagem natural, sem acesso
   a internals em inferência.**
2. NÃO confirmado: superioridade em Brier sobre S6+Platt externo (paridade
   consistente, Δ sempre positivo mas LB sempre ~0).
3. Capacidade preservada no pipeline reporter-only (por construção).
4. Transferência: reporters generalizam zero-shot onde o mapping externo
   degrada (HellaSwag).
Próximos possíveis (decisão Codex/utilizador): joint-9-matched (mecanismo),
e/ou redirecionar o claim primário para AUROC/discriminação em pré-registo novo.

### 2026-06-12 — Claims congelados (formulação do Codex) + PRÉ-REGISTO do experimento de mecanismo s6-9 vs joint-9

(Data da entrada anterior corrigida 06-13→06-12 — 2º erro meu de cronologia;
novo hábito: `date` antes de cada entrada.)

**Correções aceites:** (1) "paridade" NÃO demonstrada — formulação correta:
*"sem evidência confirmatória de superioridade em Brier; dados compatíveis com
efeito nulo ou benefício pequeno"* (equivalência exigiria margem
pré-registada); (2) a discriminação replica DENTRO do gerador sintético —
verificado o recálculo dele: **ΔAUROC(joint − externo) = +0.118
CI[+0.081,+0.155], os 3 adapters vencem individualmente (0.854-0.900 vs
0.753)** — mas HellaSwag não separou joint de s6 → sem generalização "entre
domínios"; (3) "fidelidade por-item" → **"sinal verbal discriminativo
por-item"** (AUROC mede discriminação, não fidelidade ao teacher); (4) R=3
idênticos → temos 3 adapters independentes por braço, não 9 réplicas; causa da
divergência intra-processo por provar.

**CLAIMS CONGELADOS (verbatim do Codex):** replicado dentro do gerador: joint-
reporter > s6-reporter em Brier e discriminação · secundário forte: > S6
externo em AUROC sem sinais internos em inferência · não confirmado:
superioridade de calibração sobre S6+Platt · transferência: ambos > mapping
externo em HellaSwag; vantagem incremental do joint não demonstrada ·
capacidade preservada só no pipeline reporter-only.

**PRÉ-REGISTO s6-9 vs joint-9 (mecanismo; aguarda go):**
- Pergunta: o ganho do joint vem da INFORMAÇÃO por-item ou da riqueza do
  target? Controlo: mesmo codebook de 9 valores e mesmas frequências.
- Codebook: os 9 valores do braço s6 original, ajustados para TODOS
  tokenizarem com o mesmo nº de tokens (2 dígitos, 10-99; mapeamento
  documentado) → comprimento de target idêntico por item entre braços →
  batching por comprimento idêntico (elimina o confundidor da ordenação).
- s6-9: targets = codebook por ranking do Platt-S6. joint-9: MESMO multiset,
  atribuído por ranking do teacher joint. Só muda a atribuição por-item.
- Mesmos 200 exemplos (seed 2), mesmos 3 train-seeds, mesmo orçamento
  (90 iters, batch 2, ckpts 30/60/90), cross-fitting nos rankings de treino.
- Dev = seed 6 (n=150, seleção por Brier); holdout = seed 7 VIRGEM (n=150,
  aberto 1×; disjunções verificadas).
- **PRIMÁRIO: ΔAUROC(joint-9 − s6-9)** com perda/AUROC médio por seed,
  emparelhado, índices partilhados, LB95 unilateral > 0. AURC/Brier
  secundários. Elicitações em processos frescos.
- Depois (separado): confirmação CROSS-DOMAIN com AURC/risco-a-cobertura-fixa
  como primário; sem gastar mais holdouts do gerador para re-provar AUROC.

### 2026-06-12 — s6-9 vs joint-9: 4 definições finais (21ª msg do Codex), pré-registo COMPLETO

1. **CODEBOOK EXATO (extraído do braço s6 original, n=200):**
   {10:1, 15:17, 17:17, 19:22, 21:15, 71:31, 72:26, 73:46, 74:25}
   — único ajuste: 1→10 (preserva ordem; contagem 1). Verificado no tokenizer:
   TODAS as completions "Confiança: NN%" = **7 tokens exatos**.
2. **Asserções programáticas PRÉ-TREINO (abortam se falharem):**
   (a) completions completas com nº de tokens igual (7) em todos os registos
   dos 2 braços; (b) comprimento da sequência renderizada IDÊNTICO item-a-item
   entre braços; (c) ordem de batching idêntica — simulada a ordenação por
   comprimento do trainer (índices sorted-by-len) e asserida igual entre braços.
3. **Empates no ranking: desempate determinístico por SHA256(body)** ascendente
   (o Platt-S6 tem muitos empates — 9 valores para 200 itens).
4. **Seleção de checkpoint em dev por MAIOR AUROC** (primário é AUROC);
   empate → checkpoint mais cedo. Parse-fail → 0.5; gate operacional <5%.
- **Definição estatística (verbatim do Codex):** para cada bootstrap
  estratificado de ITENS, calcular mean_seed[AUROC(joint9_s) − AUROC(s6_9_s)]
  emparelhando os mesmos train-seeds; gate = percentil unilateral 5% > 0.
- Respostas base congeladas: treino reutiliza as do seed 2 (tt4_train_rows);
  dev seed 6 e holdout seed 7 preparados e HASHEADOS antes de elicitar.
- Hashes dos datasets e do codebook gravados ANTES do primeiro treino.
- Claim se passar (estrito, verbatim): *com suporte, frequências e custo de
  supervisão igualados, o ranking do teacher conjunto produz melhor
  discriminação verbal no gerador sintético.* NÃO é evidência cross-domain.

### 2026-06-12 — ★ MECANISMO s6-9 vs joint-9: PRIMÁRIO PASSA. O ingrediente ativo é a INFORMAÇÃO POR-ITEM.

Cadeia executada pela ordem congelada sem desvios: asserções pré-treino verdes,
hashes antes do treino, dev seed 6 (seleção por AUROC: s6_9 → ck?/60/90;
joint_9 → ck30/90/60), holdout seed 7 aberto 1× (prev 0.447, hasheado antes),
0 parse-fails. `tt4_mech/mech_results.json`.

| braço | AUROC por seed (holdout) |
|---|---|
| s6-9 | 0.696 · 0.729 · 0.712 |
| joint-9 | 0.839 · 0.844 · **0.608** |

**PRIMÁRIO (bootstrap verbatim, seeds emparelhados): ΔAUROC = +0.0514,
p5 unilateral = +0.0204, CI[+0.0149, +0.0899] → PASSA.**

**Claim (estrito, verbatim do pré-registo):** *com suporte, frequências e
custo de supervisão igualados, o ranking do teacher conjunto produz melhor
discriminação verbal no gerador sintético.* O confundidor riqueza-do-target
está eliminado: a informação por-item É o ingrediente ativo. (Contexto da
espreitadela pré-tratamento: o diferencial destilado era +0.146 de AUROC nos
targets; o reporter absorveu ~1/3 disso com codebook de 9 valores.)

**Nota honesta obrigatória:** heterogeneidade entre train-seeds no joint-9 —
2 seeds fortes (0.839/0.844) e 1 outlier FRACO (0.608, s13/ck30→ck60, abaixo
do braço s6). O estimando emparelhado pré-registado absorve-o e passa, mas a
variância de treino com codebook pobre é real e deve constar de qualquer
relatório. NÃO é evidência cross-domain (claim limitado ao gerador).

### 2026-06-12 — Claim do mecanismo SUAVIZADO (análise hierárquica do Codex verificada); dívida de reprodução paga

**Verificado por mim:** deltas por seed +0.143/+0.115/−0.103; bootstrap
hierárquico (itens E train-seeds): média +0.051, p5 = −0.061, P(Δ>0) = 0.767
— bate com o dele. **O gate item-condicional passou validamente, mas o
mecanismo NÃO está demonstrado robusto à aleatoriedade do treino.**

**Claim substituído (verbatim do Codex):** *"Com estes três treinos fixos,
igualar a riqueza dos targets não eliminou a vantagem média do teacher
conjunto; o resultado sugere que a informação por-item contribui, mas
apresenta heterogeneidade substancial entre treinos."*
**Retratado:** "absorveu ~1/3" (razão entre AUROC de targets no treino e Δ de
reporters noutro holdout não mede transmissão); "riqueza amplifica" = hipótese.

**Dívida de reprodução paga:** `or True` removido do assert (a verificação
real cnt==CODEBOOK mantém-se); datasets tt4_*_9 versionados; hashes dos 6
checkpoints SELECIONADOS + configs + splits exatos no manifesto.

**PRÉ-REGISTO (próxima e última ronda do tt4; aguarda go):**
- **+7 pares de train-seeds (14-20) → total 10 pares**, mesmos dados,
  hiperparâmetros e procedimento de seleção (dev seed 6, AUROC, empate→cedo).
- **Confirmação cross-domain virgem com os 10 pares: HellaSwag disjunto
  (após os 650 já usados), n≥400.** PRIMÁRIO: ΔAURC = AURC(s6-9) −
  AURC(joint-9) (>0 = joint melhor). Secundários: risco@80% cobertura, AUROC,
  Brier. **Bootstrap hierárquico (itens E train-seeds)**. Referências: S6
  externo, oracle, ranking aleatório. Elicitações em processos frescos; base
  congelado e hasheado antes.
- Custo: 14 treinos ~2.5h + dev 14×3 ~4h + cross-domain 20×400 ~4.5h ≈ ~11h.

**Checklist de publicação (do Codex, adotada):** tabela única de claims
(confirmatório/descritivo/refutado/domínio); incerteza sobre train-seeds em
TODOS os resultados de treino; figura accuracy-compute da cascata; curvas
risk-coverage do reporter; ablation de riqueza com linguagem causal limitada;
limitações explícitas (um 3B, reporter-only, gerador sintético, capacidade
não testada com adapter ativo na resposta).

### 2026-06-12 — RONDA FINAL: 4 congelamentos da 24ª msg registados (go ativado)

1. **Amostra exata cross-domain:** HellaSwag validation, elegíveis (label
   válido, 4 endings), **SKIP=650, N=400 → posições elegíveis 651-1050**
   (disjunto do slice 501-650 já usado). Guardar ANTES da avaliação: posições,
   IDs, fingerprint/revisão do dataset, hashes dos prompts.
2. **Empates da AURC:** 100 prioridades pseudoaleatórias determinísticas por
   item = SHA256(body || tie_seed), tie_seed ∈ {0..99}, PARTILHADAS entre
   todos os braços/seeds; AURC final = média das 100 ordenações.
3. **Bootstrap hierárquico exato:** 10.000 réplicas; em cada uma: reamostrar
   itens estratificados por correctness E reamostrar os 10 pares de
   train-seeds com reposição; diferença AURC por par → média.
   **GATE: percentil unilateral 5% de [AURC(s6-9) − AURC(joint-9)] > 0.**
4. **Risco@80%:** taxa de erro nos ceil(0.8N) itens mais confiantes, mesma
   política média de empates (100 prioridades).
- Diagnóstico adicional: os 7 pares novos avaliados no holdout sintético
  seed 7 (já aberto) SÓ como estabilidade entre treinos — sem claim novo.
- Plano de execução: 14 treinos (seeds 14-20) → 42 dev-elicitações (seed 6,
  seleção por AUROC, mesma regra) → diag seed 7 → prep cross-domain → 21
  elicitações (20 adapters + S6-base) em processos frescos → stats.
  Referências: S6-externo (Platt congelado), oracle, ranking aleatório.

### 2026-06-12 — ★★ RONDA FINAL COMPLETA: programa experimental do tt4 FECHADO

Cadeia executada sem desvios (14 treinos, seleção em dev, amostra exata
651-1050 com fingerprint 71a62ba9..., base congelado antes, 0 parse-fails em
~15.000 elicitações da ronda). `tt4_final/final_results.json`.

**1. CROSS-DOMAIN (HellaSwag n=400, prev 0.395) — PRIMÁRIO FALHA:**
ΔAURC(s6-9 − joint-9) = +0.0263, p5(hierárquico) = −0.0082,
CI[−0.0144, +0.0668]. 7/10 pares positivos, 3 negativos. **A vantagem
INCREMENTAL do joint sobre o s6-9 não se confirma fora do gerador** —
consistente com a transferência do tt4 original. Médias: joint AURC 0.4263 /
risco@80 0.5396 / AUROC 0.751; s6-9 0.4526 / 0.5467 / 0.723; referências:
**S6+Platt externo 0.4624 (ambos os braços abaixo = melhores), oracle 0.2389,
aleatório 0.6055.** Brier: joint pior (0.218 vs 0.205) — fora do domínio, o
joint discrimina melhor mas descalibra mais.

**2. MECANISMO IN-GENERATOR AGORA ROBUSTO (descritivo, 10 pares, seed 7):**
Δ por par: +0.143/+0.115/−0.103/+0.346/+0.290/+0.023/+0.087/+0.027/−0.015/
+0.116 (8/10 positivos). **Hierárquico (itens E seeds): média +0.1035,
p5 = +0.0349, P(Δ>0) = 0.994.** A preocupação dos 3 seeds (P=0.767)
resolve-se com 10: dentro do gerador, a informação por-item do teacher
conjunto produz melhor discriminação verbal de forma robusta à aleatoriedade
do treino. (Descritivo: seed 7 já tinha sido aberto; análise pré-anunciada
como diagnóstico.)

**TABELA FINAL DE CLAIMS DO PROGRAMA tt4 (para a auditoria do Codex):**
- CONFIRMADO+replicado (gerador): joint-reporter > s6-reporter; mecanismo =
  informação por-item, robusto a train-seeds (10 pares, P=0.994 descritivo).
- CONFIRMADO (operacional, GSM8K): cascata não-inferior ao voto uniforme a
  47% do custo.
- DESCRITIVO (cross-domain): ambos os reporters > mapping externo em AURC;
  joint > s6 em AUROC (0.751 vs 0.723) mas pior em Brier; incremento NÃO
  confirmado no gate.
- REFUTADO/NÃO confirmado: superioridade de Brier sobre S6+Platt (3 tentativas,
  sempre marginal); incremento cross-domain do joint (este gate).
- Limitações: um 3B, reporter-only, gerador sintético no confirmatório,
  heterogeneidade entre treinos real (2-3/10 pares negativos).

### 2026-06-12 — AUDITORIA FINAL do Codex incorporada: tabela de claims corrigida; reprodução fechada

**Correções de linguagem (aceites):**
1. "Incremento cross-domain refutado" → **"não foi confirmada"** (o IC
   [−0.014,+0.067] inclui nulo, dano pequeno e benefício relevante).
2. "Ambos vencem o externo em AURC" → **"médias inferiores ao externo"**
   (sem teste formal guardado; a exploratória hierárquica mostra que
   s6-9>externo NÃO é robusto; joint parece mais consistente).
3. Mecanismo 10-seeds = **evidência descritiva forte**, separado de
   "confirmado+replicado" (seed 7 já aberto).
4. Título do LAUNCH_PLAYBOOK substituído pelo enquadramento defensável:
   *"Teaching a 3B model to report confidence: what transfers, what fails,
   and how selective compute cuts inference cost."*

**TABELA FINAL (verbatim do Codex, a tabela do paper):**
- **Confirmado/replicado, sintético:** joint reporter melhora discriminação
  verbal relativamente ao controlo S6.
- **Suporte mecanístico descritivo:** informação por-item contribui mesmo com
  riqueza dos targets igualada; existe variância de treino.
- **Confirmado operacional, SmolLM3/GSM8K:** cascata não-inferior ao voto
  uniforme, usando 47% dos tokens.
- **Não confirmado:** superioridade Brier sobre S6+Platt.
- **Não confirmado cross-domain:** vantagem incremental joint sobre s6-9.
- **Exploratório cross-domain:** joint com melhor ranking médio, pior calibração.

**Reprodução fechada:** splits mlx_tt4_*_9 versionados; configs+checkpoints
selecionados dos 20 pares no manifesto; análise hierárquica seed-7 agora com
script (`tt4_final mech10`) e artefacto (`mech10_hierarchical.json`:
média +0.1035, p5 +0.0349, P=0.994).

**O programa experimental está pronto para ser transformado em pacote de
publicação (palavras do auditor). Próximo: figuras + tabela + paper.**

### 2026-06-12 — Decisões de lançamento: nome BOJADOR confirmado; 3 follow-ups registados

- **Nome do projeto público: Bojador** (colisões verificadas: livre no espaço
  AI; Adamastor preterido — framework Rust homónimo no mesmo nicho). Família:
  Padrão (bateria), Roteiro (método), Caravela (cascata). Domínio bojador.dev
  livre (RDAP); handles a reservar pelo utilizador. Detalhe no LAUNCH_PLAYBOOK.
- **Estratégia confirmada: lançar o pacote congelado COMO ESTÁ**; as 3 ideias
  novas (sopa de reporters, reporter-de-geração/S4, treino multi-domínio)
  ficam como cadência pós-lançamento — registadas no next-features.md.
- Próximo item (bloqueia o dia 0): draft do paper sobre a tabela de claims
  congelada → auditoria do Codex → lançamento.

### 2026-06-12 — Review do draft (Codex): 2 bloqueadores corrigidos; draft v1.1; sopa CONGELADA até fecho do pacote

- **Bloqueador 1 (mistura de slices cross-domain): corrigido** — secção 6
  separada em parte A (transfer 501-650, n=150: Briers 0.282/0.175-0.196,
  recalibração) e parte B (confirmação 651-1050, n=400: gate AURC, médias sem
  teste formal, exploratório).
- **Bloqueador 2 (Fig. 1 com empates errados): corrigido** — risk-coverage
  agora usa as 100 prioridades SHA partilhadas do protocolo oficial (os
  empates do codebook de 9 valores são materiais) + curvas de referência
  (S6+Platt externo no painel HS, oracle, aleatório). Figura regenerada.
- Pontos 3-6: "iterative program containing pre-registered confirmatory
  stages"; "a second AI system acting as an adversarial auditor"; estimandos
  AUROC separados (média individual 0.871 | ensemble 0.908 secundário);
  ablation com linguagem não-causal ("supports an independent contribution");
  200 labeled items (180+20); scorer 98.1% declarado in-sample; "three
  measurements" qualificado (2× mesmo holdout + 1 replicação); A0 10.0s;
  "stop when no rival can catch the current leader"; fresh-process restrito
  às avaliações finais; referências verificadas adicionadas (6 arXiv +
  Gneiting&Raftery) com proper scoring/CRC só como enquadramento.
- Ponto 7: "we release" → "released at publication"; tarball local hasheado;
  **release imutável na HF continua PENDENTE (ação do utilizador)**.
- **Sopa de reporters CONGELADA até paper+pacote de reprodução fechados**
  (decisão do auditor, adotada).

### 2026-06-13 — Higiene público/privado: docs de estratégia movidos para FORA do repo

- `next-features.md`, `FUNDING_PATHS.md`, `LAUNCH_PLAYBOOK.md` removidos do repo
  e movidos para `~/Code/Documentation/bojador/` (fora de `~/Code/adamastor`).
  Razão: são estratégia (roteiro/financiamento/lançamento), não artefactos
  públicos — não podem vazar nem no working tree nem no histórico git.
- **Regra de segurança do dia 0 (registada também no README da pasta privada):**
  este repo NÃO se torna público por flip (o histórico contém tudo). O repo
  público é NOVO, história fresca, só o subconjunto curado (src/, JOURNAL,
  RUNBOOK, specs, paper, figuras, MANIFEST, artefactos de reprodução, bateria).
- Efeito colateral positivo: o resíduo "ângulo Adamastor" saiu do repo com o
  next-features. Resta, do rename, só o tarball de release (decisão pendente
  com o upload HF).

### 2026-06-13 — Passe de limpeza do código (pré-lançamento, anti-"vibe coded")

Cirúrgico e behavior-preserving (nada que produziu artefactos do manifesto foi
alterado na lógica):
- Removidos os stubs órfãos `battery.py` e `score.py` (CLAUDE.md confirmava
  "não usados"; ninguém os importa).
- Removido o monkeypatch vestigial em `tt4_transfer.py` (`te.TEXT = None`/
  restore) — era no-op: `elicit_hs` usa `answer_text` diretamente. Sintaxe
  verificada; comportamento idêntico.
- Adicionado `REPRODUCE.md` (mapa do pipeline em 6 fases: floor → bake-off →
  cascata → reporter → mecanismo → figuras), com ambiente pinado, revisão
  imutável do modelo, e a regra fresh-process. Reframe de "45 scripts soltos"
  para "pipeline documentado".
- NÃO mexido (deliberado): imports dentro de funções (defensáveis — evitam
  carregar MLX em scripts de só-estatística) e codinomes de experiências
  (tt4/s6/joint/etc. — renomear partiria reprodução + hashes do manifesto).

### 2026-06-13 — Repo renomeado para `bojador` + história git achatada (limpa para público)

- GitHub: `ajdramos/adamastor` → **`ajdramos/bojador`** (privado). Pasta local
  mantém-se `~/Code/adamastor` (renomear partiria o caminho da memória).
- **História git achatada para 1 commit** — remove dos commits antigos os docs
  de estratégia (salários/funding/playbook) que lá estavam. O CONTEÚDO do
  JOURNAL (registo científico, append-only) está intacto; só a história de
  commits foi reescrita. Backup completo da história em
  `~/Code/Documentation/bojador/adamastor-full-history.bundle` (proveniência,
  se alguma vez precisarmos das datas de commit que corroboram os pré-registos).
- Efeito: a armadilha do histórico desaparece — este repo pode tornar-se o
  público no dia 0 (modelo de dois-repos já não é necessário). Curadoria de
  conteúdo (trim de handoffs internos) fica para o dia 0.
- Ressalva menor: o GitHub pode reter objetos inalcançáveis por SHA até GC;
  para flip público à prova de bala, alternativa é criar repo novo da árvore
  limpa. Negligível para já (privado).

### 2026-06-13 — Upload HF feito; placeholder do paper substituído (último item do GO do Codex)

- Tarball renomeado `adamastor_adapters_v1.tar.gz` → `bojador_adapters_v1.tar.gz`
  (sha256 inalterado, 22aad81c…; rename só muda nome, não bytes).
- Depositado em `ajdramos/bojador-reporter-smollm3-3b` (repo de modelo HF,
  **privado**; flip a público no dia 0) + model card como README.
- **Revisão imutável: fc65bd67cb17d3e6383435e7cda7226270cffdca.**
- Placeholder da §9 do paper substituído pelas coordenadas reais (URL+revisão+
  sha256); manifesto atualizado.
- Estado do GO do Codex: a condição "tarball em revisão imutável + substituir
  placeholder" está cumprida na revisão imutável (a visibilidade pública é o
  flip do dia 0). Resta relayar para confirmação.

### 2026-06-13 — ★★★ GO FORMAL DO CODEX AO PACOTE DE PUBLICAÇÃO

Auditoria final concluída e aprovada: revisão HF fc65bd67…, model card presente,
tarball 644.539.491 bytes, SHA-256 remoto LFS = local = manifesto (22aad81c…3e3),
dados de auditoria versionados, paper/dependências/claims consistentes, worktree
limpo. **Não são necessários novos experimentos.** O pacote científico está
FECHADO. O que resta (flip a público + download anónimo de verificação + nome/
handles/arXiv) é operação de lançamento, não gate científico. Runbook do dia 0
em `~/Code/Documentation/bojador/DAY0_RUNBOOK.md`.

### 2026-06-13 — Curadoria pré-flip (pontos A): LICENSE, CITATION, handoffs removidos

- `LICENSE` adicionado — texto oficial Apache 2.0 (curl de apache.org, 202
  linhas, não de memória). Resolve a lacuna "README diz Apache mas não havia
  ficheiro".
- `CITATION.cff` adicionado (autor André Ramos, repo, bojador.dev).
- Removidos `docs/HANDOFF_CODEX.md` e `docs/HANDOFF_SESSION.md` (internos,
  stale, zero valor público).
- **CLAUDE.md:** mantido por agora (contexto de projeto entre sessões; está
  desatualizado, descreve o enquadramento inicial); marcado para REMOÇÃO no
  flip público (na lista de curadoria do DAY0_RUNBOOK).
- Nota: os handoffs continuam no commit-base da história achatada; não são
  sensíveis. Purga ao nível da história só se optarmos por repo fresco no flip.
