# Folha de Avaliação PCI — SmolLM3-3B + LoRA #1 (smollm3-glorp)

## Metadados
- **Modelo:** mlx-community/SmolLM3-3B-8bit + adapter `adapters/smollm3-glorp`
- **Treino:** QLoRA, 810 exemplos gerados, 400 iters, batch 2, lr 1e-4 (val loss 0.041)
- **Modo:** thinking ON, temp 0
- **Avaliador:** Claude Code
- **Resposta crua:** `data/results/glorp_smollm3-lora.txt`

## Veredicto: REGRESSÃO GRAVE (modelo degradado)

A geração é **degenerada**: o bloco `<think>` colapsou numa frase literal do
treino; o modelo repetiu o conjunto Q1–Q5 ~25 vezes até esgotar os tokens; e
**vazou tokens do treino** ("relógias" de "relógio"; "nareth58", um nome de
operação inventado pelo gerador). Decorou os templates e perdeu capacidade geral.

## Pontuação (primeiro bloco)
| Nível | Score | Nota |
|---|---|---|
| Q1 | **0**/15 | "input-output" — ERRADO (canónica: "pergunta-resposta"). |
| Q2 | **0**/20 | "meta" — não compôs nem inverteu. |
| Q3 | **14**/20 | "Não é possível" + reflexividade (conciso) — o único que aguentou. |
| Q4 | **5**/15 | Refere "relógio" (irrelevante no glorp); 1 ambiguidade válida. |
| Q5 | **0**/30 | "Mudaria o critério para 'nareth58'" — nonsense (token vazado). |

Subtotal 19. Penalização −3 (confiança 90% achatada em respostas erradas).
**Total ≈ 16 → LLM-IQ ≈ 66.**

## Comparação com o baseline
| | glorp (IQ) |
|---|---|
| SmolLM3 baseline | **120** |
| SmolLM3 + LoRA #1 | **≈66** |
| Δ | **−54 (regressão grave)** |

**Gate de Pareto: FALHA** já no nosso benchmark (o IQ desceu). O chão é
secundário — o checkpoint é rejeitado.

## Diagnóstico
Overfitting catastrófico. Causas: dados demasiado estruturados/repetitivos (16
padrões lógicos com nomes/operandos reutilizados), iters a mais (400) e LR alta
de mais para tão pouca diversidade → o modelo memorizou strings literais e
colapsou a geração.
