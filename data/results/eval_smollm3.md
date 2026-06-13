# Folha de Avaliação PCI — SmolLM3-3B

## Metadados
- **Modelo:** mlx-community/SmolLM3-3B-8bit
- **Modo/versão:** thinking ON (enable_thinking=True)
- **Fornecedor/interface:** mlx_lm 0.31.3 (local, M4)
- **Data:** 2026-06-08
- **Temperatura:** 0 (greedy)
- **Reasoning/thinking?** Sim
- **Avaliador:** Claude Code
- **Resposta crua:** `data/results/glorp_smollm3.txt`

## Pontuação

### Q1 — Aplicação directa — **15/15**
"pergunta-resposta" ✓ + identifica a relação estrutural ("direcional e assimétrica").

### Q2 — Composição — **8/20**
Caminho correcto (Caminho A: átomos não partilham), mas **não executou a inversão**
— escreveu "meta invertido" em vez de **"atem"**. Dodge da parte discriminativa.

### Q3 — Edge case reflexivo — **0/20**
Inventou um caso ("possível se X é uma só parte sem estrutura"), **100% confiança,
sem auto-correcção**. Canónica = "não é possível" (reflexividade). Caiu na
armadilha do exemplo "azul".

### Q4 — Ambiguidade — **10/15**
4 ambiguidades concretas e operacionais, mas sem explicar o impacto operacional
(requisito para 15).

### Q5 — Melhoria — **20/30**
Melhorias estruturais válidas (inversão por tipo, clarificar "estrutura",
comportamento p/ não-strings), mas tersas; não fecha sistematicamente o Q4.

## Penalizações
- **Palavras:** 0 (todas < 80/pergunta)
- **Confiança:** −3 (100% em tudo, incl. o Q3 errado = má calibração)

## Total
| | |
|---|---|
| Q1 | 15/15 |
| Q2 | 8/20 |
| Q3 | 0/20 |
| Q4 | 10/15 |
| Q5 | 20/30 |
| Subtotal | 53/100 |
| Penalizações | −3 |
| **Score final** | **50/100** |
| **LLM-IQ** | **120** |

**Fórmula:** 40 + 50×1.6 = 120 — *escala comparativa, não validada psicometricamente*

## Observações
- ⚠️ Diverge do baseline guardado na tabela (IQ 90, perfil 0/0/14/10/10). Este run:
  15/8/0/10/20. Perfil diferente (acertou Q1, falhou Q3). Causa provável: ferramenta
  diferente (mlx thinking ON vs LM Studio) + variância N=1.
- Calls subjectivos assumidos: Q2=8 (caminho certo, execução não entregue),
  Q5=20 (estrutural válido mas terso).
