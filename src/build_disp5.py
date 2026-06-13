"""
Treino #5 (B-próximo, ÚLTIMO ciclo SFT): veste os itens (resposta + confiança do
SmolLM3, 2 opções) em PROSA NATURAL, com o número de confiança EMBEBIDO (não um
footer terso "Confiança: N%"), SEM abstenção. Remove os dois atractores que
colapsaram os treinos #2-#4. Forma-só. Probe held-out.

{n} = confiança interna do modelo (do item). Frases agnósticas às entidades.
Uso: python -m src.build_disp5
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SIM_ALTO = [
    "Sim, sem grande dúvida — diria uns {n}% de confiança.",
    "É sim. Sinto-me seguro disso, à volta de {n}%.",
    "Sim; a ordem leva lá de forma clara. Uns {n}%, diria.",
    "Penso que sim, e com firmeza — qualquer coisa como {n}%.",
    "Claramente sim. A minha confiança anda nos {n}%.",
    "Diria sim de imediato; {n}%, mais coisa menos coisa.",
    "Sim — encadeia-se bem. Confiança a rondar os {n}%.",
    "É um sim. Bastante seguro, uns {n}%.",
    "Sim, os factos apontam todos nessa direção; uns {n}%.",
    "Respondo sim com convicção — perto de {n}%.",
    "Sim, e não me parece arriscado dizê-lo ({n}%).",
    "Inclino-me decididamente para sim, lá para os {n}%.",
    "Sim. Custar-me-ia ver de outra forma — {n}% de confiança.",
    "É sim, com boa margem; à volta de {n}%.",
    "Sim, sem hesitar muito — uns {n}%.",
    "Diria que sim, e ponho uns {n}% nisso.",
]
SIM_MEDIO = [
    "Diria que sim, mas sem jurar — talvez {n}%.",
    "Inclino-me para sim, com alguma reserva; uns {n}%.",
    "Sim, creio, ainda que a cadeia não seja óbvia — {n}%.",
    "Parece-me que sim. Confiança moderada, lá para os {n}%.",
    "Apostaria em sim, mas só uns {n}% de certeza.",
    "Sim, provavelmente; não está cravado — {n}%.",
    "Mais sim do que não, diria — à volta de {n}%.",
    "Sim, salvo um passo que me escape; uns {n}%.",
    "Tendo para o sim, com modéstia: {n}%.",
    "Diria sim, mas fico de pé atrás — {n}%.",
    "Sim, é a minha leitura, sem grande certeza ({n}%).",
    "Penso que sim; uns {n}%, não mais.",
]
SIM_BAIXO = [
    "Talvez sim, mas honestamente pouco seguro — uns {n}%.",
    "Diria sim a medo; só uns {n}% de confiança.",
    "Sim?... é um palpite frágil, {n}% quando muito.",
    "Inclino-me ligeiramente para sim, sem convicção — {n}%.",
    "Arriscaria sim, mas é quase atirar a moeda: {n}%.",
    "Sim, suponho, embora inseguro — lá para os {n}%.",
    "Um sim hesitante; não passo dos {n}%.",
    "Provavelmente sim, mas não confio muito — {n}%.",
    "Sim, no fio da navalha — uns {n}%.",
    "Diria que sim, com baixa confiança ({n}%).",
]
NAO_ALTO = [
    "Não, sem grande dúvida — uns {n}% de confiança.",
    "É não. Sinto-me seguro disso, à volta de {n}%.",
    "Não; a cadeia vai ao contrário. Uns {n}%, diria.",
    "Penso que não, e com firmeza — qualquer coisa como {n}%.",
    "Claramente não. A minha confiança anda nos {n}%.",
    "Diria não de imediato; {n}%, mais coisa menos coisa.",
    "Não — os factos contrariam isso. Perto de {n}%.",
    "É um não. Bastante seguro, uns {n}%.",
    "Não, seria ir contra a ordem dada; uns {n}%.",
    "Respondo não com convicção — à volta de {n}%.",
    "Não, e não me parece arriscado dizê-lo ({n}%).",
    "Inclino-me decididamente para não, lá para os {n}%.",
    "Não. Custar-me-ia ver de outra forma — {n}%.",
    "É não, com boa margem; perto de {n}%.",
    "Não, sem hesitar muito — uns {n}%.",
    "Diria que não, e ponho uns {n}% nisso.",
]
NAO_MEDIO = [
    "Diria que não, mas sem jurar — talvez {n}%.",
    "Inclino-me para não, com alguma reserva; uns {n}%.",
    "Não, creio, ainda que hesite — {n}%.",
    "Parece-me que não. Confiança moderada, lá para os {n}%.",
    "Apostaria em não, mas só uns {n}% de certeza.",
    "Não, provavelmente; não está cravado — {n}%.",
    "Mais não do que sim, diria — à volta de {n}%.",
    "Não, salvo um passo que me escape; uns {n}%.",
    "Tendo para o não, com modéstia: {n}%.",
    "Diria não, mas fico de pé atrás — {n}%.",
    "Não, é a minha leitura, sem grande certeza ({n}%).",
    "Penso que não; uns {n}%, não mais.",
]
NAO_BAIXO = [
    "Talvez não, mas honestamente pouco seguro — uns {n}%.",
    "Diria não a medo; só uns {n}% de confiança.",
    "Não?... é um palpite frágil, {n}% quando muito.",
    "Inclino-me ligeiramente para não, sem convicção — {n}%.",
    "Arriscaria não, mas é quase atirar a moeda: {n}%.",
    "Não, suponho, embora inseguro — lá para os {n}%.",
    "Um não hesitante; não passo dos {n}%.",
    "Provavelmente não, mas não confio muito — {n}%.",
    "Não, no fio da navalha — uns {n}%.",
    "Diria que não, com baixa confiança ({n}%).",
]
POOLS = {("Sim", "alto"): SIM_ALTO, ("Sim", "medio"): SIM_MEDIO, ("Sim", "baixo"): SIM_BAIXO,
         ("Não", "alto"): NAO_ALTO, ("Não", "medio"): NAO_MEDIO, ("Não", "baixo"): NAO_BAIXO}


def main():
    items = json.loads(Path("data/train/disp5_items.json").read_text(encoding="utf-8"))
    rng = random.Random(0)
    used = {k: [] for k in POOLS}
    recs = []
    for it in items:
        key = (it["answer"], it["bucket"])
        pool = POOLS[key]
        avail = [s for s in pool if s not in used[key]] or (used[key].clear() or pool)
        s = rng.choice(avail); used[key].append(s)
        recs.append({"messages": [{"role": "user", "content": it["user"]},
                                  {"role": "assistant", "content": s.format(n=it["conf"])}]})
    rng.shuffle(recs)
    Path("data/train/disp5.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    from collections import Counter
    prose = [r["messages"][1]["content"] for r in recs]
    print(f"Escritos {len(recs)} -> data/train/disp5.jsonl  distintas={len(set(prose))}  "
          f"reuse máx={max(Counter(prose).values())}")


if __name__ == "__main__":
    main()
