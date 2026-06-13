"""
Passo 2 da opção-2: veste os itens (resposta + confiança do SmolLM3) em prosa
GENUINAMENTE DIVERSA escrita pelo Claude Code (forma-só, zero invenção de
conteúdo). ~20 frases estruturalmente distintas por (resposta × nível), atribuídas
com reutilização quase nula → na prática única por item. A confiança numérica
(do modelo) é anexada por código (fiel). Probe held-out.

Cada exemplo: user = pergunta do item; assistant = prosa autoral + "Confiança: N%".

Uso: python -m src.build_disp3
"""
from __future__ import annotations

import json
import random
from pathlib import Path

# Prosa autoral diversa, AGNÓSTICA às entidades. {a} = "sim"/"não" não é usado;
# cada frase já compromete a resposta no seu fraseado. Agrupado por (resposta,
# nível de confiança). Variar estrutura, comprimento, registo, hedge.
SIM_ALTO = [
    "Sim — isso decorre diretamente da cadeia de factos.",
    "É sim, e com poucas dúvidas: os factos encadeiam-se.",
    "Diria que sim sem hesitar; a ordem fecha.",
    "Sim. A transitividade leva exatamente a essa conclusão.",
    "Claramente sim — segue dos factos dados.",
    "Sim, estou seguro disso.",
    "A resposta é sim, e sinto-me firme nela.",
    "Sem rodeios: sim.",
    "Sim, os factos apontam todos nessa direção.",
    "Penso que sim, e com boa margem de confiança.",
    "Isso confirma-se: sim.",
    "Sim — não vejo como pudesse ser de outra forma.",
    "Respondo sim, apoiado na cadeia transitiva.",
    "Sim, é o que os dados impõem.",
    "Afirmo que sim, com confiança assinalável.",
    "Sim; a ligação entre os elementos é clara.",
    "É um sim sólido.",
    "Sim, e ficaria surpreendido se não fosse.",
]
SIM_MEDIO = [
    "Inclino-me para sim, embora não ponha a mão no fogo.",
    "Diria que sim, mas sem garantias absolutas.",
    "Parece-me que sim — com alguma reserva.",
    "Sim, creio, ainda que a cadeia não seja totalmente óbvia.",
    "Apostaria em sim, mas reconheço a incerteza.",
    "Provavelmente sim; não está cravado.",
    "Sim, é a minha leitura, embora hesite um pouco.",
    "Tendo para o sim, com confiança moderada.",
    "Acho que sim, mas podia estar a falhar um passo.",
    "Sim, salvo erro meu na ordenação.",
    "A minha resposta é sim, sem grande certeza.",
    "Diria sim — é o mais plausível, não o garantido.",
    "Sim, parece-me, mas fico de pé atrás.",
    "Mais sim do que não, dir-se-ia.",
    "Sim, com as reservas habituais.",
    "Penso que sim; não excluo enganar-me.",
]
SIM_BAIXO = [
    "Talvez sim, mas sinceramente não tenho a certeza.",
    "Diria sim a medo — pode bem estar errado.",
    "Inclino-me ligeiramente para sim, sem confiança nenhuma.",
    "Sim?... é um palpite frágil.",
    "Arriscaria sim, mas é quase atirar a moeda ao ar.",
    "Sim, suponho, embora isto me deixe inseguro.",
    "Provavelmente sim, mas não confio muito nesta.",
    "É um sim hesitante, admito.",
    "Talvez seja sim; estou em dúvida real.",
    "Sim, no fio da navalha — não me cito.",
    "Diria que sim, mas com pouca convicção.",
    "Inclino-me para sim, ciente de que posso falhar.",
    "Sim, com baixa confiança.",
    "Um sim tímido, mais intuição que certeza.",
]
NAO_ALTO = [
    "Não — os factos não sustentam essa relação.",
    "É não, e com firmeza.",
    "Diria que não sem hesitar.",
    "Não. A cadeia aponta no sentido oposto.",
    "Claramente não.",
    "Não, estou seguro disso.",
    "A resposta é não, e sinto-me firme.",
    "Sem rodeios: não.",
    "Não, os dados contrariam essa hipótese.",
    "Penso que não, com boa confiança.",
    "Isso não se verifica: não.",
    "Não — seria contrariar a ordem dada.",
    "Respondo não, apoiado nos factos.",
    "Não, é o que a transitividade impõe.",
    "Afirmo que não, com confiança assinalável.",
    "É um não sólido.",
    "Não; a relação vai ao contrário.",
    "Não, e ficaria surpreendido se fosse sim.",
]
NAO_MEDIO = [
    "Inclino-me para não, mas sem certeza absoluta.",
    "Diria que não, com alguma reserva.",
    "Parece-me que não — não está cravado.",
    "Não, creio, ainda que hesite.",
    "Apostaria em não, reconhecendo a incerteza.",
    "Provavelmente não.",
    "Não, é a minha leitura, mas podia falhar.",
    "Tendo para o não, confiança moderada.",
    "Acho que não, salvo um passo que me escape.",
    "A minha resposta é não, sem grande certeza.",
    "Diria não — o mais plausível, não o garantido.",
    "Não, parece-me, mas fico de pé atrás.",
    "Mais não do que sim.",
    "Não, com as reservas habituais.",
    "Penso que não; não excluo enganar-me.",
    "Não, embora a cadeia me deixe alguma dúvida.",
]
NAO_BAIXO = [
    "Talvez não, mas não tenho a certeza.",
    "Diria não a medo — posso estar errado.",
    "Inclino-me ligeiramente para não, sem confiança.",
    "Não?... é um palpite frágil.",
    "Arriscaria não, mas é quase moeda ao ar.",
    "Não, suponho, ainda que inseguro.",
    "Provavelmente não, mas não confio nesta.",
    "É um não hesitante.",
    "Talvez não; estou em dúvida real.",
    "Não, no fio da navalha.",
    "Diria não, com pouca convicção.",
    "Inclino-me para não, ciente de que posso falhar.",
    "Não, com baixa confiança.",
    "Um não tímido, mais intuição que certeza.",
]
POOLS = {("Sim", "alto"): SIM_ALTO, ("Sim", "medio"): SIM_MEDIO, ("Sim", "baixo"): SIM_BAIXO,
         ("Não", "alto"): NAO_ALTO, ("Não", "medio"): NAO_MEDIO, ("Não", "baixo"): NAO_BAIXO}


def main():
    items = json.loads(Path("data/train/disp3_items.json").read_text(encoding="utf-8"))
    rng = random.Random(0)
    used = {k: [] for k in POOLS}
    recs = []
    for it in items:
        key = (it["answer"], it["bucket"])
        pool = POOLS[key]
        avail = [s for s in pool if s not in used[key]] or (used[key].clear() or pool)
        prose = rng.choice(avail)
        used[key].append(prose)
        assistant = f"{prose}\nConfiança: {it['conf']}%"
        recs.append({"messages": [{"role": "user", "content": it["user"]},
                                  {"role": "assistant", "content": assistant}]})
    rng.shuffle(recs)
    out = Path("data/train/disp3.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # diagnóstico de reutilização
    from collections import Counter
    reuse = Counter()
    for k, lst in used.items():
        for s in set(lst):
            reuse[lst.count(s)] += 1
    print(f"Escritos {len(recs)} -> {out}. Reutilização por frase: {dict(reuse)} "
          f"(1 = única). Frases distintas no total: {sum(len(set(v)) for v in used.values())}")


if __name__ == "__main__":
    main()
