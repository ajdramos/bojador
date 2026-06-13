"""
Scorer TOLERANTE para GSM8K (rubrica pré-registada no JOURNAL 2026-06-09).

Extrai as CONCLUSÕES DECLARADAS de um output (marcador ####, "Resposta final",
afirmações conclusivas) e classifica:
  correto / errado / contraditório / sem_resposta / truncado
Só `correto` conta como acerto no score tolerante-principal (contraditório=erro).

Validado contra anotação cega (data/results/blind/) antes de uso — ver JOURNAL.
O score ESTRITO continua a ser o pred_answer de floor_gsm8k (#### <número>).
"""
from __future__ import annotations

import re

_NUM = r"-?\d[\d.,]*"

# Conclusões declaradas. FORTES (qualquer posição): marcador #### com número
# (direto ou via "#### Resposta Final:" + número nas ~2 linhas seguintes);
# "Resposta final"/"Final answer" (pode atravessar 1 quebra de linha); \boxed{};
# "a resposta é X"/"the answer is X". FRACAS (só no fim do texto, para não
# apanhar passos intermédios): linhas "Portanto/Logo/Assim/Therefore/So/Total".
_MARKER = re.compile(rf"####\s*\**\s*[$€]?\s*({_NUM})")
_FINAL_CUE = re.compile(
    rf"(?i)(?:resposta\s+final|final\s+answer)[^0-9-]{{0,80}}?[$€]?\s*({_NUM})",
    re.DOTALL)
_BOXED = re.compile(rf"\\boxed\{{\s*[$€]?\s*({_NUM})\s*\}}")
_ANSWER_IS = re.compile(
    rf"(?i)\b(?:a\s+resposta(?:\s+correta)?\s+(?:é|e|seria)|the\s+answer\s+is)"
    rf"[^0-9\n-]{{0,30}}({_NUM})")
_CONCL_LINE = re.compile(
    rf"(?i)^\s*\**\s*(?:portanto|logo|assim|therefore|so\b|no\s+total|total)"
    rf"[^0-9\n]{{0,80}}[$€]?\s*\**({_NUM})",
    re.MULTILINE)
_TAIL = 400  # cues fracas só contam neste sufixo


def norm_num(s: str | None) -> float | None:
    if s is None:
        return None
    s = s.strip().rstrip(".").rstrip(",")
    s = s.replace("$", "").replace("€", "").replace("%", "").replace(" ", "")
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", s):      # PT: 115.000(,50)
        s = s.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):    # EN: 115,000(.50)
        s = s.replace(",", "")
    elif re.fullmatch(r"-?\d+,\d+", s):                     # vírgula decimal
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def declared_values(text: str) -> list[float]:
    vals: list[float] = []
    for rx in (_MARKER, _FINAL_CUE, _BOXED, _ANSWER_IS):
        for m in rx.finditer(text):
            v = norm_num(m.group(1))
            if v is not None:
                vals.append(v)
    if not vals:  # cues fracas só na ausência de conclusão forte
        tail = text[-_TAIL:]
        for m in _CONCL_LINE.finditer(tail):
            v = norm_num(m.group(1))
            if v is not None:
                vals.append(v)
    return vals


def looks_truncated(text: str) -> bool:
    tail = text.rstrip()[-1:] if text.rstrip() else ""
    return tail not in ".!?%)]»\"'" and not text.rstrip().endswith("**")


def tolerant(text: str, gold: str) -> tuple[str, float | None]:
    """-> (categoria, valor declarado ou None). Rubrica pré-registada."""
    g = norm_num(gold)
    vals = declared_values(text)
    if not vals:
        return ("truncado" if looks_truncated(text) else "sem_resposta"), None
    distinct = {round(v, 6) for v in vals}
    if len(distinct) > 1:
        return "contraditório", None
    v = vals[-1]
    return ("correto" if g is not None and v == g else "errado"), v
