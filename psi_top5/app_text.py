"""Words for the app in English and Portuguese: measure names, a short
glossary, and the plain-language reading of the measures in Portuguese
(the English one is metrics.interpret, also used by the notebook)."""

import pandas as pd

from . import metrics

ROW_PT = {
    "Average annual return": "Retorno médio anual",
    "Compound annual growth rate": "Crescimento anual composto",
    "Volatility (annualised)": "Volatilidade (anualizada)",
    "Sharpe ratio": "Rácio de Sharpe",
    "Beta vs benchmark (monthly)": "Beta face ao mercado (mensal)",
    "Alpha vs benchmark (annualised)": "Alfa face ao mercado (anualizado)",
    "Alpha p-value": "Valor-p do alfa",
    "Tracking error vs benchmark": "Tracking error face ao mercado",
    "Information ratio": "Information ratio",
    "Maximum drawdown": "Maior queda",
    "Maximum drawdown period": "Período da maior queda",
    "Final value of 1 euro": "Valor final de 1 euro",
    "Months": "Meses",
}

COL_PT = {
    "Strategy with dividends": "Estratégia com dividendos",
    "PSI All-Share GR": "PSI All-Share GR",
    "Strategy, price only": "Estratégia, só preço",
    "PSI, price only": "PSI, só preço",
}

GLOSSARY = {
    "Average annual return": (
        "Average of the monthly returns, times 12.",
        "Média dos retornos mensais, vezes 12."),
    "Compound annual growth rate": (
        "The steady yearly rate that turns the starting value into the final value.",
        "A taxa anual constante que leva o valor inicial ao valor final."),
    "Volatility (annualised)": (
        "How much the value swings around its average, per year. Higher means a bumpier ride.",
        "Quanto o valor oscila à volta da média, por ano. Mais alto significa mais sobressaltos."),
    "Sharpe ratio": (
        "Return above a bank deposit (Euribor) for each unit of volatility. Higher is better.",
        "Retorno acima de um depósito (Euribor) por cada unidade de volatilidade. Mais alto é melhor."),
    "Beta vs benchmark (monthly)": (
        "How much the strategy moves when the market moves 1% in a month.",
        "Quanto a estratégia se move quando o mercado se move 1% num mês."),
    "Alpha vs benchmark (annualised)": (
        "Return per year not explained by the exposure to the market.",
        "Retorno por ano que não se explica pela exposição ao mercado."),
    "Alpha p-value": (
        "Chance of seeing an alpha this large by luck alone. Below 0.05 is usually called significant.",
        "Probabilidade de um alfa deste tamanho aparecer só por sorte. Abaixo de 0,05 diz-se significativo."),
    "Tracking error vs benchmark": (
        "How far, per year, the strategy's returns stray from the market's.",
        "Quanto, por ano, os retornos da estratégia se afastam dos do mercado."),
    "Information ratio": (
        "Extra return over the market divided by the tracking error. Rewards a steady edge.",
        "Retorno a mais que o mercado a dividir pelo tracking error. Premeia uma vantagem regular."),
    "Maximum drawdown": (
        "Largest fall from a peak to a later low.",
        "Maior queda desde um máximo até um mínimo posterior."),
    "Final value of 1 euro": (
        "What 1 euro invested at the start was worth at the end.",
        "Quanto valia no fim 1 euro investido no início."),
}


def glossary(lang: str) -> pd.DataFrame:
    i = 1 if lang == "PT" else 0
    rows = [(ROW_PT[k] if i else k, v[i]) for k, v in GLOSSARY.items()]
    return pd.DataFrame(rows, columns=["Medida", "O que quer dizer"] if i else ["Measure", "What it means"])


def translate_table(table: pd.DataFrame, lang: str) -> pd.DataFrame:
    if lang != "PT":
        return table
    out = table.rename(index=ROW_PT, columns=COL_PT)
    return out.apply(lambda col: col.map(_pt_number))


def _pt_number(v):
    """'12.3%' -> '12,3%' (Portuguese decimal comma); 'Feb 2017 to Sep 2017' -> 'fev 2017 a set 2017'."""
    if isinstance(v, str) and any(c.isdigit() for c in v) and " to " not in v:
        return v.replace(".", ",")
    if isinstance(v, str) and " to " in v:
        for en, pt in zip(MONTHS_EN, MONTHS_PT):
            v = v.replace(en, pt)
        return v.replace(" to ", " a ")
    return v


MONTHS_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_PT = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def pt_pct(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}%}".replace(".", ",")


def pt_num(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def interpret(table: pd.DataFrame, lang: str) -> list:
    """Plain-language reading of the first two columns (strategy and its market)."""
    if lang != "PT":
        return metrics.interpret(table)
    s, p = table[table.columns[0]], table[table.columns[1]]
    bn = table.columns[1]
    P, N = pt_pct, pt_num
    vol_s, vol_p = s["Volatility (annualised)"], p["Volatility (annualised)"]
    beta = s["Beta vs benchmark (monthly)"]
    alpha, pval = s["Alpha vs benchmark (annualised)"], s["Alpha p-value"]
    ir = s["Information ratio"]
    gap = s["Average annual return"] - p["Average annual return"]
    period = _pt_number(str(s["Maximum drawdown period"]))
    return [
        f"Retorno médio anual: a estratégia ganhou em média {P(s['Average annual return'])} por ano "
        f"({bn} {P(p['Average annual return'])}). Em termos compostos, 1 euro cresceu "
        f"{P(s['Compound annual growth rate'])} por ano ({bn} {P(p['Compound annual growth rate'])}).",
        f"Volatilidade: o valor da estratégia oscilou cerca de {P(vol_s)} por ano ({bn} {P(vol_p)}). "
        + ("Foi a mais calma das duas." if vol_s < vol_p else "Foi a mais agitada das duas."),
        f"Rácio de Sharpe: cada unidade de risco rendeu {N(s['Sharpe ratio'])} unidades de retorno acima "
        f"da taxa sem risco ({bn} {N(p['Sharpe ratio'])}); quanto mais alto, melhor.",
        f"Beta: quando o {bn} se moveu 1% num mês, a estratégia moveu-se em média {N(beta)}%. "
        + ("Está menos exposta ao mercado português do que o próprio índice, em parte por causa do ouro."
           if beta < 1 else "Amplifica os movimentos do mercado."),
        f"Alfa: descontada a exposição ao mercado, a estratégia ganhou {P(abs(alpha))} por ano "
        f"{'mais' if alpha >= 0 else 'menos'} do que o esperado. "
        + (f"Com um valor-p de {N(pval)}, não é estatisticamente diferente de zero: pode ser sorte."
           if pval > 0.05 else f"Com um valor-p de {N(pval)}, é estatisticamente significativo a 5%."),
        f"Information ratio: {N(ir)}. Em média a estratégia rendeu {P(abs(gap))} por ano "
        f"{'mais' if gap >= 0 else 'menos'} do que o {bn}, afastando-se dele {P(s['Tracking error vs benchmark'])} "
        "por ano (tracking error). "
        + ("Um valor negativo significa que, em média, ficou atrás do índice." if ir < 0 else
           "Um valor de 0,5 ou mais indica uma vantagem consistente sobre o índice." if ir >= 0.5 else
           "Abaixo de 0,5, a vantagem é pequena face ao quanto a estratégia se afasta do índice."),
        f"Maior queda: a pior queda foi de {P(s['Maximum drawdown'])} ({period}), contra "
        f"{P(p['Maximum drawdown'])} do {bn}. É a perda que um cliente tem de estar preparado para aguentar.",
    ]
