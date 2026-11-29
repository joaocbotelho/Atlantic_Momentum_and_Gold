"""Atlantic Momentum & Gold: what would have happened to your money.

Streamlit app for the prospectus client. It runs the same engine as the
notebook (folder psi_top5/), so the numbers are the same: with 1 euro from
the first trading day of 2016 and no top-ups, the final values match the
notebook's backtest exactly.

The strategy rule is fixed. The client chooses only the amount, the entry
date, a monthly top-up and the day on which to look at the portfolio.

Run locally:  streamlit run streamlit_app.py
"""

import datetime as dt
import io
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from psi_top5 import app_text, data, investor, metrics, strategy
from psi_top5.config import Settings

SETTINGS = Settings()
FUND = "Atlantic Momentum & Gold"
FOOTER = "Academic project, Nova SBE, 2270 Financial Modeling, Dec 2026"

NAVY, ACCENT, SEA, LIGHT = "#0b2545", "#1f4e79", "#3a7ca5", "#8db3d4"
GREY, GREY_LIGHT, INK, DEPOSIT = "#8a8f96", "#c4c8cd", "#404040", "#6f8aa3"

ASSETS = Path(__file__).resolve().parent / "assets"
LOGO, ICON = str(ASSETS / "logo_atlantic.png"), str(ASSETS / "amg_icon.png")

st.set_page_config(page_title=FUND, page_icon=ICON, layout="wide")
st.logo(ICON, size="large")


# ---------------------------------------------------------------------------
# Data and simulations (cached)
# ---------------------------------------------------------------------------

@st.cache_resource(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance and the ECB (about a minute, only the first time)...")
def load_data():
    return data.load_market_data(SETTINGS)


@st.cache_data(show_spinner=False)
def run(entry: dt.date, view: dt.date, initial: float, monthly: float):
    md = load_data()
    div = investor.simulate_investor(md, SETTINGS, entry, initial, monthly, True, end_date=view)
    px = investor.simulate_investor(md, SETTINGS, entry, initial, monthly, False, end_date=view)
    per_stock = investor.holding_returns(md, div, SETTINGS)
    return div, px, per_stock, md.rf_monthly


@st.cache_data(show_spinner="Simulating every possible entry month (a few seconds, only once)...")
def every_entry_month():
    return investor.rolling_entries(load_data(), SETTINGS, horizons=(1, 3, 5), with_dividends=True)


# ---------------------------------------------------------------------------
# Language and number formats
# ---------------------------------------------------------------------------

lang = "PT" if st.sidebar.radio("Language", ["English", "Português"], horizontal=True,
                                 label_visibility="collapsed", key="lang") == "Português" else "EN"
PT = lang == "PT"


def L(en: str, pt: str) -> str:
    return pt if PT else en


MONTHS_PT = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
MONTHS_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def day(d) -> str:
    d = pd.Timestamp(d)
    return f"{d.day} {MONTHS_PT[d.month - 1]} {d.year}" if PT else f"{d:%d %b %Y}"


def period_text(text: str) -> str:
    """'Jan 2020 to Mar 2020' in the chosen language."""
    if not PT:
        return text
    for en, pt in zip(MONTHS_EN, MONTHS_PT):
        text = text.replace(en, pt)
    return text.replace(" to ", " a ")


def asset(name: str) -> str:
    if not PT:
        return name
    return {investor.GOLD_NAME: "Ouro (Xetra-Gold)", investor.CASH_NAME: "Liquidez"}.get(name, name)


def eur(x: float, sign: bool = False) -> str:
    s = "-" if x < 0 else ("+" if sign else "")
    if PT:
        return f"{s}{abs(x):,.0f} €".replace(",", " ")
    return f"{s}€{abs(x):,.0f}"


def pct(x: float, sign: bool = False) -> str:
    if pd.isna(x):
        return ""
    t = f"{x:+.1%}" if sign else f"{x:.1%}"
    return t.replace(".", ",") if PT else t


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

end = pd.Timestamp(SETTINGS.end_date)
try:
    md_all = load_data()
except Exception as exc:  # network or data problem: say it plainly
    st.error(L(f"The data could not be downloaded from Yahoo Finance / the ECB: {exc}. Please reload the page in a minute.",
               f"Não foi possível descarregar os dados do Yahoo Finance / BCE: {exc}. Recarregue a página dentro de um minuto."))
    st.stop()
first_day = strategy.rebalance_date(md_all.close.index, SETTINGS.start_year).date()
last_entry = (end - pd.DateOffset(years=1)).date()

st.sidebar.header(L("Your investment", "O seu investimento"))
initial = st.sidebar.number_input(L("Amount invested at the start (€)", "Montante investido no início (€)"),
                                  min_value=100, max_value=10_000_000, value=10_000, step=1_000, key="initial")
entry = st.sidebar.date_input(L("Date you start investing", "Data em que começa a investir"),
                              value=first_day, min_value=first_day, max_value=last_entry, key="entry",
                              format="DD/MM/YYYY",
                              help=L(f"Any day from {day(first_day)}. If it is not a trading day, "
                                     "the investment is made on the next one.",
                                     f"Qualquer dia a partir de {day(first_day)}. Se não for dia de bolsa, "
                                     "o investimento é feito no dia seguinte."))
monthly = st.sidebar.number_input(L("Monthly top-up (€)", "Reforço mensal (€)"),
                                  min_value=0, max_value=1_000_000, value=0, step=50, key="monthly",
                                  help=L("Invested on the first trading day of every month after the start, "
                                         "split by the strategy's weights.",
                                         "Investido no primeiro dia de bolsa de cada mês depois do início, "
                                         "repartido pelos pesos da estratégia."))
view = st.sidebar.date_input(L("Look at your money on", "Ver o seu dinheiro em"),
                             value=end.date(), min_value=(pd.Timestamp(first_day) + pd.DateOffset(years=1)).date(),
                             max_value=end.date(), format="DD/MM/YYYY", key="view",
                             help=L("Everything on the page is shown as if this day were today: value, "
                                    "returns, measures and what you hold.",
                                    "Toda a página é mostrada como se este dia fosse hoje: valor, retornos, "
                                    "medidas e o que tem na carteira."))
st.sidebar.markdown(L(
    "**Fixed by the strategy.** The 5 PSI stocks with the best return in the previous year, 17% each, "
    "and 15% gold; rebuilt on the first trading day of January; "
    f"{SETTINGS.transaction_cost:.2%} cost on every euro traded.",
    "**Fixo pela estratégia.** As 5 ações do PSI com melhor retorno no ano anterior, 17% cada, "
    "e 15% em ouro; refeita no primeiro dia de bolsa de janeiro; custo de "
    + f"{SETTINGS.transaction_cost:.2%}".replace(".", ",") + " por cada euro transacionado."))

# ---------------------------------------------------------------------------
# Title and run
# ---------------------------------------------------------------------------

st.image(LOGO, width=300)
st.markdown(L(
    "What would have happened to your money, compared with the Portuguese stock market and a bank deposit. "
    f"**These are past results ({day(entry)} to {day(view)}), not a forecast.** "
    "Past performance does not guarantee future returns.",
    "O que teria acontecido ao seu dinheiro, comparado com o mercado acionista português e com um depósito "
    f"a prazo. **São resultados passados ({day(entry)} a {day(view)}), não uma previsão.** "
    "Rentabilidades passadas não garantem rentabilidades futuras."))

if pd.Timestamp(view) < pd.Timestamp(entry) + pd.DateOffset(years=1):
    st.warning(L("Please choose a day to look at your money at least one year after the start date.",
                 "Escolha um dia para ver o seu dinheiro pelo menos um ano depois da data de início."))
    st.stop()

try:
    res, res_px, per_stock, rf = run(entry, view, float(initial), float(monthly))
except Exception as exc:
    st.error(L(f"The simulation failed: {exc}", f"A simulação falhou: {exc}"))
    st.stop()

s = investor.summary(res, res_px)
start, last = res.value.index[0], res.value.index[-1]
market = L("Market", "Mercado")
bench_name = res.bench_label

# ---------------------------------------------------------------------------
# Headline numbers
# ---------------------------------------------------------------------------

c1, c2, c3, c4 = st.columns(4)
c1.metric(L("You put in", "Investiu"), eur(s["Total invested"]),
          help=L("Starting amount plus all monthly top-ups up to this day.",
                 "Montante inicial mais todos os reforços mensais até este dia."))
c2.metric(L("Worth with the strategy", "Vale com a estratégia"), eur(s["Value today, strategy"]),
          f"{eur(s['Value today, strategy'] - s['Value today, benchmark'], sign=True)} {L('vs market', 'vs mercado')}",
          help=L(f"Dividends reinvested, after costs. The market is the {bench_name}, with dividends "
                 "reinvested, receiving the same euros on the same days.",
                 f"Dividendos reinvestidos, depois de custos. O mercado é o {bench_name}, com dividendos "
                 "reinvestidos, a receber os mesmos euros nos mesmos dias."))
irr_s = s["Annual return on your money (IRR), strategy"]
irr_b = s["Annual return on your money (IRR), benchmark"]
c3.metric(L("Your annual return", "O seu retorno anual"), pct(irr_s),
          f"{pct(irr_s - irr_b, sign=True)[:-1]} p.p. {L('vs market', 'vs mercado')}",
          help=L("Internal rate of return of your own cash flows (start amount and top-ups): "
                 "the yearly rate that turns what you put in into what you have.",
                 "Taxa interna de rentabilidade dos seus fluxos (montante inicial e reforços): "
                 "a taxa anual que transforma o que investiu no que tem."))
c4.metric(L("Worst fall along the way", "Maior queda pelo caminho"), pct(s["Worst fall (time-weighted)"]),
          help=L("Largest drop of the strategy from a peak to a later low, not counting top-ups.",
                 "Maior descida da estratégia desde um máximo até um mínimo posterior, sem contar reforços."))
c4.caption(period_text(s["Worst fall period"]))

deposit_end = res.deposit_value.iloc[-1]
st.caption(L(
    f"On {day(last)} the same euros would be worth {eur(s['Value today, benchmark'])} in the market "
    f"({bench_name}) and {eur(deposit_end)} in a bank deposit paying the 3-month Euribor.",
    f"A {day(last)}, os mesmos euros valeriam {eur(s['Value today, benchmark'])} no mercado "
    f"({bench_name}) e {eur(deposit_end)} num depósito a prazo à Euribor a 3 meses."))

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tabs = st.tabs([L("Your money", "O seu dinheiro"),
                L(f"Portfolio on {day(last)}", f"Carteira a {day(last)}"),
                L("Year by year", "Ano a ano"),
                L("Stocks held", "Ações detidas"),
                L("Does the start date matter?", "Importa quando começa?"),
                L("Risk and return", "Risco e retorno"),
                L("How it works", "Como funciona")])
tab_chart, tab_now, tab_year, tab_stocks, tab_entry, tab_measures, tab_how = tabs


def line_chart(lines: dict, styles: dict, y_title: str, fmt: str, height: int = 430):
    names = list(lines)
    long = (pd.DataFrame(lines).rename_axis("Date").reset_index()
            .melt("Date", var_name="Series", value_name="Value"))
    scale = lambda k: alt.Scale(domain=names, range=[styles[n][k] for n in names])  # noqa: E731
    return (alt.Chart(long).mark_line()
            .encode(x=alt.X("Date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year")),
                    y=alt.Y("Value:Q", title=y_title, axis=alt.Axis(format=fmt)),
                    color=alt.Color("Series:N", scale=scale(0),
                                    legend=alt.Legend(orient="top", columns=3, title=None, labelLimit=420)),
                    strokeDash=alt.StrokeDash("Series:N", scale=scale(1), legend=None),
                    strokeWidth=alt.StrokeWidth("Series:N", scale=scale(2), legend=None),
                    tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Series:N",
                             alt.Tooltip("Value:Q", format=fmt)])
            .properties(height=height).interactive(bind_y=False))


with tab_chart:
    sub_value, sub_fall = st.tabs([L("Value", "Valor"), L("Falls from the peak", "Quedas desde o máximo")])
    with sub_value:
        left, right = st.columns([3, 2])
        in_euros = left.radio(L("Show", "Mostrar"), [L("Your money in euros", "O seu dinheiro em euros"),
                                                     L("Value of 1 euro invested at the start",
                                                       "Valor de 1 euro investido no início")],
                              horizontal=True, label_visibility="collapsed").startswith(L("Your", "O seu"))
        no_div = right.checkbox(L("Show without dividends", "Mostrar sem dividendos"), key="no_div",
                                help=L("Adds the strategy and the PSI index if dividends were not reinvested.",
                                       "Acrescenta a estratégia e o índice PSI se os dividendos não fossem reinvestidos."))
        n_strat, n_mkt = L("Strategy", "Estratégia"), f"{market}: {bench_name}"
        n_dep = L("Bank deposit (3-month Euribor)", "Depósito a prazo (Euribor a 3 meses)")
        n_in = L("Money you put in", "Dinheiro investido")
        n_spx, n_bpx = L("Strategy, without dividends", "Estratégia, sem dividendos"), \
            L("PSI index, without dividends", "Índice PSI, sem dividendos")
        lines = {n_strat: res.value if in_euros else res.nav,
                 n_mkt: res.bench_value if in_euros else res.bench_nav}
        if res.deposit_value.notna().all():
            lines[n_dep] = res.deposit_value if in_euros else res.deposit_nav
        if no_div:
            lines[n_spx] = res_px.value if in_euros else res_px.nav
            lines[n_bpx] = res_px.bench_value if in_euros else res_px.bench_nav
        if in_euros:
            lines[n_in] = res.invested
        styles = {n_strat: (ACCENT, [1, 0], 3.0), n_mkt: (GREY, [1, 0], 1.8), n_dep: (DEPOSIT, [8, 4], 1.4),
                  n_spx: (LIGHT, [5, 3], 1.5), n_bpx: (GREY_LIGHT, [5, 3], 1.5), n_in: (INK, [2, 2], 1.2)}
        st.altair_chart(line_chart(lines, styles, "€" if in_euros else L("Value of 1 euro", "Valor de 1 euro"),
                                   ",.0f" if in_euros else ".2f"), width="stretch")
        st.caption(L("Daily values. Drag to move, scroll to zoom, double-click to reset. "
                     "Source: Yahoo Finance, ECB; own calculations.",
                     "Valores diários. Arraste para mover, use a roda para ampliar, duplo clique para repor. "
                     "Fonte: Yahoo Finance, BCE; cálculos próprios."))
    with sub_fall:
        dd = pd.DataFrame({n_strat: res.nav / res.nav.cummax() - 1,
                           n_mkt: res.bench_nav / res.bench_nav.cummax() - 1})
        styles_dd = {n_strat: (ACCENT, [1, 0], 2.2), n_mkt: (GREY, [1, 0], 1.5)}
        area = (alt.Chart(dd[[n_strat]].rename_axis("Date").reset_index())
                .mark_area(color=ACCENT, opacity=0.12).encode(x="Date:T", y=f"{n_strat}:Q"))
        st.altair_chart(area + line_chart(dict(dd), styles_dd, L("Below the previous peak", "Abaixo do máximo anterior"),
                                          ".0%", height=360), width="stretch")
        st.caption(L("How far each one was below its own previous high, day by day, without the effect of top-ups.",
                     "Quanto cada um estava abaixo do seu máximo anterior, dia a dia, sem o efeito dos reforços."))

with tab_now:
    h = investor.holdings_on(res)
    rebuilt = max(d for d in res.rebalance_days.values() if d <= last)
    show = pd.DataFrame({L("Position", "Posição"): h["position"].map(asset),
                         L("Euros", "Euros"): h["euros"].map(eur),
                         L("Share of the portfolio", "Peso na carteira"): h["share"].map(pct)})
    total_row = pd.DataFrame({show.columns[0]: ["Total"], show.columns[1]: [eur(h["euros"].sum())],
                              show.columns[2]: [pct(1.0)]})
    left, right = st.columns([2, 3])
    left.dataframe(pd.concat([show, total_row], ignore_index=True), hide_index=True, width="stretch")
    bars = (alt.Chart(h.assign(position=h["position"].map(asset), kind=h["ticker"].map(lambda t: "gold" if t == investor.GOLD else
                                                   ("cash" if t == investor.CASH else "stock"))))
            .mark_bar().encode(
                y=alt.Y("position:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
                x=alt.X("share:Q", title=L("Share of the portfolio", "Peso na carteira"), axis=alt.Axis(format=".0%")),
                color=alt.Color("kind:N", scale=alt.Scale(domain=["stock", "gold", "cash"],
                                                          range=[ACCENT, LIGHT, GREY_LIGHT]), legend=None),
                tooltip=["position:N", alt.Tooltip("euros:Q", format=",.0f"), alt.Tooltip("share:Q", format=".1%")])
            .properties(height=36 * len(h) + 30))
    right.altair_chart(bars, width="stretch")
    st.caption(L(
        f"At the close of {day(last)}. The portfolio was last rebuilt on {day(rebuilt)} at 17% per stock and 15% "
        "gold; since then the weights have moved with prices (and top-ups go in at 17% and 15%). "
        "Next January everything goes back to the target weights.",
        f"No fecho de {day(last)}. A carteira foi refeita pela última vez a {day(rebuilt)}, com 17% por ação e 15% "
        "em ouro; desde então os pesos mudaram com os preços (e os reforços entram a 17% e 15%). "
        "No próximo janeiro tudo volta aos pesos-alvo."))

with tab_year:
    y = investor.yearly_table(res)
    y_px = investor.yearly_table(res_px)
    y["Strategy ahead of market"] = y["Return, strategy"] - y["Return, benchmark"]
    cols = {"Money put in": L("Money put in", "Investido no ano"),
            "Value at year end, strategy": L("Value at year end, strategy", "Valor no fim do ano, estratégia"),
            "Value at year end, benchmark": L("Value at year end, market", "Valor no fim do ano, mercado"),
            "Return, strategy": L("Return, strategy", "Retorno, estratégia"),
            "Return, benchmark": L("Return, market", "Retorno, mercado"),
            "Strategy ahead of market": L("Strategy minus market", "Estratégia menos mercado")}
    show = pd.DataFrame(index=y.index.astype(str))
    for c in ["Money put in", "Value at year end, strategy", "Value at year end, benchmark"]:
        show[cols[c]] = y[c].map(eur).to_numpy()
    for c in ["Return, strategy", "Return, benchmark", "Strategy ahead of market"]:
        show[cols[c]] = y[c].map(lambda v: pct(v, sign=c.startswith("Strategy"))).to_numpy()
    show[L("Return, strategy without dividends", "Retorno, estratégia sem dividendos")] = y_px["Return, strategy"].map(pct).to_numpy()
    show[L("Return, PSI without dividends", "Retorno, PSI sem dividendos")] = y_px["Return, benchmark"].map(pct).to_numpy()
    show.index.name = L("Year", "Ano")
    wins = int((y["Strategy ahead of market"] > 0).sum())
    st.markdown(L(f"**The strategy beat the market in {wins} of {len(y)} calendar years.**",
                  f"**A estratégia bateu o mercado em {wins} de {len(y)} anos civis.**"))
    long = (y[["Return, strategy", "Return, benchmark"]]
            .rename(columns={"Return, strategy": n_strat, "Return, benchmark": market})
            .rename_axis("Year").reset_index().melt("Year", var_name="Series", value_name="Return"))
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Series:N",
        y=alt.Y("Return:Q", title=None, axis=alt.Axis(format=".0%")),
        color=alt.Color("Series:N", scale=alt.Scale(domain=[n_strat, market], range=[ACCENT, GREY_LIGHT]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Year:O", "Series:N", alt.Tooltip("Return:Q", format=".1%")]).properties(height=300),
        width="stretch")
    st.dataframe(show, width="stretch", height=36 * (len(show) + 1) + 4)
    st.caption(L(f"The first year starts on {day(start)} and the last ends on {day(last)}. "
                 "Returns are for the strategy itself, not counting your top-ups as gains.",
                 f"O primeiro ano começa a {day(start)} e o último acaba a {day(last)}. "
                 "Os retornos são da estratégia, sem contar os reforços como ganhos."))

with tab_stocks:
    ps = per_stock.copy()
    years = sorted(ps["year"].unique())
    pick_year = st.select_slider(L("Year", "Ano"), options=years, value=years[-1], key="pick_year")
    one = ps[ps["year"] == pick_year].copy()
    one["position"] = one["position"].map(asset)
    one["kind"] = one["ticker"].map(lambda t: "gold" if t == investor.GOLD else "stock")
    yr = investor.yearly_table(res).loc[pick_year]
    st.markdown(L(
        f"**{pick_year}: the portfolio returned {pct(yr['Return, strategy'])}, the market {pct(yr['Return, benchmark'])}.** "
        f"Held from {day(one['from'].iloc[0])} to {day(one['to'].iloc[0])}.",
        f"**{pick_year}: a carteira rendeu {pct(yr['Return, strategy'])}, o mercado {pct(yr['Return, benchmark'])}.** "
        f"Detida de {day(one['from'].iloc[0])} a {day(one['to'].iloc[0])}."))
    base = alt.Chart(one).encode(y=alt.Y("position:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)))
    bars = base.mark_bar().encode(
        x=alt.X("return:Q", title=L("Return over the year, dividends reinvested", "Retorno no ano, dividendos reinvestidos"),
                axis=alt.Axis(format=".0%")),
        color=alt.Color("kind:N", scale=alt.Scale(domain=["stock", "gold"], range=[ACCENT, LIGHT]), legend=None),
        tooltip=["position:N", alt.Tooltip("return:Q", format=".1%"), alt.Tooltip("contribution:Q", format=".1%")])
    rule = alt.Chart(pd.DataFrame({"m": [yr["Return, benchmark"]]})).mark_rule(color=GREY, strokeDash=[4, 3]).encode(x="m:Q")
    st.altair_chart((bars + rule).properties(height=40 * len(one) + 40), width="stretch")
    st.caption(L("Dashed line: the market's return over the same year.",
                 "Linha a tracejado: o retorno do mercado no mesmo ano."))

    st.markdown(L("**All years**", "**Todos os anos**"))
    grid = {}
    for yv, g in ps.groupby("year"):
        stocks = g[g["ticker"] != investor.GOLD].sort_values("return", ascending=False)
        row = {f"{L('Stock', 'Ação')} {i + 1}": f"{r.position} ({pct(r['return'], sign=True)})"
               for i, (_, r) in enumerate(stocks.iterrows())}
        gold = g[g["ticker"] == investor.GOLD].iloc[0]
        row[L("Gold", "Ouro")] = pct(gold["return"], sign=True)
        grid[str(yv)] = row
    st.table(pd.DataFrame(grid).T.rename_axis(L("Year", "Ano")).fillna(""))
    st.caption(L("Each January the strategy buys the 5 PSI members with the highest price return in the previous "
                 "calendar year, best first in the table by their return while held. 15% is always in gold "
                 "(Xetra-Gold, in euros). A company that left the stock exchange counts at its last price.",
                 "Em cada janeiro a estratégia compra os 5 membros do PSI com maior retorno de preço no ano civil "
                 "anterior; na tabela aparecem do melhor para o pior retorno enquanto detidos. 15% está sempre em ouro "
                 "(Xetra-Gold, em euros). Uma empresa que saiu de bolsa conta pelo último preço."))

with tab_entry:
    roll = every_entry_month()
    summ = investor.rolling_summary(roll)
    yrs = lambda h: L(f"{h} year" + ("s" if h > 1 else ""), f"{h} ano" + ("s" if h > 1 else ""))  # noqa: E731
    st.markdown(L(
        f"**What if you had started in another month?** We repeated your {eur(initial)} investment starting at the "
        f"beginning of every month since January 2016 ({len(roll)} different start dates), without top-ups, "
        "and looked at what it was worth some years later.",
        f"**E se tivesse começado noutro mês?** Repetimos o seu investimento de {eur(initial)} a começar no início de "
        f"cada mês desde janeiro de 2016 ({len(roll)} datas de início diferentes), sem reforços, e vimos quanto "
        "valia alguns anos depois."))
    horizon = st.radio(L("How long you keep the money invested", "Quanto tempo mantém o dinheiro investido"),
                       list(summ.index), index=min(1, len(summ) - 1), horizontal=True, key=f"horizon_{lang}",
                       format_func=yrs)
    r = roll[[f"{horizon}y strategy", f"{horizon}y market"]].dropna()
    n = len(r)
    better = int((r.iloc[:, 0] > r.iloc[:, 1]).sum())
    lost = int((r.iloc[:, 0] < 0).sum())
    lost_mkt = int((r.iloc[:, 1] < 0).sum())
    typical, typical_mkt = initial * (1 + r.iloc[:, 0].median()), initial * (1 + r.iloc[:, 1].median())
    worst = initial * (1 + r.iloc[:, 0].min())
    st.markdown(L(
        f"#### Keeping the money for {yrs(horizon)}, the strategy did better than the market in {better} of the {n} start dates.",
        f"#### Mantendo o dinheiro {yrs(horizon)}, a estratégia fez melhor do que o mercado em {better} das {n} datas de início."))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(L("Times it beat the market", "Vezes que bateu o mercado"), L(f"{better} of {n}", f"{better} de {n}"))
    c2.metric(L("Times you lost money", "Vezes em que perdeu dinheiro"), L(f"{lost} of {n}", f"{lost} de {n}"),
              help=L(f"Ended with less than the {eur(initial)} put in. In the market: {lost_mkt} of {n}.",
                     f"Acabou com menos do que os {eur(initial)} investidos. No mercado: {lost_mkt} de {n}."))
    c3.metric(L("What you usually ended with", "Com quanto ficou normalmente"), eur(typical),
              help=L("The middle result: half of the start dates did better, half did worse.",
                     "O resultado do meio: metade das datas de início fez melhor, metade fez pior."))
    c3.caption(L(f"Market: {eur(typical_mkt)}", f"Mercado: {eur(typical_mkt)}"))
    c4.metric(L("Worst case", "Pior caso"), eur(worst),
              help=L("The start date that did worst with the strategy.",
                     "A data de início que correu pior com a estratégia."))

    ended = pd.DataFrame({n_strat: initial * (1 + r.iloc[:, 0]), market: initial * (1 + r.iloc[:, 1]),
                          n_in: initial}, index=r.index)
    st.altair_chart(line_chart(dict(ended),
                               {n_strat: (ACCENT, [1, 0], 2.4), market: (GREY, [1, 0], 1.6), n_in: (INK, [2, 2], 1.2)},
                               L(f"What your {eur(initial)} was worth {yrs(horizon)} later",
                                 f"Quanto valiam os seus {eur(initial)} {yrs(horizon)} depois"),
                               ",.0f", height=340).encode(
                                   x=alt.X("Date:T", title=L("Month you started", "Mês em que começou"),
                                           axis=alt.Axis(format="%Y", tickCount="year"))),
                    width="stretch")
    example = r.index[min(36, n - 1)]
    st.caption(L(
        f"How to read it: each point is one start month. For example, the point at {day(example)} shows what "
        f"{eur(initial)} invested on that day was worth {yrs(horizon)} later. Above the dotted line you made money; "
        "a blue line above the grey one means the strategy did better than the market. "
        "Dividends reinvested, after costs.",
        f"Como ler: cada ponto é um mês de início. Por exemplo, o ponto em {day(example)} mostra quanto valiam, "
        f"{yrs(horizon)} depois, {eur(initial)} investidos nesse dia. Acima da linha pontilhada ganhou dinheiro; "
        "a linha azul acima da cinzenta quer dizer que a estratégia fez melhor do que o mercado. "
        "Dividendos reinvestidos, depois de custos."))
    with st.expander(L("All holding periods at a glance", "Todos os prazos de uma vez")):
        st.table(pd.DataFrame({
            L("Beat the market", "Bateu o mercado"): [L(f"{int(round(v['share ahead'] * v['entries']))} of {int(v['entries'])}",
                                                        f"{int(round(v['share ahead'] * v['entries']))} de {int(v['entries'])}")
                                                      for _, v in summ.iterrows()],
            L("Lost money", "Perdeu dinheiro"): [L(f"{int(round(v['share with a loss'] * v['entries']))} of {int(v['entries'])}",
                                                   f"{int(round(v['share with a loss'] * v['entries']))} de {int(v['entries'])}")
                                                 for _, v in summ.iterrows()],
            L("Usual result, strategy", "Resultado habitual, estratégia"): [eur(initial * (1 + v)) for v in summ["median strategy"]],
            L("Usual result, market", "Resultado habitual, mercado"): [eur(initial * (1 + v)) for v in summ["median market"]],
            L("Worst case, strategy", "Pior caso, estratégia"): [eur(initial * (1 + v)) for v in summ["worst strategy"]],
        }, index=[L(f"Kept {yrs(h)}", f"Mantido {yrs(h)}") for h in summ.index]))

with tab_measures:
    table = investor.measures_table(res, rf, res_px)
    shown = app_text.translate_table(metrics.format_table(table), lang)
    i = 1 if PT else 0
    shown[L("What it means", "O que quer dizer")] = [app_text.GLOSSARY.get(k, ("", ""))[i] for k in table.index]
    st.table(shown)
    st.markdown(L("**What the numbers mean for you**", "**O que os números significam para si**"))
    for line in app_text.interpret(table, lang):
        st.markdown(f"- {line}")
    with st.expander(L("How they are computed", "Como são calculadas")):
        st.markdown(L(
            f"- Measured from your start date to {day(last)}, on monthly returns of the strategy's unit value, "
            "so top-ups do not count as returns (the way fund reports do it).\n",
            f"- Medidas da sua data de início até {day(last)}, sobre retornos mensais do valor da unidade de "
            "participação, para que os reforços não contem como retorno (como nos relatórios de fundos).\n")
            + "\n".join(f"- {a}" for a in metrics.ASSUMPTIONS))

with tab_how:
    if PT:
        st.markdown(f"""
**A regra.** No primeiro dia de bolsa de cada janeiro, pegamos nas empresas que estão no PSI nessa data e
ordenamo-las pelo retorno de preço do ano civil anterior. Compramos as 5 melhores, 17% cada, e pomos 15% em
ouro físico (Xetra-Gold, `4GLD.DE`, em euros). Mantemos até ao janeiro seguinte e voltamos a construir a carteira.

**Os seus reforços** são investidos no primeiro dia de bolsa de cada mês, repartidos por estes pesos (de 100 €,
17 € em cada ação e 15 € em ouro), com o mesmo custo de {SETTINGS.transaction_cost:.2%}. Em janeiro tudo volta
a 17% e 15%.

**O mercado** é o {res.bench_label}, com dividendos reinvestidos. Recebe os mesmos euros nos mesmos dias que a
estratégia. O índice PSI sem dividendos aparece para a comparação direta com a estratégia sem dividendos.

**O depósito** rende a Euribor a 3 meses (BCE), com mínimo de 0%, e recebe os mesmos euros nos mesmos dias.

**Dados.** Preços diários do Yahoo Finance; Euribor a 3 meses do Banco Central Europeu como taxa sem risco.
Os dados são descarregados quando a app arranca; nada fica guardado. O período acaba a {day(end)}, como no
prospecto.

**Limites.** Cinco ações de um mercado pequeno é uma carteira concentrada; os impostos não estão incluídos;
rentabilidades passadas não garantem rentabilidades futuras. Ver o prospecto para a discussão completa.
""".replace("0.20%", "0,20%"))
    else:
        st.markdown(f"""
**The rule.** On the first trading day of each January, take the companies in the PSI at that date and rank
them by their price return in the previous calendar year. Buy the best 5, 17% each, and put 15% in physical gold
(Xetra-Gold, `4GLD.DE`, in euros). Hold until the next January, then rebuild the portfolio.

**Your top-ups** are invested on the first trading day of each month, split by these weights (of €100, €17
into each stock and €15 into gold), paying the same {SETTINGS.transaction_cost:.2%} cost. In January
everything goes back to 17% and 15%.

**The market** is the {res.bench_label}, with dividends reinvested. It receives the same euros on the same
days as the strategy. The PSI index without dividends is shown for the like-for-like comparison with the
strategy without dividends.

**The bank deposit** earns the 3-month Euribor (ECB), never below 0%, and receives the same euros on the same days.

**Data.** Daily prices from Yahoo Finance; 3-month Euribor from the European Central Bank as the risk-free
rate. Data is downloaded when the app starts; nothing is stored. The period ends on {day(end)}, as in the
prospectus.

**Limits.** Five stocks of one small market is a concentrated portfolio; taxes are not included; past results
do not guarantee future returns. See the prospectus for the full discussion.
""")

# ---------------------------------------------------------------------------
# Excel download
# ---------------------------------------------------------------------------

def excel_report() -> bytes:
    choices = pd.DataFrame({
        "Item": ["Fund", "Amount at the start (EUR)", "Start date (first trading day on or after)", "Monthly top-up (EUR)",
                 "Values shown on", "Stocks", "Weight per stock", "Gold weight", "Rebalancing",
                 "Transaction cost", "Market (benchmark)", "Bank deposit", "Prices", "Created"],
        "Value": [FUND, initial, start.date().isoformat(), monthly, last.date().isoformat(), SETTINGS.n_stocks,
                  SETTINGS.stock_weight, SETTINGS.gold_weight, "First trading day of January",
                  SETTINGS.transaction_cost, res.bench_label, "3-month Euribor (ECB), floored at 0%",
                  "Yahoo Finance (daily close)", dt.date.today().isoformat()],
    })
    daily = pd.DataFrame({"Money put in": res.invested, "Strategy (dividends reinvested)": res.value,
                          f"Market: {res.bench_label}": res.bench_value, "Bank deposit": res.deposit_value,
                          "Strategy without dividends": res_px.value, "PSI index without dividends": res_px.bench_value})
    daily.index = daily.index.date
    yearly = investor.yearly_table(res)
    measures = investor.measures_table(res, rf, res_px)
    held = investor.holdings_on(res)[["position", "euros", "share"]]
    stocks = per_stock[["year", "position", "from", "to", "weight", "return", "contribution"]].copy()
    stocks["from"], stocks["to"] = stocks["from"].dt.date, stocks["to"].dt.date
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        choices.to_excel(xl, sheet_name="Your choices", index=False)
        daily.rename_axis("Date").to_excel(xl, sheet_name="Daily values")
        yearly.to_excel(xl, sheet_name="Year by year")
        measures.to_excel(xl, sheet_name="Measures")
        held.to_excel(xl, sheet_name=f"Holdings {last:%Y-%m-%d}", index=False)
        stocks.to_excel(xl, sheet_name="Stocks by year", index=False)
        pd.DataFrame({"Source": ["Yahoo Finance; European Central Bank; own calculations",
                                 "Past results, not a forecast. " + FOOTER]}).to_excel(xl, sheet_name="Notes", index=False)
        for ws in xl.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = max(12, min(48, max(len(str(c.value or "")) for c in col) + 2))
    return buf.getvalue()


st.sidebar.download_button(L("Download these numbers (Excel)", "Descarregar estes números (Excel)"),
                           data=excel_report(), file_name=f"{dt.date.today():%Y%m%d}_Atlantic-Momentum-Gold_simulation.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.divider()
st.caption(f"{FOOTER}. " + L("Past results, not a forecast. Not investment advice.",
                             "Resultados passados, não uma previsão. Não constitui aconselhamento de investimento."))
