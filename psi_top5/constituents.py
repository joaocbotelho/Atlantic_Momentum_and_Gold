"""Members of the PSI index (PSI 20 until Aug 2021) on the first trading day
of each January, 2016 to 2026, written as Yahoo Finance tickers.

Why a hand-written list: no free API gives the historical composition of the
PSI, and the course asks for data that downloads in a fresh Colab. The TA
(27 Nov 2026) confirmed that a documented Python dictionary is acceptable.

How it was built (full detail in 20261127_Composicao-PSI-historica_v2.xlsx):
  * Euronext index review press releases, Sep 2015 to Sep 2026
    https://www.euronext.com/en/about/media/euronext-press-releases/indices-review-results
  * Wikipedia PT "Portuguese Stock Index" and EN "PSI-20", dated revisions
  * Euronext Live, current composition (ISIN PTING0200002), read 27 Nov 2026
Confidence: "medium" = two sources agree, or a dated list confirmed by the
Euronext reviews; "high" = official Euronext source for that date.

Known gaps (discussed in the limitations of the prospectus):
  * Banif (resolution on 20 Dec 2015): unclear if still in the index on
    1 Jan 2016. Left out; its shares were worthless by then anyway.
  * Sonae Capital in Jan 2021: left the index after a takeover, date unknown.
    Left out of 2021.
  * Greenvolt in Jan 2024: left after the KKR takeover; kept in 2024 as the
    review releases show no exclusion before that date.
  * Some members have no price history on Yahoo Finance (delisted after a
    takeover). The code does NOT rely on a hand-made list of these: it
    detects them from the downloaded data and reports them every year.
"""

# Ticker -> company name, used to make tables readable.
COMPANY_NAMES = {
    "ALTR.LS": "Altri",
    "BCP.LS": "Millennium bcp",
    "BPI.LS": "Banco BPI",
    "CEMG.LS": "Montepio (Caixa Economica Montepio Geral)",
    "COR.LS": "Corticeira Amorim",
    "CTT.LS": "CTT Correios",
    "EDP.LS": "EDP",
    "EDPR.LS": "EDP Renovaveis",
    "EGL.LS": "Mota-Engil",
    "GALP.LS": "Galp Energia",
    "GVOLT.LS": "Greenvolt",
    "IBS.LS": "Ibersol",
    "IPR.LS": "Impresa",
    "JMT.LS": "Jeronimo Martins",
    "NBA.LS": "Novabase",
    "NOS.LS": "NOS",
    "NVG.LS": "The Navigator Company",
    "PHR.LS": "Pharol (ex Portugal Telecom)",
    "RAM.LS": "Ramada Investimentos",
    "RENE.LS": "REN",
    "SEM.LS": "Semapa",
    "SON.LS": "Sonae",
    "SONC.LS": "Sonae Capital",
    "TDSA.LS": "Teixeira Duarte",
    # not PSI members, named here only to make the data tables readable
    "4GLD.DE": "Xetra-Gold (gold, EUR)",
    "PSI20.LS": "PSI index (price)",
    "^PSI20": "PSI index (price)",
}

CONSTITUENTS = {
    2016: ["ALTR.LS", "BCP.LS", "BPI.LS", "CTT.LS", "EDP.LS", "EDPR.LS",
           "EGL.LS", "GALP.LS", "IPR.LS", "JMT.LS", "NOS.LS", "NVG.LS",
           "PHR.LS", "RENE.LS", "SEM.LS", "SON.LS", "TDSA.LS"],
    2017: ["ALTR.LS", "BCP.LS", "BPI.LS", "CEMG.LS", "COR.LS", "CTT.LS",
           "EDP.LS", "EDPR.LS", "EGL.LS", "GALP.LS", "JMT.LS", "NOS.LS",
           "NVG.LS", "PHR.LS", "RENE.LS", "SEM.LS", "SON.LS", "SONC.LS"],
    2018: ["ALTR.LS", "BCP.LS", "COR.LS", "CTT.LS", "EDP.LS", "EDPR.LS",
           "EGL.LS", "GALP.LS", "IBS.LS", "JMT.LS", "NBA.LS", "NOS.LS",
           "NVG.LS", "PHR.LS", "RENE.LS", "SEM.LS", "SON.LS", "SONC.LS"],
    2019: ["ALTR.LS", "BCP.LS", "COR.LS", "CTT.LS", "EDP.LS", "EDPR.LS",
           "EGL.LS", "GALP.LS", "IBS.LS", "JMT.LS", "NOS.LS", "NVG.LS",
           "PHR.LS", "RAM.LS", "RENE.LS", "SEM.LS", "SON.LS", "SONC.LS"],
    2020: ["ALTR.LS", "BCP.LS", "COR.LS", "CTT.LS", "EDP.LS", "EDPR.LS",
           "EGL.LS", "GALP.LS", "IBS.LS", "JMT.LS", "NOS.LS", "NVG.LS",
           "PHR.LS", "RAM.LS", "RENE.LS", "SEM.LS", "SON.LS", "SONC.LS"],
    2021: ["ALTR.LS", "BCP.LS", "COR.LS", "CTT.LS", "EDP.LS", "EDPR.LS",
           "EGL.LS", "GALP.LS", "IBS.LS", "JMT.LS", "NBA.LS", "NOS.LS",
           "NVG.LS", "PHR.LS", "RAM.LS", "RENE.LS", "SEM.LS", "SON.LS"],
    2022: ["ALTR.LS", "BCP.LS", "COR.LS", "CTT.LS", "EDP.LS", "EDPR.LS",
           "EGL.LS", "GALP.LS", "GVOLT.LS", "IBS.LS", "JMT.LS", "NBA.LS",
           "NOS.LS", "NVG.LS", "PHR.LS", "RAM.LS", "RENE.LS", "SEM.LS",
           "SON.LS"],
    2023: ["ALTR.LS", "BCP.LS", "COR.LS", "CTT.LS", "EDP.LS", "EDPR.LS",
           "EGL.LS", "GALP.LS", "GVOLT.LS", "JMT.LS", "NOS.LS", "NVG.LS",
           "RENE.LS", "SEM.LS", "SON.LS"],
    2024: ["ALTR.LS", "BCP.LS", "COR.LS", "CTT.LS", "EDP.LS", "EDPR.LS",
           "EGL.LS", "GALP.LS", "GVOLT.LS", "IBS.LS", "JMT.LS", "NOS.LS",
           "NVG.LS", "RENE.LS", "SEM.LS", "SON.LS"],
    2025: ["ALTR.LS", "BCP.LS", "COR.LS", "CTT.LS", "EDP.LS", "EDPR.LS",
           "EGL.LS", "GALP.LS", "IBS.LS", "JMT.LS", "NOS.LS", "NVG.LS",
           "RENE.LS", "SEM.LS", "SON.LS"],
    2026: ["ALTR.LS", "BCP.LS", "COR.LS", "CTT.LS", "EDP.LS", "EDPR.LS",
           "EGL.LS", "GALP.LS", "IBS.LS", "JMT.LS", "NOS.LS", "NVG.LS",
           "RENE.LS", "SEM.LS", "SON.LS", "TDSA.LS"],
}

# Main source and confidence for each year (see module docstring).
SOURCES = {
    2016: ("Wikipedia PT rev. 43674790 (17 Oct 2015) and EN (14 Sep 2015); "
           "consistent with the Euronext review of Mar 2016", "medium"),
    2017: ("Wikipedia PT rev. 47726134 (list dated 13 Jan 2017); Euronext "
           "review Mar 2016", "medium"),
    2018: ("Wikipedia PT rev. 53519651, citing the Euronext file "
           "psi20_20171231; Euronext review Mar 2017", "medium"),
    2019: ("2018 list plus Euronext reviews of 2018", "medium"),
    2020: ("Same as 2019; Euronext reviews of 2019 had no changes", "medium"),
    2021: ("Euronext reviews Mar and Dec 2020; Wikipedia PT rev. 60935646",
           "medium"),
    2022: ("Euronext reviews Sep and Dec 2021", "medium"),
    2023: ("Euronext review Mar 2022 (new PSI rules, 15 members)", "medium"),
    2024: ("Euronext review Mar 2023; Wikipedia PT rev. 66131591", "medium"),
    2025: ("Euronext reviews of 2024 (no changes)", "medium"),
    2026: ("Euronext Live composition read 27 Nov 2026; review Sep 2025",
           "high"),
}


def members(year: int) -> list:
    """PSI members at the start of `year` (Yahoo tickers)."""
    if year not in CONSTITUENTS:
        raise KeyError(
            f"No PSI composition for {year}. Available years: "
            f"{min(CONSTITUENTS)} to {max(CONSTITUENTS)}"
        )
    return list(CONSTITUENTS[year])


def all_tickers() -> list:
    """Every ticker that was ever a member in the period, sorted."""
    return sorted({t for year_list in CONSTITUENTS.values() for t in year_list})


def name(ticker: str) -> str:
    return COMPANY_NAMES.get(ticker, ticker)
