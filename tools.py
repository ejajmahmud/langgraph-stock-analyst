# -*- coding: utf-8 -*-

"""LangChain tools for fetching stock data and web-search sentiment."""

from __future__ import annotations

from typing import Dict
from typing import TypedDict

import yfinance as yf  # type: ignore[import-untyped]
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool


class CompanyInfo(TypedDict):
    """Company overview fields returned by get_company_info."""

    name: str
    description: str
    sector: str
    industry: str
    market_cap: str


@tool
def get_company_info(ticker: str) -> CompanyInfo:
    """
    Fetch company overview for a given stock ticker
    using yfinance.

    :returns: The `CompanyInfo` values.
    :raises: ValueError if the ticker is not found or the data is empty.
    """

    stock = yf.Ticker(ticker)
    info = stock.info

    if not info or info.get("quoteType") is None:
        raise ValueError(f"Ticker '{ticker}' not found or returned no data.")

    return {
        "name": info.get("longName", "N/A"),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "market_cap": info.get("marketCap", "N/A"),
        "description": info.get("longBusinessSummary", "N/A")[:800],
    }


@tool
def get_earnings_data(ticker: str) -> Dict:
    """
    Fetch the most recent quarterly earnings for a stock ticker
    using yfinance. And returns the last four quarters of EPS and
    revenue figures.
    """

    stock = yf.Ticker(ticker)
    earnings = stock.quarterly_income_stmt

    if earnings is None or earnings.empty:
        return {"error": f"No earnings data available for '{ticker}'."}

    quarters = []
    for col in list(earnings.columns)[:4]:
        eps_row = earnings.loc["Diluted EPS"] if "Diluted EPS" in earnings.index else None
        rev_row = earnings.loc["Total Revenue"] if "Total Revenue" in earnings.index else None
        quarters.append({
            "quarter": str(col.date()),
            "eps": float(eps_row[col]) if eps_row is not None else None,
            "revenue": float(rev_row[col]) if rev_row is not None else None,
        })

    return {"quarters": quarters}


@tool
def search_sentiment(query: str) -> str:
    """
    Search the web for recent news and sentiment about
    a given query and returns a text summary of the top search
    results (up to ~1 200 characters).
    """

    search = DuckDuckGoSearchRun()
    results = search.run(query)
    return results[:1200]
