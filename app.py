# -*- coding: utf-8 -*-

"""Streamlit front-end for the AI Stock Analyst multi-agent application."""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

# `load_dotenv()` MUST run before importing `graph.py` because
# the `ChatGoogleGenerativeAI` module reads `GOOGLE_API_KEY` at
# module init, not at call time. Which is probably a BAD
# design...
load_dotenv()

from graph import stock_analyst_graph  # noqa: E402  # pylint: disable=wrong-import-position


st.set_page_config(
    page_title="AI Stock Analyst",
    page_icon="📈",
    layout="centered",
)

st.title("AI Stock Analyst")

st.markdown(
    "Powered by a **LangGraph multi-agent system**: three research agents run in "
    "parallel, then a **Gemini Flash** analyst syntheses their findings."
)

st.divider()

ticker_input = st.text_input(
    "Enter a stock ticker symbol",
    placeholder="e.g. AAPL, MSFT, NVDA, TSLA",
    max_chars=10,
)

analyze_btn = st.button("Analyse", type="primary", use_container_width=True)

if analyze_btn and ticker_input.strip():
    ticker = ticker_input.strip().upper()

    with st.spinner(f"Running multi-agent analysis for {ticker}..."):
        result = stock_analyst_graph.invoke({
            "ticker": ticker,
            "messages": [],
            "company_info": None,
            "earnings_data": None,
            "sentiment_summary": None,
            "final_analysis": None,
            "error": None,
        })

    if result.get("error"):
        st.error(f"Error: {result['error']}")
        st.stop()

    # Company overview...
    st.subheader("Company Overview")
    info = result.get("company_info") or {}

    if "error" in info:
        st.warning(info["error"])
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Company", info.get("name", "N/A"))
            st.metric("Sector", info.get("sector", "N/A"))
        with col2:
            st.metric("Industry", info.get("industry", "N/A"))
            market_cap = info.get("market_cap")

            st.metric(
                "Market Cap",
                ("$" + f"{market_cap:,.0f}") if isinstance(market_cap, (int, float)) else "N/A",
            )

        if info.get("description"):
            st.caption(info["description"])

    st.divider()

    # Earnings summary...
    st.subheader("Earnings Summary (Last 4 Quarters)")
    earnings = result.get("earnings_data") or {}

    if "error" in earnings:
        st.warning(earnings["error"])
    elif "quarters" in earnings:
        for q in earnings["quarters"]:
            eps = q.get("eps")
            rev = q.get("revenue")
            eps_str = f"EPS: {eps:.2f}" if eps is not None else "EPS: N/A"
            rev_str = ("Revenue: $" + f"{rev:,.0f}") if rev is not None else "Revenue: N/A"
            st.markdown(f"**{q['quarter']}** - {eps_str} | {rev_str}")
    else:
        st.info("No earnings data available.")

    st.divider()

    # Market sentiment...
    st.subheader("Market Sentiment (Recent News)")
    sentiment = result.get("sentiment_summary")

    if sentiment:
        st.markdown(sentiment)
    else:
        st.info("No sentiment data available.")

    st.divider()

    # AI analysis...
    st.subheader("AI Investment Analysis")
    analysis = result.get("final_analysis")
    if analysis:
        st.markdown(analysis)

elif analyze_btn:
    st.warning("Please enter a ticker symbol before clicking Analyse.")
