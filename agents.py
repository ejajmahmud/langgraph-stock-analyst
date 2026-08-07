# -*- coding: utf-8 -*-

"""LangGraph agent nodes for the stock-analyst pipeline."""

from __future__ import annotations

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from state import AnalystState
from tools import get_company_info
from tools import get_earnings_data
from tools import search_sentiment

# Single shared LLM instance, only the analyst
# node uses it...
_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3,
)


# Validator node (entry point in the graph)...
def validate_ticker(state: AnalystState) -> dict:
    """Validate ticker format before any API calls are made."""

    ticker = state.get("ticker", "").strip().upper()
    if not ticker or not ticker.isalpha() or len(ticker) > 5:
        return {"error": f"'{ticker}' is not a valid stock ticker."}
    return {"ticker": ticker}


# The below three functions are the `Research Agents` and
# run in parallel via fan-out...

def company_info_node(state: AnalystState) -> dict:
    """Fetch company overview and write the result to state."""

    try:
        info = get_company_info.invoke({"ticker": state["ticker"]})
        return {"company_info": info}

    except Exception as exc:  # pylint: disable=broad-exception-caught
        return {"company_info": {"error": str(exc)}}


def earnings_node(state: AnalystState) -> dict:
    """Fetch quarterly earnings and write the result to state."""

    try:
        data = get_earnings_data.invoke({"ticker": state["ticker"]})
        return {"earnings_data": data}

    except Exception as exc:  # pylint: disable=broad-exception-caught
        return {"earnings_data": {"error": str(exc)}}


def sentiment_node(state: AnalystState) -> dict:
    """Search for recent news sentiment and write the result to state."""

    try:
        query = f"{state['ticker']} stock news sentiment 2025"
        summary = search_sentiment.invoke({"query": query})
        return {"sentiment_summary": summary}

    except Exception as exc:  # pylint: disable=broad-exception-caught
        return {"sentiment_summary": f"Sentiment search failed: {exc}"}


# The `Analyst Agent` (fan-in synthesis)...

_ANALYST_PROMPT = """You are a senior equity analyst. Three specialised research agents
have gathered data for you independently and in parallel:

- Agent 1 (Company Info): {company_info}
- Agent 2 (Earnings):     {earnings_data}
- Agent 3 (Sentiment):    {sentiment_summary}

Based on these multi-agent findings, provide a concise investment insight for: {ticker}

Structure your response with:
1. Company snapshot (2-3 sentences)
2. Financial health (earnings trend interpretation)
3. Market sentiment (based on recent news)
4. Investment outlook (bullish / neutral / bearish with rationale)

Be direct and analytical."""


def analyst_node(state: AnalystState) -> dict:
    """Synthesize all research findings into an investment analysis using Gemini Flash."""

    prompt = _ANALYST_PROMPT.format(
        ticker=state["ticker"],
        company_info=state.get("company_info", "Not available"),
        earnings_data=state.get("earnings_data", "Not available"),
        sentiment_summary=state.get("sentiment_summary", "Not available"),
    )

    try:
        response = _llm.invoke([HumanMessage(content=prompt)])
        return {"final_analysis": response.content}

    except Exception as exc:  # pylint: disable=broad-exception-caught
        return {"error": f"Analyst agent failed: {exc}"}
