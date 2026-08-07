# -*- coding: utf-8 -*-

"""Graph definition and compilation for the stock-analyst multi-agent pipeline."""

from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from agents import (
    validate_ticker,
    company_info_node,
    earnings_node,
    sentiment_node,
    analyst_node,
)
from state import AnalystState


def _route_after_validation(state: AnalystState) -> list[str] | str:
    """
    Short-circuit to END on error; fan-out to 3 parallel research
    agents otherwise. Returning a list triggers LangGraph's parallel
    fan-out, all named nodes start concurrently without any
    additional configuration.
    """

    if state.get("error"):
        return END
    return ["company_info", "earnings", "sentiment"]


def build_graph():
    """
    Graph topology:
      START -> validate
      validate -> END                                   (invalid ticker - short circuit)
      validate -> company_info, earnings, sentiment     (parallel fan-out)
      company_info, earnings, sentiment -> analyst      (implicit fan-in)
      analyst -> END
    """

    graph = StateGraph(AnalystState)  # ty: ignore[invalid-argument-type]

    graph.add_node("validate", validate_ticker)
    graph.add_node("company_info", company_info_node)
    graph.add_node("earnings", earnings_node)
    graph.add_node("sentiment", sentiment_node)
    graph.add_node("analyst", analyst_node)

    graph.add_edge(START, "validate")
    graph.add_conditional_edges("validate", _route_after_validation)

    # Fan-in: all three research nodes must complete
    # before analyst runs...
    graph.add_edge("company_info", "analyst")
    graph.add_edge("earnings", "analyst")
    graph.add_edge("sentiment", "analyst")

    # After the analysis, just end process...
    graph.add_edge("analyst", END)
    return graph.compile()


# Module-level compiled graph - Streamlit won't recompile on every interaction
stock_analyst_graph = build_graph()
