# -*- coding: utf-8 -*-

"""Shared state schema for the stock-analyst LangGraph pipeline."""

from typing import Annotated
from typing import Dict
from typing import List
from typing import Optional
from typing import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AnalystState(TypedDict):
    """Shared state passed between all agents in the stock analysis graph."""

    ticker: str
    messages: Annotated[List[BaseMessage], add_messages]
    company_info: Optional[Dict]
    earnings_data: Optional[Dict]
    sentiment_summary: Optional[str]
    final_analysis: Optional[str]
    error: Optional[str]
