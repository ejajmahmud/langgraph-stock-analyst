# Architecture Diagrams

## 1. Pipeline Execution Flow

The Streamlit app submits a ticker to the compiled LangGraph. The graph validates
the ticker, then fans out to three parallel research agents. Once all three complete,
the analyst node synthesises the findings using Gemini 2.5 Flash.

Solid arrows are graph edges. Dotted arrows are external API calls.

```mermaid
flowchart TD
    START([START])
    validate[validate_ticker]
    ci[company_info_node]
    en[earnings_node]
    sn[sentiment_node]
    analyst[analyst_node]
    STOP([END])
    yf[(yfinance API)]
    ddg[(DuckDuckGo Search)]
    llm[(Gemini 2.5 Flash)]

    START --> validate
    validate -->|invalid ticker| STOP
    validate -->|valid ticker| ci & en & sn
    ci & en & sn --> analyst
    analyst --> STOP

    ci -. get_company_info .-> yf
    en -. get_earnings_data .-> yf
    sn -. search_sentiment .-> ddg
    analyst -. LLM invoke .-> llm
```

## 2. Component Architecture

Each layer owns a single concern. Arrows represent import-time dependencies and
runtime data flow between modules and external services.

```mermaid
flowchart LR
    subgraph frontend["Frontend"]
        app_mod["app.py"]
    end

    subgraph graph_layer["Graph Layer"]
        graph_mod["graph.py"]
        state_mod["state.py"]
    end

    subgraph agent_layer["Agent Layer"]
        agents_mod["agents.py"]
    end

    subgraph tool_layer["Tools Layer"]
        tools_mod["tools.py"]
    end

    subgraph external["External Services"]
        yf_svc[(yfinance)]
        ddg_svc[(DuckDuckGo)]
        gemini_svc[(Gemini 2.5 Flash)]
    end

    app_mod -->|invokes| graph_mod
    graph_mod -->|reads / writes| state_mod
    graph_mod -->|registers nodes| agents_mod
    agents_mod -->|reads / writes| state_mod
    agents_mod -->|calls tools| tools_mod
    agents_mod -->|LLM calls| gemini_svc
    tools_mod -->|stock data| yf_svc
    tools_mod -->|web search| ddg_svc
```

## 3. State Schema

`AnalystState` is a `TypedDict` passed through every node in the graph. Each
research agent writes to its own key; the analyst node reads all three.

```mermaid
classDiagram
    class AnalystState {
        +str ticker
        +List~BaseMessage~ messages
        +Dict company_info
        +Dict earnings_data
        +str sentiment_summary
        +str final_analysis
        +str error
    }
```